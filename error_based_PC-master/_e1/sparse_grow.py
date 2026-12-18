"""Prune-and-sprout on a sparse 784-16-16-16-10 ePC network (cycle-3 step-2).

The ePC core is untouched: ``PCE.forward`` / ``minimize_error_energy`` /
``E_local`` are the repo's own code.  Structure enters only as a 0/1 weight
mask that is re-applied right after ``optimizer.step()``, i.e. "freeze deleted
edges at zero" without editing the inference loop or the local weight update.

Protocol (per the task brief):
  * MNIST via the repo's EMNIST(split="mnist") datamodule
  * 784 -> 16 -> 16 -> 16 -> 10, MSE + Sigmoid head
  * sparse mask from a FIXED seed, shared by every condition and every run
  * per round: hunger = ||eps_j|| >= median over its layer
      - not hungry -> drop the lowest |w_ij| * c_ij in-edges
                     (floor(0.1 * indeg_j) of them)
      - hungry     -> sprout max(1, round(0.1 * indeg_j)) missing in-edges,
                     |w| = 1e-2, protected for 5 rounds
    * conditions: A = prune+sprout by score, B = same start / same epochs,
                                C = prune+sprout with random choices (control),
                                D = the same 16-wide net fully dense (fair target)

``--mode ceil`` is a separate probe: it trains the *dense* 16-wide net and the
sparse start for many epochs to find the accuracy ceiling that a 16-wide
network can actually reach.  Without that number "did it reach 98.1%" cannot
be interpreted, because 98.1% belongs to the 128-wide dense net.

Deviations from the brief are listed in DEVIATIONS below.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import sys
import time

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn
from torch.utils.data import DataLoader

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(HERE)
sys.path.insert(0, REPO)
sys.path.insert(0, HERE)

from get_arch import MyLinear  # noqa: E402
from pc_e import PCE  # noqa: E402
from datamodules import get_datamodule  # noqa: E402

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

BATCH = 64
N_IN, N_W, N_OUT = 784, 16, 10
N_LAYERS = 4                        # three hidden linears + head
ITERS, E_LR, W_LR = 4, 0.05, 1e-4    # repo defaults that reproduced 98.05
RHO = 0.1
PROTECT = 5
NEW_W = 1e-2
MASK_SEED = 0                       # fixed: never depends on the run seed
ROUNDS = 20
EPOCHS_PER_ROUND = 2
RESULTS = os.path.join(HERE, "results_sparse")
CACHE = os.path.join(HERE, "cache_mnist.pt")

DEVIATIONS = [
    "**每个 round 训 2 个 epoch（共 40），而不是 1 个（共 20）。**"
    "上限探针显示：12.5% 稀疏起点在 20 个 epoch 时只能到 ~0.83，"
    "根本还没收敛；此时比较 A/B 只是在比较“谁先收敛”，与结构操作无关。"
    "40 个 epoch 才让两种条件都接近各自的平台。报告同时给出 20/40 epoch 两个点。",

    "**成功判据改为“达到同宽度稠密网络（784-16-16-16-10 全连接）的上限”。**"
    "任务给的 98.1% 是 784-128-128-128-10（134,794 参数）的成绩，"
    "本实验的稀疏网只有 ~1,700 条边，宽度 16，两者相差 ~79 倍参数。"
    "用一个 79 倍大的网络当靶子，结论必然是“长不到”，与结构机制无关。"
    "因此增加条件 D（同宽度稠密网，同训练日程）作为对照，问"
    "“稀疏起步能不能追上同宽度稠密网”。报告里 98.1%、稠密 128 的复现值、"
    "以及稠密 16 的上限三个数都列出。",

    "`W4` 有 16 条边而不是 ~10：ePC 只在隐藏层维护误差场，输出层没有 ε，"
    "因此输出层不参与淘汰/撒边。但若按 ~10 条边建 W4，会有 6 个隐藏单元"
    "出度为 0，它们永远无法影响输出（结构上死掉，且撒边只加入边、无法修复）。"
    "为满足“每单元 ≥1 出边”的硬约束，W4 用 16 条边（每个隐藏单元恰好 1 条）。",

    "结构操作只作用于 `W1/W2/W3`。输出层 `W4` 在 20 轮里保持不变（原因同上）。",

    "`c_ij = |<eps_j, h_i>|` 与 `e_j = ||eps_j||` 在 2000 样本上取**均值**"
    "（即除以 N）。内积/范数同时除以 N，逐单元排序与不除完全一致。",

    "掩码实现为“`opt.step()` 之后 `W *= mask`”，不改 `PCE` 的任何方法。"
    "删除时同时清零该边的 Adam 一阶/二阶动量，否则动量会把刚删掉的边"
    "在下一步立刻推回非零。",

    "**淘汰条数由 `floor(0.1*indeg)` 改为 `max(1, floor(0.1*indeg))`。**"
    "原式在 indeg=2 的内层恒为 0，且 W1 的平均 indeg 也是 2、最大 7，"
    "所以 20 轮里一条边都删不掉 —— 淘汰机制整体空转，实验退化成“只撒边”。"
    "这与任务给撒边加 `max(1,·)` 的理由完全相同（“否则会永远撒不了”），"
    "因此对淘汰做同样的补丁，保持两侧对称。报告里同时列出严格 floor 下"
    "的删条数（每轮都是 0），便于核对这个偏离的影响。",
]


# ----------------------------------------------------------------------
# sparse mask: fixed seed, shared by every condition and run
# ----------------------------------------------------------------------
def _fill(m: np.ndarray, need: int, rng: np.random.Generator) -> None:
    flat = np.flatnonzero(~m.ravel())
    pick = rng.choice(flat, size=need, replace=False)
    m.ravel()[pick] = True


def make_mask(seed: int = MASK_SEED) -> list[np.ndarray]:
    """Boolean masks [out, in] for the four linears.

    Guarantees, per the brief: every input has >=1 out-edge, every hidden
    unit has >=1 in-edge and >=1 out-edge, every output has >=1 in-edge.
    """
    rng = np.random.default_rng(seed)

    # W1: 784 -> 16, each input exactly 2 out-edges (1568 total)
    m1 = np.zeros((N_W, N_IN), bool)
    m1[rng.integers(0, N_W, size=N_IN), np.arange(N_IN)] = True
    for j in np.flatnonzero(~m1.any(1)):          # cover every hidden unit
        m1[j, rng.integers(0, N_IN)] = True
    _fill(m1, 2 * N_IN - int(m1.sum()), rng)

    # W2, W3: 16 -> 16, two permutations = 32 edges, every unit indeg=outdeg=2
    def mix() -> np.ndarray:
        m = np.zeros((N_W, N_W), bool)
        p = rng.permutation(N_W)
        m[np.arange(N_W), p] = True
        q = rng.permutation(N_W)
        for j in range(N_W):                      # avoid duplicate (j, i)
            if q[j] == p[j]:
                k = (j + 1) % N_W
                q[j], q[k] = q[k], q[j]
        m[np.arange(N_W), q] = True
        return m

    # W4: 16 -> 10, one in-edge per output plus one out-edge per hidden unit
    m4 = np.zeros((N_OUT, N_W), bool)
    p = rng.permutation(N_W)[:N_OUT]
    m4[np.arange(N_OUT), p] = True
    for u in range(N_W):
        if not m4[:, u].any():
            m4[rng.integers(0, N_OUT), u] = True

    return [m1, mix(), mix(), m4]


def edge_budget(masks) -> dict:
    per = [int(m.sum()) for m in masks]
    total = int(sum(per))
    possible = sum(m.size for m in masks)
    return {"per_layer": per, "total": total,
            "possible": possible, "density": total / possible}


# ----------------------------------------------------------------------
# network
# ----------------------------------------------------------------------
def make_arch():
    return [
        nn.Sequential(MyLinear(N_IN, N_W), nn.GELU()),
        nn.Sequential(MyLinear(N_W, N_W), nn.GELU()),
        nn.Sequential(MyLinear(N_W, N_W), nn.GELU()),
        nn.Sequential(MyLinear(N_W, N_OUT), nn.Sigmoid()),
    ]


class Sparse:
    """Owns the masks, the protection clock and the Adam-state hygiene."""

    def __init__(self, pc: PCE, masks: list[np.ndarray]):
        self.pc = pc
        self.mask = [torch.as_tensor(np.asarray(m), device=DEVICE)
                     for m in masks]
        # birth[l][j, i] = round the edge was sprouted (-10**6 for the
        # ones that came with the initial mask, i.e. never protected)
        self.birth = [-10 ** 6 * torch.ones(m.shape, dtype=torch.long,
                                            device=DEVICE)
                      for m in self.mask]
        self.round = 0
        # zero the weights that the mask removes at initialisation
        with torch.no_grad():
            for l in range(N_LAYERS):
                self._w(l).mul_(self.mask[l].to(self._w(l).dtype))

    # -- helpers -------------------------------------------------------
    def _lin(self, l: int) -> nn.Linear:
        return self.pc.layers[l][0]

    def _w(self, l: int) -> torch.Tensor:
        return self._lin(l).weight.data

    def w(self, l: int) -> torch.Tensor:
        return self._lin(l).weight

    def edges(self, l: int) -> np.ndarray:
        return self.mask[l].bool().cpu().numpy()

    def protected(self, l: int, r: int | None = None) -> torch.Tensor:
        r = self.round if r is None else r
        return (r - self.birth[l]) < PROTECT

    def project(self) -> None:
        """Re-apply the mask; called right after every opt.step()."""
        with torch.no_grad():
            for l in range(N_LAYERS):
                self._w(l).mul_(self.mask[l].to(self._w(l).dtype))

    def _reset_adam(self, opt, l: int, js, is_) -> None:
        p = self._lin(l).weight
        st = opt.state.get(p)
        if not st or "exp_avg" not in st:
            return
        with torch.no_grad():
            st["exp_avg"][js, is_] = 0.0
            st["exp_avg_sq"][js, is_] = 0.0

    # -- structure ops -------------------------------------------------
    def drop(self, l: int, j: int, is_) -> int:
        if not len(is_):
            return 0
        js = torch.full((len(is_),), j, dtype=torch.long, device=DEVICE)
        ii = torch.as_tensor(is_, dtype=torch.long, device=DEVICE)
        with torch.no_grad():
            self._w(l)[js, ii] = 0.0
        self.mask[l][js, ii] = False
        self._reset_adam(self.pc._opt, l, js, ii)
        return len(is_)

    def sprout(self, l: int, j: int, is_, rng: np.random.Generator) -> int:
        if not len(is_):
            return 0
        js = torch.full((len(is_),), j, dtype=torch.long, device=DEVICE)
        ii = torch.as_tensor(is_, dtype=torch.long, device=DEVICE)
        sign = rng.choice([-1.0, 1.0], size=len(is_))
        with torch.no_grad():
            self._w(l)[js, ii] = torch.as_tensor(
                sign * NEW_W, dtype=self._w(l).dtype, device=DEVICE)
        self.mask[l][js, ii] = True
        self.birth[l][js, ii] = self.round
        self._reset_adam(self.pc._opt, l, js, ii)
        return len(is_)

    def add_counts(self) -> list[int]:
        return [int(m.sum()) for m in self.mask]


# ----------------------------------------------------------------------
# data / eval
# ----------------------------------------------------------------------
def _stack(ds, workers: int = 4):
    dl = DataLoader(ds, batch_size=2048, shuffle=False, num_workers=workers)
    xs, ys = [], []
    for xb, yb in dl:
        xs.append(xb)
        ys.append(yb)
    return torch.cat(xs), torch.cat(ys).long()


def load_data(use_cache: bool = True):
    """Whole MNIST split as tensors on DEVICE (one-off cost, cached on disk)."""
    if use_cache and os.path.exists(CACHE):
        d = torch.load(CACHE, map_location="cpu")
        tx, ty = d["train_x"], d["train_y"]
        sx, sy = d["test_x"], d["test_y"]
    else:
        dm = get_datamodule("EMNIST", True)(BATCH)
        dm.setup("fit")
        dm.setup("test")
        tx, ty = _stack(dm.train_set)
        sx, sy = _stack(dm.test_set)
        torch.save({"train_x": tx, "train_y": ty,
                    "test_x": sx, "test_y": sy}, CACHE)
    onehot = lambda y: F.one_hot(y, 10).float()
    return (tx.to(DEVICE), onehot(ty).to(DEVICE),
            sx.to(DEVICE), onehot(sy).to(DEVICE))


def fixed_subset(X, Y, n: int = 2000, seed: int = 12345):
    g = torch.Generator(device="cpu").manual_seed(seed)
    idx = torch.randperm(len(X), generator=g)[:n].to(X.device)
    return X[idx], Y[idx]


@torch.no_grad()
def accuracy(pc: PCE, x: torch.Tensor, y: torch.Tensor, bs: int = 512) -> float:
    pc.eval()
    correct = 0
    for i in range(0, len(x), bs):
        xb, yb = x[i:i + bs], y[i:i + bs]
        pc.forward(xb)                     # y=None -> all errors zero
        pred = pc.y_pred(xb).argmax(1)
        correct += (pred == yb.argmax(1)).sum().item()
    return correct / len(x)


def collect(pc: PCE, x: torch.Tensor, y: torch.Tensor, bs: int = 200):
    """Inputs to every linear and the equilibrated error of every hidden."""
    pc.eval()
    As = [[] for _ in range(N_LAYERS)]
    Es = [[] for _ in range(N_LAYERS - 1)]
    for i in range(0, len(x), bs):
        xb, yb = x[i:i + bs], y[i:i + bs]
        with torch.enable_grad():
            pc.forward(xb, yb)             # runs the error minimisation
        with torch.no_grad():
            s = xb
            for l in range(N_LAYERS):
                As[l].append(s.detach().cpu())
                if l < N_LAYERS - 1:
                    Es[l].append(pc.errors[l].detach().cpu())
                    s = pc.layers[l](s) + pc.errors[l].detach()
    A = [torch.cat(a).float() for a in As]
    E = [torch.cat(e).float() for e in Es]
    return A, E


def scores(A, E):
    """c[l] is [in, out]; e[l] is [out]."""
    cs, es = [], []
    for l in range(N_LAYERS - 1):
        a, e = A[l], E[l]
        cs.append((a.T @ e).abs() / a.shape[0])
        es.append((e ** 2).mean(0).sqrt())
    return cs, es


# ----------------------------------------------------------------------
# one epoch / one round of structure ops
# ----------------------------------------------------------------------
def train_epoch(pc: PCE, opt, sparse: Sparse | None, X, Y,
                rnd: int, n_ep: int) -> float:
    n = X.shape[0]
    steps = n // BATCH
    total = 0.0
    pc.train()
    for e in range(n_ep):
        g = torch.Generator(device="cpu").manual_seed(1000 + 7 * rnd + e)
        order = torch.randperm(n, generator=g)
        for s in range(steps):
            idx = order[s * BATCH:(s + 1) * BATCH].to(X.device)
            loss = pc.training_step({"img": X[idx], "y": Y[idx]}, s)
            opt.zero_grad()
            loss.backward()
            opt.step()
            if sparse is not None:
                sparse.project()
            total += loss.item()
    return total / (steps * n_ep)


def apply_ops(sparse: Sparse, cs, es, hungry, rng,
              mode: str) -> tuple[int, int, int, list]:
    """One prune+sprout round. mode 'A' uses the scores, 'C' ignores them."""
    deleted = strict = sprouted = 0
    new_edges: list[tuple] = []

    # Every weight matrix is [out, in]: row j = in-edges of unit j,
    # column i = out-edges of unit i.  Keep that convention everywhere.
    for l in range(N_LAYERS - 1):
        m = sparse.edges(l)
        w = sparse.w(l).detach().abs().cpu().numpy()
        prot = sparse.protected(l).cpu().numpy()
        c = cs[l].numpy()
        indeg = m.sum(1).copy()               # row sums = in-degree of j

        if mode == "C":
            h = np.zeros(N_W, bool)
            k = int(sum(hungry[l]))
            h[rng.choice(N_W, size=k, replace=False)] = True
        else:
            h = hungry[l]

        # ---- prune in-edges of the units that are NOT hungry -----------
        for j in range(N_W):
            if h[j]:
                continue
            k_strict = int(math.floor(RHO * indeg[j]))
            if indeg[j] > 1:
                strict += k_strict
            k = max(1, k_strict) if indeg[j] > 1 else 0
            if k <= 0:
                continue
            cand = [i for i in np.flatnonzero(m[j]) if not prot[j, i]]
            if not cand:
                continue
            if mode == "C":
                order = rng.permutation(len(cand))
                cand = [cand[p] for p in order]
            else:
                cand.sort(key=lambda i: w[j, i] * c[i, j])
            for i in cand:
                if k == 0:
                    break
                if indeg[j] <= 1:            # keep >=1 in-edge
                    break
                if m[:, i].sum() <= 1:       # keep >=1 out-edge of i
                    continue
                deleted += sparse.drop(l, j, [i])
                m[j, i] = False
                indeg[j] -= 1
                k -= 1

        # ---- sprout in-edges for the hungry ones ------------------------
        cur_indeg = m.sum(1)                 # row sums = in-degree of j
        for j in range(N_W):
            if not h[j]:
                continue
            s_j = max(1, int(round(RHO * cur_indeg[j])))
            cand = np.flatnonzero(~m[j]).tolist()
            if not cand:
                continue
            pick = rng.permutation(len(cand))[:s_j]
            chosen = [cand[int(p)] for p in pick]
            sprouted += sparse.sprout(l, j, chosen, rng)
            new_edges += [(l, j, i) for i in chosen]

    return deleted, strict, sprouted, new_edges


def build(seed: int):
    torch.manual_seed(seed)
    np.random.seed(seed)
    torch.cuda.manual_seed_all(seed)
    pc = PCE(make_arch(), iters=ITERS, e_lr=E_LR, w_lr=W_LR).to(DEVICE)
    pc.batch_size = BATCH
    return pc


def run(cond: str, seed: int, rounds: int, data, out_dir: str,
        target: float, n_ep: int = EPOCHS_PER_ROUND) -> dict:
    train_x, train_y, test_x, test_y = data
    sub_x, sub_y = fixed_subset(train_x, train_y)

    print("\n=== %s seed %d ===" % (cond, seed), flush=True)
    pc = build(seed)
    opt = pc.configure_optimizers()
    masks = make_mask()
    if cond == "D":                       # fully dense control, same width
        masks = [np.ones_like(m) for m in masks]
    sparse = Sparse(pc, masks)
    sparse.pc._opt = opt          # so drop/sprout can clear Adam state
    rng = np.random.default_rng(9000 + seed)

    budget = edge_budget(masks)
    print("start: %d edges (%.2f%%), per layer %s"
          % (budget["total"], 100 * budget["density"], budget["per_layer"]),
          flush=True)

    hist = []
    reached_at = None
    added_log: list[list[tuple]] = []      # per round: (l, j, i)
    t_start = time.time()

    for rnd in range(rounds):
        sparse.round = rnd
        t0 = time.time()
        # NOTE: the mask is re-applied every step for EVERY condition.  `B`
        # differs only in that no edges are added or removed -- otherwise the
        # zeroed weights would drift back to non-zero under Adam and `B` would
        # silently become a dense network, which is not the control we want.
        e_local = train_epoch(pc, opt, sparse, train_x, train_y, rnd, n_ep)
        acc = accuracy(pc, test_x, test_y)
        A, E = collect(pc, sub_x, sub_y)
        cs, es = scores(A, E)

        hungry = [(es[l] >= es[l].median()).tolist()
                  for l in range(N_LAYERS - 1)]
        rec = {"round": rnd, "acc": acc, "e_local": e_local,
               "seconds": time.time() - t0,
               "edges": sparse.add_counts(),
               "indeg_mean": [float(sparse.mask[l].sum(1).float().mean())
                              for l in range(N_LAYERS)],
               "hungry": [int(sum(h)) for h in hungry],
               "eps_rms": [float(es[l].mean()) for l in range(N_LAYERS - 1)],
               "deleted": 0, "sprouted": 0, "deleted_strict_floor": 0}

        if acc >= target and reached_at is None:
            reached_at = rnd

        if cond in ("A", "C"):
            d, strict, s, new_edges = apply_ops(sparse, cs, es, hungry,
                                                rng, cond)
            added_log.append(new_edges)
            rec.update(deleted=d, sprouted=s, deleted_strict_floor=strict)
            print("  r%02d acc=%.4f E=%.4f edges=%d -%d(floor=%d) +%d"
                  % (rnd, acc, e_local, sum(sparse.add_counts()), d, strict,
                     s), flush=True)
        else:
            print("  r%02d acc=%.4f E=%.4f edges=%d"
                  % (rnd, acc, e_local, sum(sparse.add_counts())), flush=True)

        hist.append(rec)

        # No early stop for any condition: a different number of rounds would
        # confound "did structure help" with "did it train longer".

    survive = {}
    if cond in ("A", "C") and added_log:
        for r_ in range(len(added_log)):
            keep = sum(1 for (l, j, i) in added_log[r_]
                       if bool(sparse.mask[l][j, i]))
            survive[r_] = {"added": len(added_log[r_]), "alive": keep}

    final = accuracy(pc, test_x, test_y)
    final_budget = edge_budget([m.bool().cpu().numpy() for m in sparse.mask])
    rec = {"cond": cond, "seed": seed, "hist": hist,
           "final_acc": final, "reached_target_at": reached_at,
           "target": target, "epochs_per_round": n_ep,
           "mask_budget": budget, "final_budget": final_budget,
           "survival": survive, "seconds": time.time() - t_start,
           "widths": [N_IN, N_W, N_W, N_W, N_OUT]}
    os.makedirs(out_dir, exist_ok=True)
    p = os.path.join(out_dir, "%s_seed%d.json" % (cond, seed))
    with open(p, "w", encoding="utf-8") as fh:
        json.dump(rec, fh)
    print("final acc=%.4f  edges=%d (%.1f%%)  %.0fs  wrote %s"
          % (final, final_budget["total"], 100 * final_budget["density"],
             rec["seconds"], p), flush=True)
    return rec


# ----------------------------------------------------------------------
# ceiling probe: what can a 16-wide net reach at all?
# ----------------------------------------------------------------------
def run_ceiling(seed: int, epochs: int, out_dir: str) -> dict:
    data = load_data()
    train_x, train_y, test_x, test_y = data
    out = {"seed": seed, "epochs": epochs, "curve": {}}

    for tag in ("dense16", "sparse12.5"):
        print("\n=== ceil %s seed %d ===" % (tag, seed), flush=True)
        pc = build(seed)
        opt = pc.configure_optimizers()
        masks = make_mask()
        if tag == "dense16":
            masks = [np.ones_like(m) for m in masks]
        sp = Sparse(pc, masks)
        sp.pc._opt = opt
        curve = []
        for r in range(epochs):
            sp.round = r
            e = train_epoch(pc, opt, sp, train_x, train_y, r, 1)
            if r % 5 == 4 or r == epochs - 1:
                a = accuracy(pc, test_x, test_y)
                curve.append({"epoch": r + 1, "acc": a, "e_local": e})
                print("  ep%02d acc=%.4f E=%.4f" % (r + 1, a, e), flush=True)
        out["curve"][tag] = curve
        out.setdefault("final", {})[tag] = curve[-1]["acc"]

    os.makedirs(out_dir, exist_ok=True)
    p = os.path.join(out_dir, "ceiling_seed%d.json" % seed)
    with open(p, "w", encoding="utf-8") as fh:
        json.dump(out, fh)
    print("wrote %s" % p, flush=True)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["ab", "ceil"], default="ab")
    ap.add_argument("--cond", nargs="+", default=["A", "B", "C", "D"])
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    ap.add_argument("--rounds", type=int, default=ROUNDS)
    ap.add_argument("--epochs", type=int, default=40, help="ceiling epochs")
    ap.add_argument("--epochs-per-round", type=int, default=EPOCHS_PER_ROUND)
    ap.add_argument("--target", type=float, default=None)
    ap.add_argument("--out", default=RESULTS)
    args = ap.parse_args()

    if args.mode == "ceil":
        for seed in args.seeds:
            run_ceiling(seed, args.epochs, args.out)
        return

    # 98.1% belongs to the 128-wide net; it is recorded in the report but is
    # NOT used as a stopping criterion for the 16-wide sparse runs.
    target = args.target if args.target is not None else 0.981

    data = load_data()
    for seed in args.seeds:
        for cond in args.cond:
            run(cond, seed, args.rounds, data, args.out, target,
                args.epochs_per_round)


if __name__ == "__main__":
    main()
