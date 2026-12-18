"""Prune-and-sprout on the rho=0.20 sparse S1 regression start (cycle 3, step 3).

Protocol (brief 2, verbatim where it matters):
  * data: S1 split from ``results_reg/data.npz`` (80k/20k/20k), fixed
  * net: 20 -> 16 -> 16 -> 1, tanh hidden, linear output, ePC (PCE unmodified)
  * start: the rho=0.20 mask shared by all seeds (W1 64, W2 55, W3 16)
  * each round: train 2 epochs with the current mask, then
      - collect h and eps on a fixed 2000-sample train subset
      - c_ij = |<eps_j, h_i>|, e_j = ||eps_j|| (RMS over samples)
      - hungry_j = e_j >= layer median (exactly 8 per layer)
      - prune in-edges of the NON-hungry j: score |w_ij| * c_ij ascending,
        max(1, floor(0.1 * indeg_j)) edges, never the last in-edge of a unit
        nor the last out-edge of an input, never a protected edge
      - sprout in-edges of the HUNGRY j: max(1, round(0.1 * indeg_j)) random
        missing edges, |w| = 1e-2, random sign, protected for 5 rounds
  * 20 rounds = 40 epochs total
  * conditions:
      A  prune + sprout by score
      B  same start, no surgery
      C  random hungry set + random prune choice (control for the gate)
      Z  fresh random sparse mask, per-layer edge count matched to A's median
         final budget, trained with no surgery
      D  fully dense 20-16-16-1, same schedule

The ePC core is untouched: the repo's PCE.forward / minimize_error_energy /
E_local / training_step / configure_optimizers are called as-is. Structure
enters only as (a) a 0/1 mask multiplied into the weight in forward and
(b) zeroing / re-initialising individual weights between rounds.
"""
from __future__ import annotations

import argparse
import glob
import json
import math
import os
import statistics as st
import sys
import time

import numpy as np
import torch

import lightning  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(HERE)
sys.path.insert(0, REPO)
sys.path.insert(0, HERE)

import reg_sparse as rs  # noqa: E402
from reg_epc import pooled_eval, BATCH  # noqa: E402

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
N_IN, N_W, N_OUT = 20, 16, 1
N_LAYERS = 3          # W1, W2, W3
MASKED = 2            # only W1 and W2 take part in structure ops
S_FEATURES = [0, 1, 2, 3]   # f(x) = tanh(x0+x1) + 0.7*x2*x3
PROTECT = 5
NEW_W = 1e-2
FRAC = 0.10
RHO_START = 0.20
ITERS = 4
W_LR = 1e-4
ROUNDS = 20
EPOCHS_PER_ROUND = 2
SUBSET_N = 2000
SUBSET_SEED = 12345
OUT_DIR = os.path.join(HERE, "results_struct")
S1_DATA = os.path.join(HERE, "results_reg", "data.npz")


# ---------------------------------------------------------------------------
# data
# ---------------------------------------------------------------------------
def load_data():
    d = np.load(S1_DATA)
    tr_x = torch.from_numpy(d["x_train"]).float().to(DEVICE)
    tr_y = torch.from_numpy(d["y_train"]).float().reshape(-1, 1).to(DEVICE)
    te_x = torch.from_numpy(d["x_test"]).float().to(DEVICE)
    te_y = torch.from_numpy(d["y_test"]).float().reshape(-1, 1).to(DEVICE)
    return tr_x, tr_y, te_x, te_y


def fixed_subset(x, y, n=SUBSET_N, seed=SUBSET_SEED):
    g = torch.Generator(device="cpu").manual_seed(seed)
    idx = torch.randperm(x.shape[0], generator=g)[:n].to(x.device)
    return x[idx], y[idx]


def _noop_log(*args, **kwargs):
    return None


# ---------------------------------------------------------------------------
# sparse structure bookkeeping
# ---------------------------------------------------------------------------
class Sparse:
    """Owns the masks, the protection clock and Adam-state hygiene."""

    def __init__(self, pc, masks, opt):
        self.pc = pc
        self.opt = opt
        self.mask = [torch.as_tensor(np.asarray(m), dtype=torch.bool,
                                     device=DEVICE) for m in masks]
        self.birth = [torch.full(m.shape, -10 ** 6, dtype=torch.long,
                                 device=DEVICE) for m in self.mask]
        self.round = 0
        with torch.no_grad():
            for l in range(MASKED):
                self._w(l).mul_(self.mask[l].to(self._w(l).dtype))

    def _lin(self, l):
        return self.pc.layers[l][0]

    def _w(self, l):
        return self._lin(l).weight.data

    def w_abs(self, l):
        return self._w(l).detach().abs().cpu().numpy()

    def mask_np(self, l):
        return self.mask[l].bool().cpu().numpy()

    def protected(self, l):
        # An edge born at the end of round r is protected from pruning in
        # rounds r+1 .. r+PROTECT (PROTECT full rounds of structure ops).
        d = self.round - self.birth[l]
        return ((d > 0) & (d <= PROTECT)).cpu().numpy()

    def project(self):
        """Re-apply the mask (and sync the module buffer) after opt.step()."""
        with torch.no_grad():
            for l in range(MASKED):
                self._lin(l).mask.copy_(self.mask[l])
                self._w(l).mul_(self.mask[l].to(self._w(l).dtype))

    def _reset_adam(self, l, js, is_):
        p = self._lin(l).weight
        stt = self.opt.state.get(p)
        if not stt or "exp_avg" not in stt:
            return
        with torch.no_grad():
            stt["exp_avg"][js, is_] = 0.0
            stt["exp_avg_sq"][js, is_] = 0.0

    def drop(self, l, j, is_):
        if not len(is_):
            return 0
        js = torch.full((len(is_),), j, dtype=torch.long, device=DEVICE)
        ii = torch.as_tensor(is_, dtype=torch.long, device=DEVICE)
        with torch.no_grad():
            self._w(l)[js, ii] = 0.0
        self.mask[l][js, ii] = False
        self._lin(l).mask.copy_(self.mask[l])
        self._reset_adam(l, js, ii)
        return len(is_)

    def sprout(self, l, j, is_, rng):
        if not len(is_):
            return 0
        js = torch.full((len(is_),), j, dtype=torch.long, device=DEVICE)
        ii = torch.as_tensor(is_, dtype=torch.long, device=DEVICE)
        sign = rng.choice([-1.0, 1.0], size=len(is_))
        with torch.no_grad():
            self._w(l)[js, ii] = torch.as_tensor(
                sign * NEW_W, dtype=self._w(l).dtype, device=DEVICE)
        self.mask[l][js, ii] = True
        self._lin(l).mask.copy_(self.mask[l])
        self.birth[l][js, ii] = self.round
        self._reset_adam(l, js, ii)
        return len(is_)

    def counts(self):
        return [int(m.sum()) for m in self.mask]


# ---------------------------------------------------------------------------
# stats / training
# ---------------------------------------------------------------------------
@torch.no_grad()
def test_r2(pc, x, y):
    return pooled_eval(pc, x, y)["r2_pooled"]


def collect(pc, x, y, bs=200):
    """Inputs to every linear and the equilibrated error of every masked layer."""
    pc.eval()
    A = [[] for _ in range(N_LAYERS)]
    E = [[] for _ in range(MASKED)]
    for i in range(0, x.shape[0], bs):
        xb, yb = x[i:i + bs], y[i:i + bs]
        with torch.enable_grad():
            pc.forward(xb, yb)
        with torch.no_grad():
            s = xb
            for l in range(N_LAYERS):
                A[l].append(s.detach().cpu())
                if l < MASKED:
                    E[l].append(pc.errors[l].detach().cpu())
                    s = pc.layers[l](s) + pc.errors[l].detach()
    return ([torch.cat(a).float() for a in A],
            [torch.cat(e).float() for e in E])


def scores(A, E):
    """c[l] is [in, out]; e[l] is [out] (RMS over samples)."""
    cs, es = [], []
    for l in range(MASKED):
        a, e = A[l], E[l]
        cs.append((a.T @ e).abs() / a.shape[0])
        es.append((e ** 2).mean(0).sqrt())
    return cs, es


def hungry_sets(es):
    """Exactly 8 hungry units per layer; median rule with a top-8 fallback."""
    out, tie_fix = [], []
    for l in range(MASKED):
        e = es[l].float()
        # True median for 16 values (torch.median returns the lower middle
        # value for even n, which would put 9 units above the threshold).
        med = torch.quantile(e, 0.5)
        h = (e >= med)
        fix = bool(int(h.sum()) != N_W // 2)
        if fix:
            h = torch.zeros_like(e, dtype=torch.bool)
            h[torch.argsort(e, descending=True)[: N_W // 2]] = True
        out.append(h.cpu().numpy())
        tie_fix.append(fix)
    return out, tie_fix


def train_round(pc, opt, sparse, X, Y, n_ep, order_gen):
    """Train ``n_ep`` epochs with the same shuffle order as Lightning's
    DataLoader (RandomSampler draws one ``torch.randperm(n)`` per epoch from a
    generator seeded with the run seed)."""
    n = X.shape[0]
    steps = n // BATCH
    total = 0.0
    pc.train()
    for e in range(n_ep):
        order = torch.randperm(n, generator=order_gen)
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


# ---------------------------------------------------------------------------
# one structure round
# ---------------------------------------------------------------------------
def apply_ops(sp, cs, es, hungry, rng, mode):
    deleted = sprouted = blocked = 0
    new_edges = []
    gate = []

    for l in range(MASKED):
        m = sp.mask_np(l)
        w = sp.w_abs(l)
        prot = sp.protected(l)
        c = cs[l].numpy()
        indeg = m.sum(1).copy()
        h = hungry[l]

        if mode == "C":
            h = np.zeros(N_W, bool)
            h[rng.choice(N_W, size=N_W // 2, replace=False)] = True
        gate.append(int(sum(1 << j for j in np.flatnonzero(h))))

        # prune in-edges of the non-hungry units
        for j in range(N_W):
            if h[j]:
                continue
            k = max(1, int(math.floor(FRAC * indeg[j]))) if indeg[j] > 1 else 0
            if k <= 0:
                continue
            cand = [i for i in np.flatnonzero(m[j]) if not prot[j, i]]
            if not cand:
                blocked += k
                continue
            if mode == "C":
                rng.shuffle(cand)
            else:
                cand.sort(key=lambda i: w[j, i] * c[i, j])
            for i in cand:
                if k == 0 or indeg[j] <= 1:
                    break
                if m[:, i].sum() <= 1:      # keep every input >= 1 out-edge
                    continue
                deleted += sp.drop(l, j, [i])
                m[j, i] = False
                indeg[j] -= 1
                k -= 1

        # sprout in-edges of the hungry units
        cur_indeg = m.sum(1)
        for j in range(N_W):
            if not h[j]:
                continue
            s_j = max(1, int(math.floor(FRAC * cur_indeg[j] + 0.5)))
            cand = np.flatnonzero(~m[j]).tolist()
            if not cand:
                continue
            take = min(s_j, len(cand))
            chosen = [cand[int(p)] for p in
                      rng.permutation(len(cand))[:take]]
            sprouted += sp.sprout(l, j, chosen, rng)
            new_edges += [(l, j, i) for i in chosen]

    return deleted, sprouted, blocked, new_edges, gate


def recovery_w1(sp):
    """Fraction of W1 edges whose input is one of the four true features."""
    m = sp.mask_np(0)
    total = int(m.sum())
    if total == 0:
        return 0.0
    hit = int(m[:, S_FEATURES].sum())
    return hit / total


# ---------------------------------------------------------------------------
# fresh random mask with a target per-layer edge count (zero model)
# ---------------------------------------------------------------------------
def fresh_mask(targets, seed):
    rng = np.random.default_rng(7000 + seed)
    out = []
    for rows, cols, tgt in zip([N_W, N_W], [N_IN, N_W], targets):
        m = np.zeros((rows, cols), bool)
        take = min(int(tgt), rows * cols)
        flat = rng.choice(rows * cols, size=take, replace=False)
        m.ravel()[flat] = True
        rs._repair(m, rng, need_in=True, need_out=True)
        out.append(m)
    return out


def a_targets(out_dir):
    """Median per-layer final edge count over the A seeds already on disk."""
    rows = []
    for p in sorted(glob.glob(os.path.join(out_dir, "A_seed*.json"))):
        with open(p, encoding="utf-8") as fh:
            d = json.load(fh)
        rows.append(d["final_edges"][:MASKED])
    if not rows:
        return None
    return [int(round(st.median(r[l] for r in rows))) for l in range(MASKED)]


# ---------------------------------------------------------------------------
# one run
# ---------------------------------------------------------------------------
def run(cond, seed, e_lr, rounds=ROUNDS, n_ep=EPOCHS_PER_ROUND,
        limit_train=1.0, out_dir=OUT_DIR, targets=None):
    torch.manual_seed(seed)
    np.random.seed(seed)
    torch.cuda.manual_seed_all(seed)
    lightning.seed_everything(seed, workers=True)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False

    tr_x, tr_y, te_x, te_y = load_data()
    if limit_train < 1.0:
        k = max(BATCH * 4, int(tr_x.shape[0] * limit_train))
        tr_x, tr_y = tr_x[:k], tr_y[:k]
    sub_x, sub_y = fixed_subset(tr_x, tr_y)

    if cond == "D":
        pc = rs.PCE(rs.build_arch(None), iters=ITERS, e_lr=e_lr, w_lr=W_LR).to(DEVICE)
        sp = None
        start_edges = [N_IN * N_W, N_W * N_W]
        tag_mask = "dense"
    else:
        if cond == "Z":
            if targets is None:
                targets = a_targets(out_dir)
            if targets is None:
                raise SystemExit("Z needs A results first (or --targets)")
            masks = fresh_mask(targets, seed)
            tag_mask = "fresh_random_%s" % targets
        else:
            masks, _ = rs.make_masks_for_rho(RHO_START)
            tag_mask = "rho0.20_shared"
        pc = rs.PCE(rs.build_arch(masks), iters=ITERS, e_lr=e_lr,
                    w_lr=W_LR).to(DEVICE)
        pc.batch_size = BATCH
        opt = pc.configure_optimizers()
        sp = Sparse(pc, masks, opt)
        start_edges = sp.counts()

    pc.batch_size = BATCH
    if sp is None:
        opt = pc.configure_optimizers()

    # PCE.training_step calls Lightning's self.log(); outside a Trainer it emits
    # a warning on every batch.  Silence only the logging hook, not the math.
    pc.log = _noop_log

    rng = np.random.default_rng(9000 + 101 * seed + ord(cond))
    order_gen = torch.Generator().manual_seed(seed)
    hist = []
    t0 = time.time()
    print("\n=== %s seed %d e_lr=%.4g rounds=%d ep/round=%d limit=%.3f ==="
          % (cond, seed, e_lr, rounds, n_ep, limit_train), flush=True)
    print("start edges W1/W2/W3=%s  mask=%s"
          % (start_edges + [N_W * N_OUT], tag_mask), flush=True)

    for rnd in range(rounds):
        sp_round = rnd
        if sp is not None:
            sp.round = sp_round
        tr = time.time()
        loss = train_round(pc, opt, sp, tr_x, tr_y, n_ep, order_gen)
        r2_before = test_r2(pc, te_x, te_y)

        rec = {"round": rnd, "train_loss": loss,
               "test_r2_before_ops": r2_before,
               "seconds": round(time.time() - tr, 2)}

        if sp is not None:
            rec["edges"] = sp.counts()
            rec["w1_recovery"] = recovery_w1(sp)
        elif cond == "D":
            rec["edges"] = [N_IN * N_W, N_W * N_W, N_W * N_OUT]

        if cond in ("A", "C"):
            A, E = collect(pc, sub_x, sub_y)
            cs, es = scores(A, E)
            hungry, tie_fix = hungry_sets(es)
            prot_frac = [float(sp.protected(l).sum()) / max(1, int(sp.mask[l].sum()))
                         for l in range(MASKED)]
            prev = hist[-1]["hungry_mask"] if hist else None
            cur_h = [int(sum(1 << j for j in np.flatnonzero(h))) for h in hungry]
            overlap = None
            if prev is not None:
                overlap = []
                for p, c in zip(prev, cur_h):
                    same = bin(p & c).count("1")
                    union = bin(p | c).count("1")
                    overlap.append(same / union if union else 0.0)
            rec.update({
                "hungry_mask": cur_h,
                "hungry_tie_fix": tie_fix,
                "hungry_jaccard_prev": overlap,
                "eps_rms": [[round(float(v), 6) for v in es[l]] for l in range(MASKED)],
                "eps_median": [float(es[l].median()) for l in range(MASKED)],
                "eps_cv": [float(es[l].std() / es[l].mean()) for l in range(MASKED)],
                "protected_frac": prot_frac,
            })
            d, s, blocked, new_edges, gate = apply_ops(
                sp, cs, es, hungry, rng, cond)
            rec["gate_mask"] = gate
            if cond == "C":
                # Random gate actually used by condition C; epsilon stats above
                # are still recorded so the report can verify the random gate
                # is unrelated to the epsilon gate.
                rec["gate_random"] = True
            rec.update({"deleted": d, "sprouted": s,
                        "blocked_by_protection": blocked,
                        "new_edges": len(new_edges)})
            r2_after = test_r2(pc, te_x, te_y)
            rec["test_r2_after_ops"] = r2_after
            print("  r%02d loss=%.5f R2=%.4f edges=%s -%d +%d (blocked %d) "
                  "prot=%.3f R2_after=%.4f"
                  % (rnd, loss, r2_before, sp.counts(), d, s, blocked,
                     float(np.mean(prot_frac)), r2_after), flush=True)
        else:
            print("  r%02d loss=%.5f R2=%.4f" % (rnd, loss, r2_before),
                  flush=True)
        hist.append(rec)

    final_edges = sp.counts() if sp is not None else [N_IN * N_W, N_W * N_W]
    w1_rec = [h["w1_recovery"] for h in hist if "w1_recovery" in h]
    ep_del = sum(h.get("deleted", 0) for h in hist)
    ep_spr = sum(h.get("sprouted", 0) for h in hist)
    rec = {
        "cond": cond,
        "seed": seed,
        "e_lr": e_lr,
        "rounds": rounds,
        "epochs_per_round": n_ep,
        "total_epochs": rounds * n_ep,
        "limit_train": limit_train,
        "recipe": {
            "e_lr": e_lr, "w_lr": W_LR, "iters": ITERS, "batch_size": BATCH,
            "optimizer": "torch.optim.Adam(pc.layers.parameters(), lr=w_lr)",
            "weight_decay": 0.0, "loss": "MSE (0.5*sum)",
            "hidden": "tanh", "output": "linear",
        },
        "start_edges": start_edges + [N_W * N_OUT],
        "final_edges": final_edges + [N_W * N_OUT],
        "targets": targets if cond == "Z" else None,
        "headline_r2": hist[-1]["test_r2_before_ops"],
        "final_test_r2": test_r2(pc, te_x, te_y),
        "w1_recovery_first": w1_rec[0] if w1_rec else None,
        "w1_recovery_last": w1_rec[-1] if w1_rec else None,
        "w1_recovery_series": w1_rec,
        "deleted_total": ep_del,
        "sprouted_total": ep_spr,
        "hist": hist,
        "seconds": round(time.time() - t0, 1),
    }
    os.makedirs(out_dir, exist_ok=True)
    path = os.path.join(out_dir, "%s_seed%d.json" % (cond, seed))
    with open(path, "w", encoding="utf-8") as fh:
        json.dump(rec, fh, indent=2)
    print("FINAL %s seed=%d headline_r2=%.5f final_r2=%.5f edges=%s %.0fs -> %s"
          % (cond, seed, rec["headline_r2"], rec["final_test_r2"],
             rec["final_edges"], rec["seconds"], path), flush=True)
    return rec


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cond", nargs="+", default=["A", "B", "C", "Z", "D"])
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    ap.add_argument("--e-lr", type=float, required=True)
    ap.add_argument("--rounds", type=int, default=ROUNDS)
    ap.add_argument("--epochs-per-round", type=int, default=EPOCHS_PER_ROUND)
    ap.add_argument("--limit-train", type=float, default=1.0)
    ap.add_argument("--targets", type=int, nargs=2, default=None,
                    help="zero-model per-layer edges (default: read A results)")
    ap.add_argument("--out", default=OUT_DIR)
    ap.add_argument("--shard", type=int, default=0)
    ap.add_argument("--nshards", type=int, default=1)
    args = ap.parse_args()

    cases = [(c, s) for c in args.cond for s in args.seeds]
    for i, (cond, seed) in enumerate(cases):
        if i % args.nshards != args.shard:
            continue
        run(cond, seed, args.e_lr, rounds=args.rounds,
            n_ep=args.epochs_per_round, limit_train=args.limit_train,
            out_dir=args.out, targets=args.targets)


if __name__ == "__main__":
    main()
