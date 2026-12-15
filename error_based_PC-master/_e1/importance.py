"""Which local importance score predicts the damage of deleting a hidden unit?

Cycle-3 step-1.  No new model, no retraining tricks: we take the official
ePC code as-is (PCE, error-based energy minimisation), train it, and then
ask a purely observational question:

    for each hidden unit j, we have six candidate scores.
    delete unit j -> test accuracy drops by d_j.
    which score ranks the d_j best?

Protocol (per the task brief):
  * MNIST via the repo's EMNIST(split="mnist") datamodule
  * MLP-4 (784->128->128->128->10), MSE, the Table-1 ePC row
  * official hyperparameters, 3 seeds
  * importance measured on a fixed 2000-sample train subset
  * ablation = "output zeroed" (multiply the unit's post-activation by 0)
  * one layer at a time, x in {0,10,30,50}%
  * Spearman against single-unit deletion, first hidden layer only

Everything is written to JSON so the report can be regenerated without
rerunning the GPUs.

Usage:
    python _e1/importance.py --stage all --seeds 0 1 2
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from itertools import combinations

import numpy as np
import torch
import torch.nn.functional as F

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(HERE)
sys.path.insert(0, REPO)

from get_arch import get_architecture  # noqa: E402
from pc_variants import get_pc_variant  # noqa: E402
from datamodules import get_datamodule  # noqa: E402

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
RESULTS = os.path.join(HERE, "results_imp")
CKPT = os.path.join(HERE, "ckpt")

# The repo's MLP-4: three GELU hidden layers of width 128, one Sigmoid head.
N_HIDDEN = 3
BATCH = 64


# ----------------------------------------------------------------------
# masking hook
# ----------------------------------------------------------------------
class Masker:
    """Zero the output of selected units in hidden layers l=0..2.

    A mask of shape [width] (or scalar 1.0) is broadcast over the batch.
    We install one forward hook per hidden layer, so the mask is applied
    *after* the activation, exactly "output set to zero".
    """

    def __init__(self, pc):
        self.pc = pc
        self.masks = [None] * N_HIDDEN
        self.handles = []
        for l in range(N_HIDDEN):
            self.handles.append(pc.layers[l].register_forward_hook(self._mk(l)))

    def _mk(self, l):
        def hook(module, inp, out):
            m = self.masks[l]
            if m is not None:
                return out * m
            return out
        return hook

    def set(self, l, idx=None):
        """idx=None -> no masking; idx=list -> zero those units."""
        width = self.pc.layers[l][0].out_features
        if idx is None:
            self.masks[l] = None
            return
        m = torch.ones(width, device=DEVICE)
        if isinstance(idx, (list, tuple, np.ndarray)):
            m[torch.tensor(list(idx), device=DEVICE, dtype=torch.long)] = 0.0
        else:  # scalar 1.0 / 0.0
            m = m * float(idx)
        self.masks[l] = m

    def clear(self):
        self.masks = [None] * N_HIDDEN

    def remove(self):
        for h in self.handles:
            h.remove()
        self.handles = []


# ----------------------------------------------------------------------
# data
# ----------------------------------------------------------------------
def get_splits(seed: int):
    """Train/test sets exactly as the repo builds them (final run = no val)."""
    dm = get_datamodule("EMNIST", True)(BATCH)
    dm.setup("fit")
    dm.setup("test")
    train_set = dm.train_set
    test_set = dm.test_set
    return train_set, test_set


def fixed_subset(ds, n: int, seed: int):
    """A fixed random subset of the *train* set, used for importance."""
    g = torch.Generator().manual_seed(12345 + seed)
    idx = torch.randperm(len(ds), generator=g)[:n].tolist()
    xs, ys = [], []
    for i in idx:
        img, y = ds[i]
        xs.append(img)
        ys.append(torch.as_tensor(y))
    x = torch.stack(xs)
    y = F.one_hot(torch.stack(ys).long(), 10).float()
    return x.to(DEVICE), y.to(DEVICE)


@torch.no_grad()
def accuracy(pc, x, y, bs: int = 512):
    pc.eval()
    correct = 0
    for i in range(0, len(x), bs):
        xb, yb = x[i:i + bs], y[i:i + bs]
        pc.forward(xb)              # y=None -> errors all zero
        pred = pc.y_pred(xb).argmax(1)
        correct += (pred == yb.argmax(1)).sum().item()
    return correct / len(x)


# ----------------------------------------------------------------------
# state collection
# ----------------------------------------------------------------------
def collect_states(pc, x, y, bs: int = 200):
    """Run ePC inference on every sample and keep h_l, eps_l for l=0..2.

    eps is the *equilibrated* error field produced by minimize_error_energy,
    i.e. it is the ePC analogue of dL/dh at the fixed point.
    """
    pc.eval()
    hs = [[] for _ in range(N_HIDDEN)]
    es = [[] for _ in range(N_HIDDEN)]
    for i in range(0, len(x), bs):
        xb, yb = x[i:i + bs], y[i:i + bs]
        # The error minimisation needs autograd internally, so grad mode must
        # stay on; only the recorded quantities are detached.
        with torch.enable_grad():
            pc.forward(xb, yb)
        with torch.no_grad():
            s = xb
            for l in range(N_HIDDEN):
                out = pc.layers[l](s)
                hs[l].append(out.detach().cpu())
                es[l].append(pc.errors[l].detach().cpu())
                s = out + pc.errors[l].detach()
        # head untouched: we only score hidden units
    H = [torch.cat(h).float() for h in hs]
    E = [torch.cat(e).float() for e in es]
    return H, E


# ----------------------------------------------------------------------
# the six scores
# ----------------------------------------------------------------------
def correlations(h: torch.Tensor) -> torch.Tensor:
    """|corr| matrix over units, shape [w, w]."""
    z = h - h.mean(0, keepdim=True)
    sd = z.std(0, unbiased=False).clamp_min(1e-8)
    z = z / sd
    c = (z.T @ z) / z.shape[0]
    return c.abs()


def compute_scores(H, E, W):
    """Return dict name -> list of per-layer score vectors.

    a. act_var     Var_t(h_j)
    b. fisher      E_t[ eps_j^2 ]
    c. taylor      |E_t[ eps_j * h_j ]|
    d. w_norm      ||W_col_j||_2   (incoming weights of unit j)
    e. redundancy  -max_{k!=j} |corr(h_j, h_k)|
    f. act_abs     E_t|h_j|        (extra: mean activation, signed-free)
    """
    out = {}
    out["act_var"] = [h.var(0, unbiased=False) for h in H]
    out["fisher"] = [(e ** 2).mean(0) for e in E]
    out["taylor"] = [(e * h).mean(0).abs() for e, h in zip(E, H)]
    out["w_norm"] = [w.detach().float().norm(dim=1).cpu() for w in W]
    out["redundancy"] = []
    for h in H:
        c = correlations(h)
        c.fill_diagonal_(-1.0)
        out["redundancy"].append(-c.max(dim=1).values)
    out["act_abs"] = [h.abs().mean(0) for h in H]
    return out


# ----------------------------------------------------------------------
# training
# ----------------------------------------------------------------------
def build(iters: int = 4, e_lr: float = 0.05, w_lr: float = 1e-4, seed: int = 0):
    torch.manual_seed(seed)
    np.random.seed(seed)
    torch.cuda.manual_seed_all(seed)
    arch = get_architecture(dataset="EMNIST", use_CELoss=False)
    PCE = get_pc_variant("EO", False)
    pc = PCE(arch, iters=iters, e_lr=e_lr, w_lr=w_lr).to(DEVICE)
    pc.batch_size = BATCH
    widths = [pc.layers[l][0].out_features for l in range(N_HIDDEN)]
    return pc, widths


def train(pc, train_set, epochs: int, log_every: int = 5):
    """The repo's own training loop, minus Lightning."""
    opt = pc.configure_optimizers()
    n = len(train_set)
    steps = n // BATCH
    t0 = time.time()
    for ep in range(epochs):
        g = torch.Generator().manual_seed(1000 + ep)
        order = torch.randperm(n, generator=g)
        pc.train()
        run = 0.0
        for s in range(steps):
            idx = order[s * BATCH:(s + 1) * BATCH]
            imgs, ys = [], []
            for i in idx.tolist():
                img, y = train_set[i]
                imgs.append(img)
                ys.append(torch.as_tensor(y))
            x = torch.stack(imgs).to(DEVICE)
            y = F.one_hot(torch.stack(ys).long(), 10).float().to(DEVICE)
            loss = pc.training_step({"img": x, "y": y}, s)
            opt.zero_grad()
            loss.backward()
            opt.step()
            run += loss.item()
        if (ep + 1) % log_every == 0 or ep == 0:
            print("  ep %2d/%d  E_local=%.4f  %.0fs"
                  % (ep + 1, epochs, run / steps, time.time() - t0), flush=True)
    return time.time() - t0


# ----------------------------------------------------------------------
# ablation
# ----------------------------------------------------------------------
def ablate(pc, x, y, layer: int, idx, base: float):
    """Zero `idx` units of `layer`, return accuracy and delta vs base."""
    mk = Masker(pc)
    try:
        mk.set(layer, idx)
        acc = accuracy(pc, x, y)
    finally:
        mk.remove()
    return acc, base - acc


def pick(scores, frac: float, mode: str = "low"):
    """Indices of the lowest `frac` scores (mode='low') -- i.e. least useful."""
    w = len(scores)
    k = int(round(frac * w))
    if k <= 0:
        return []
    order = torch.argsort(scores, descending=(mode == "high"))
    return order[:k].tolist()


# ----------------------------------------------------------------------
# spearman
# ----------------------------------------------------------------------
def rank(a):
    a = np.asarray(a, dtype=float)
    order = a.argsort()
    r = np.empty(len(a), dtype=float)
    r[order] = np.arange(len(a), dtype=float)
    # average ranks for ties
    _, inv, cnt = np.unique(a, return_inverse=True, return_counts=True)
    if (cnt > 1).any():
        sums = np.zeros(len(cnt))
        np.add.at(sums, inv, r)
        r = (sums / cnt)[inv]
    return r


def spearman(a, b):
    ra, rb = rank(a), rank(b)
    ra = ra - ra.mean()
    rb = rb - rb.mean()
    d = np.sqrt((ra ** 2).sum() * (rb ** 2).sum())
    return float((ra * rb).sum() / d) if d > 0 else 0.0


# ----------------------------------------------------------------------
# main experiment for one seed
# ----------------------------------------------------------------------
def run_seed(seed: int, epochs: int, n_imp: int, out_dir: str,
             do_single: bool, do_shapley: bool, n_shapley: int,
             n_single: int | None):
    print("\n=== seed %d ===" % seed, flush=True)
    train_set, test_set = get_splits(seed)

    # fixed test tensor for fast repeated evaluation
    tx, ty = [], []
    for i in range(len(test_set)):
        img, y = test_set[i]
        tx.append(img)
        ty.append(torch.as_tensor(y))
    TX = torch.stack(tx).to(DEVICE)
    TY = F.one_hot(torch.stack(ty).long(), 10).float().to(DEVICE)

    pc, widths = build(seed=seed)
    print("widths:", widths, flush=True)

    # The checkpoint is keyed on the training length: a 1-epoch smoke-test
    # weight file must never be silently reused for a 20-epoch run.
    base_path = os.path.join(CKPT, "epc_mlp4_seed%d_ep%d.pt" % (seed, epochs))
    if os.path.exists(base_path):
        pc.load_state_dict(torch.load(base_path, map_location=DEVICE))
        fit_s = 0.0
        print("loaded checkpoint", flush=True)
        # Keep the original wall-clock from the run that produced the
        # checkpoint; otherwise a re-scored run would report 0 s.
        prev = os.path.join(out_dir, "seed%d.json" % seed)
        if os.path.exists(prev):
            try:
                with open(prev, encoding="utf-8") as fh:
                    fit_s = float(json.load(fh).get("fit_seconds", 0.0))
            except (OSError, ValueError, KeyError):
                fit_s = 0.0
    else:
        fit_s = train(pc, train_set, epochs)
        os.makedirs(CKPT, exist_ok=True)
        torch.save(pc.state_dict(), base_path)

    base_acc = accuracy(pc, TX, TY)
    print("baseline acc = %.4f  (%.1fs)" % (base_acc, fit_s), flush=True)

    # ---- importance on a fixed train subset ----
    ix, iy = fixed_subset(train_set, n_imp, seed)
    t0 = time.time()
    H, E = collect_states(pc, ix, iy)
    W = [pc.layers[l][0].weight for l in range(N_HIDDEN)]
    scores = compute_scores(H, E, W)
    print("scores collected in %.1fs" % (time.time() - t0), flush=True)

    # ---- B: distributions ----
    dist = {}
    for k, v in scores.items():
        dist[k] = [{"min": float(s.min()), "median": float(s.median()),
                    "max": float(s.max()), "mean": float(s.mean())}
                   for s in v]

    # ---- C: deletion curves ----
    rng = np.random.default_rng(7000 + seed)
    curves = {}
    for l in range(N_HIDDEN):
        curves["layer%d" % l] = {}
        for frac in (0.0, 0.10, 0.30, 0.50):
            row = {}
            if frac == 0.0:
                for k in list(scores) + ["random"]:
                    row[k] = {"acc": base_acc, "deleted": 0, "reps": 1}
            else:
                for k, v in scores.items():
                    idx = pick(v[l], frac)
                    acc, d = ablate(pc, TX, TY, l, idx, base_acc)
                    row[k] = {"acc": acc, "delta": d, "deleted": len(idx)}
                # random control: 3 draws, keep the median
                accs = []
                for _ in range(3):
                    idx = rng.choice(widths[l], size=int(round(frac * widths[l])),
                                     replace=False).tolist()
                    accs.append(ablate(pc, TX, TY, l, idx, base_acc)[0])
                row["random"] = {"acc": float(np.median(accs)),
                                 "accs": accs,
                                 "deleted": int(round(frac * widths[l]))}
            curves["layer%d" % l]["%d" % int(frac * 100)] = row
        print("  layer%d curves done" % l, flush=True)

    # ---- D: single deletion + spearman, first hidden layer ----
    single = None
    shap = None
    if do_single:
        w0 = widths[0]
        cand = list(range(w0))
        sampled = False
        if n_single is not None and n_single < w0:
            cand = sorted(rng.choice(w0, size=n_single, replace=False).tolist())
            sampled = True
        t0 = time.time()
        real = []
        for j in cand:
            acc, d = ablate(pc, TX, TY, 0, [j], base_acc)
            real.append(d)
        single_s = time.time() - t0
        sp = {}
        for k, v in scores.items():
            sp[k] = spearman(v[0][cand].numpy(), real)
        single = {"layer": 0, "n_units": len(cand), "sampled": sampled,
                  "total_units": w0, "seconds": single_s,
                  "real_drop": real, "units": cand, "spearman": sp}
        print("  single-delete: %d units in %.1fs  %s"
              % (len(cand), single_s,
                 " ".join("%s=%+.3f" % (k, v) for k, v in sp.items())),
              flush=True)

        # ---- f: shapley, optional ----
        if do_shapley:
            t0 = time.time()
            shap_vals = []
            for j in cand:
                others = [u for u in range(w0) if u != j]
                accs = []
                for _ in range(n_shapley):
                    k = int(rng.integers(0, len(others) + 1))
                    sub = rng.choice(others, size=k, replace=False).tolist()
                    a_with = ablate(pc, TX, TY, 0, sub + [j], base_acc)[0]
                    a_without = ablate(pc, TX, TY, 0, sub, base_acc)[0] if sub else base_acc
                    # a_with < a_without when j is useful, so negate to make
                    # "higher = more important", matching real_drop.
                    accs.append(a_without - a_with)
                shap_vals.append(float(np.mean(accs)))
            shap = {"layer": 0, "n_units": len(cand), "n_subsets": n_shapley,
                    "seconds": time.time() - t0,
                    "spearman": spearman(np.array(shap_vals), real),
                    "values": shap_vals}
            print("  shapley: %d units x %d subsets in %.1fs  rho=%+.3f"
                  % (len(cand), n_shapley, time.time() - t0,
                     shap["spearman"]), flush=True)

    rec = {"seed": seed, "widths": widths, "baseline_acc": base_acc,
           "fit_seconds": fit_s, "n_importance_samples": n_imp,
           "distributions": dist, "curves": curves,
           "single_delete": single, "shapley": shap}
    os.makedirs(out_dir, exist_ok=True)
    p = os.path.join(out_dir, "seed%d.json" % seed)
    with open(p, "w", encoding="utf-8") as fh:
        json.dump(rec, fh)
    print("wrote", p, flush=True)
    return rec


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    ap.add_argument("--epochs", type=int, default=20)
    ap.add_argument("--n-imp", type=int, default=2000)
    ap.add_argument("--no-single", action="store_true")
    ap.add_argument("--shapley", action="store_true")
    ap.add_argument("--n-shapley", type=int, default=20)
    ap.add_argument("--n-single", type=int, default=None)
    ap.add_argument("--out", default=RESULTS)
    args = ap.parse_args()

    for s in args.seeds:
        run_seed(s, args.epochs, args.n_imp, args.out,
                 not args.no_single, args.shapley, args.n_shapley,
                 args.n_single)


if __name__ == "__main__":
    main()
