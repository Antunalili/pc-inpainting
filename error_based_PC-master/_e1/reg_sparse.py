"""Random fixed sparse masks on the S1 regression task (cycle 3, step 2).

This step does NOT grow anything: it measures the relation between edge
density and test R^2 on the same synthetic feature-selection dataset used by
S1 (``results_reg/data.npz``), so that the density hitting test R^2 ~= 0.65-0.70
can serve as the sparse starting point for the next round's structure growth.

Hard constraints copied from the brief:
  * data: same S1 split (80k / 20k / 20k, seed fixed), loaded from results_reg
  * network: 20 -> 16 -> 16 -> 1, tanh hidden, linear output
  * recipe: e_lr = 0.005, 25 epochs, everything else as S1 (calibrated config)
  * sparsity: density rho in {10%, 15%, 20%, 30%, 50%} applied ONLY to W1
    (20->16) and W2 (16->16); W3 (16->1) stays dense (16 edges)
  * connectivity: every hidden unit >= 1 in and >= 1 out, every input >= 1 out
  * mask fixed: same mask for all 3 seeds at a given density (mask seed
    derived ONLY from the density, never from the run seed)
  * 3 seeds; report median and each seed

The ePC core is untouched: ``PCE.forward`` / ``minimize_error_energy`` /
``E_local`` / ``training_step`` / ``configure_optimizers`` come straight from
the repo. Sparsity enters only as a 0/1 mask on the two masked ``MaskedLinear``
layers (weight * mask in forward), i.e. a fixed-mask network, not a growing
one. ``W3`` is the repo ``MyLinear`` untouched.

Mask construction (per density):
  1. start from an all-False mask of shape [out, in]
  2. fill exactly ceil(rho * out * in) edges uniformly at random without
     replacement
  3. repair the connectivity constraints deterministically with the same
     fixed rng: add edges for every hidden unit with zero in-degree or
     zero out-degree, and every input with zero out-degree
This only ever adds edges, so the realised density is >= rho; the effective
edge counts are reported and used in the summary table.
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
from torch import nn
from torch.nn import functional as F

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(HERE)
sys.path.insert(0, REPO)
sys.path.insert(0, HERE)

import lightning  # noqa: E402
from lightning import Trainer  # noqa: E402

from pc_e import PCE  # noqa: E402
from get_arch import MyLinear  # noqa: E402
from reg_epc import (  # noqa: E402
    RegressionDataModule,
    pooled_eval,
    OFFICIAL,
    DEVICE,
    BATCH,
)

OUT_DIR = os.path.join(HERE, "results_reg_sparse")
S1_DATA = os.path.join(HERE, "results_reg", "data.npz")
N_IN, N_W, N_OUT = 20, 16, 1
RHO_GRID = [0.10, 0.15, 0.20, 0.30, 0.50]
E_LR = 0.005
EPOCHS = 25
SEEDS = [0, 1, 2]

# Deviations from the brief, listed in the report's first line.
DEVIATIONS = [
    "W3 是 MyLinear(16, 1) 全连（16 条边），与 S1 一致；掩码只作用于 W1/W2。",
    "掩码由密度派生的固定种子生成，3 个训练 seed 共用同一掩码（符合要求）。",
    "连通修复只会加边，因此实际密度可能略高于目标 rho；逐层实际边数在报告中按实际值列出。",
]


# --------------------------------------------------------------------------
# masked linear
# --------------------------------------------------------------------------

class MaskedLinear(MyLinear):
    """MyLinear init + frozen boolean mask applied to the weight in forward.

    ``mask`` is a [out, in] bool tensor registered as a buffer. The bias is
    left unmasked (the brief constrains only edge masks).
    """

    def __init__(self, n_in: int, n_out: int, mask: np.ndarray):
        super().__init__(n_in, n_out)
        self.register_buffer("mask", torch.as_tensor(np.asarray(mask, dtype=bool),
                                                    dtype=torch.bool))

    def forward(self, x):  # type: ignore[override]
        return F.linear(x, self.weight * self.mask.to(self.weight.dtype), self.bias)


def build_arch(masks: list[np.ndarray] | None):
    """20 -> 16 -> 16 -> 1. masks is [m1, m2] or None for the dense control."""
    if masks is None:
        lin1, lin2 = MyLinear(N_IN, N_W), MyLinear(N_W, N_W)
    else:
        lin1, lin2 = MaskedLinear(N_IN, N_W, masks[0]), MaskedLinear(N_W, N_W, masks[1])
    return [
        nn.Sequential(lin1, nn.Tanh()),
        nn.Sequential(lin2, nn.Tanh()),
        nn.Sequential(MyLinear(N_W, N_OUT)),
    ]


# --------------------------------------------------------------------------
# fixed random sparse masks with connectivity constraints
# --------------------------------------------------------------------------

def _repair(m: np.ndarray, rng: np.random.Generator, need_in: bool, need_out: bool):
    """Add edges until every row (out-unit) has an in-edge and every column
    (in-unit) has an out-edge. Deterministic given rng. Returns number added."""
    added = 0
    n_out, n_in = m.shape
    if need_in:
        for j in range(n_out):
            if not m[j].any():
                i = int(rng.integers(0, n_in))
                m[j, i] = True
                added += 1
    if need_out:
        for i in range(n_in):
            if not m[:, i].any():
                j = int(rng.integers(0, n_out))
                m[j, i] = True
                added += 1
    return added


def make_mask(rho: float, rows: int, cols: int, mask_seed: int,
              need_in: bool, need_out: bool) -> tuple[np.ndarray, dict]:
    """Exactly ceil(rho*rows*cols) random edges, then connectivity repair."""
    rng = np.random.default_rng(mask_seed)
    total = rows * cols
    target = min(total, max(1, int(math.ceil(rho * total))))
    m = np.zeros((rows, cols), dtype=bool)
    pick = rng.choice(total, size=target, replace=False)
    m.ravel()[pick] = True
    added = _repair(m, rng, need_in, need_out)
    info = {
        "target_rho": rho,
        "target_edges": target,
        "realised_edges": int(m.sum()),
        "repair_added": added,
        "density_realised": float(m.sum() / total),
    }
    return m, info


def make_masks_for_rho(rho: float, seed_base: int = 20241217):
    """masks for W1 and W2 at a given density.

    W1 (20->16): every hidden unit (row) >=1 in-edge, every input (col)
    >=1 out-edge. W2 (16->16): every unit >=1 in and >=1 out (both row and col
    sums >= 1). Mask seed depends only on rho so a density's mask is shared by
    all training seeds.
    """
    s1 = seed_base + int(round(rho * 10000)) * 2 + 0
    s2 = seed_base + int(round(rho * 10000)) * 2 + 1
    m1, i1 = make_mask(rho, N_W, N_IN, s1, need_in=True, need_out=True)
    m2, i2 = make_mask(rho, N_W, N_W, s2, need_in=True, need_out=True)
    return [m1, m2], {"W1": i1, "W2": i2}


def check_connectivity(m1: np.ndarray, m2: np.ndarray) -> dict:
    return {
        "W1_every_hidden_in": bool((m1.sum(1) >= 1).all()),
        "W1_every_input_out": bool((m1.sum(0) >= 1).all()),
        "W2_every_unit_in": bool((m2.sum(1) >= 1).all()),
        "W2_every_unit_out": bool((m2.sum(0) >= 1).all()),
        "W1_min_indeg": int(m1.sum(1).min()),
        "W1_min_outdeg": int(m1.sum(0).min()),
        "W2_min_indeg": int(m2.sum(1).min()),
        "W2_min_outdeg": int(m2.sum(0).min()),
    }


def total_params(masks) -> int:
    """Trainable parameters of the masked 20-16-16-1 network (biases included)."""
    if masks is None:
        n_lin = N_IN * N_W + N_W * N_W + N_W * N_OUT
    else:
        n_lin = int(masks[0].sum()) + int(masks[1].sum()) + N_W * N_OUT
    n_bias = N_W + N_W + N_OUT
    return n_lin + n_bias


# --------------------------------------------------------------------------
# run one (rho, seed)
# --------------------------------------------------------------------------

def run_one(rho: float, seed: int, masks, epochs: int = EPOCHS,
            e_lr: float = E_LR, tag: str | None = None) -> dict:
    os.makedirs(OUT_DIR, exist_ok=True)
    lightning.seed_everything(seed, workers=True)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False

    dm = RegressionDataModule(batch_size=BATCH, seed=seed)
    pc = PCE(build_arch(masks), iters=OFFICIAL["iters"], e_lr=e_lr,
             w_lr=OFFICIAL["w_lr"])

    from reg_epc import RegCallback, make_trainer
    cb = RegCallback()
    trainer = make_trainer(epochs, cb, 1.0, 50)

    t0 = time.time()
    trainer.fit(pc, datamodule=dm)
    fit_s = time.time() - t0

    d = np.load(S1_DATA)
    test = pooled_eval(pc, torch.from_numpy(d["x_test"]), torch.from_numpy(d["y_test"]))
    val = pooled_eval(pc, torch.from_numpy(d["x_val"]), torch.from_numpy(d["y_val"]))
    train = pooled_eval(pc, torch.from_numpy(d["x_train"]), torch.from_numpy(d["y_train"]))

    rec = {
        "rho": rho,
        "seed": seed,
        "tag": tag or ("sparse_rho%g_seed%d" % (rho, seed)),
        "recipe": {**OFFICIAL, "e_lr": e_lr, "epochs": epochs, "limit_train": 1.0},
        "architecture": "20-16-16-1 (tanh hidden, linear output)",
        "init": "MyLinear orthogonal(gain=relu) + zero bias",
        "loss": "MSE (0.5 * sum, as in pc_e.PCE.class_loss)",
        "metric": "pooled R2 on test (20000 samples)",
        "n_params": total_params(masks),
        "edge_counts": {
            "W1": int(masks[0].sum()) if masks is not None else N_IN * N_W,
            "W2": int(masks[1].sum()) if masks is not None else N_W * N_W,
            "W3": N_W * N_OUT,
            "total_masked_layers": (int(masks[0].sum()) + int(masks[1].sum()))
            if masks is not None else N_IN * N_W + N_W * N_W,
            "total_all_layers": (int(masks[0].sum()) + int(masks[1].sum()) + N_W * N_OUT)
            if masks is not None else N_IN * N_W + N_W * N_W + N_W * N_OUT,
        },
        "connectivity": check_connectivity(*masks) if masks is not None else None,
        "device": DEVICE,
        "fit_seconds": round(fit_s, 2),
        "epoch_losses": cb.epoch_log,
        "test": test,
        "val": val,
        "train": train,
        "test_r2_over_r2max": test["r2_pooled"] / 0.85,
        "diverged": bool(
            not np.isfinite(test["r2_pooled"]) or test["r2_pooled"] < -1.0
            or np.isnan(test["mse"])
        ),
    }
    path = os.path.join(OUT_DIR, "%s.json" % (tag or ("sparse_rho%g_seed%d" % (rho, seed))))
    with open(path, "w", encoding="utf-8") as fh:
        json.dump(rec, fh, indent=2)
    print("RESULT rho=%.3g seed=%d e_lr=%.4g test_r2=%.5f r2/r2max=%.4f fit=%.1fs -> %s"
          % (rho, seed, e_lr, test["r2_pooled"], rec["test_r2_over_r2max"], fit_s, path),
          flush=True)
    return rec


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--rhos", type=float, nargs="+", default=RHO_GRID)
    ap.add_argument("--seeds", type=int, nargs="+", default=SEEDS)
    ap.add_argument("--epochs", type=int, default=EPOCHS)
    ap.add_argument("--e-lr", type=float, default=E_LR)
    ap.add_argument("--tag-prefix", default="sparse")
    ap.add_argument("--skip-existing", action="store_true")
    args = ap.parse_args()

    os.makedirs(OUT_DIR, exist_ok=True)
    for rho in args.rhos:
        masks, info = make_masks_for_rho(rho)
        conn = check_connectivity(*masks)
        assert all(v for k, v in conn.items() if isinstance(v, bool)), conn
        print("rho=%.3g  W1=%d/%d (%.1f%%)  W2=%d/%d (%.1f%%)  repair=%s  conn=%s"
              % (rho, info["W1"]["realised_edges"], N_W * N_IN, 100 * info["W1"]["density_realised"],
                 info["W2"]["realised_edges"], N_W * N_W, 100 * info["W2"]["density_realised"],
                 (info["W1"]["repair_added"], info["W2"]["repair_added"]),
                 {k: v for k, v in conn.items() if isinstance(v, bool)}), flush=True)
        for seed in args.seeds:
            tag = "%s_rho%g_seed%d" % (args.tag_prefix, rho, seed)
            path = os.path.join(OUT_DIR, "%s.json" % tag)
            if args.skip_existing and os.path.exists(path):
                print("skip existing %s" % path, flush=True)
                continue
            run_one(rho, seed, masks, epochs=args.epochs, e_lr=args.e_lr, tag=tag)


if __name__ == "__main__":
    main()
