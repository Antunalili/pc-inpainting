"""BP on the *exact* T9 masks -- the control that separates structure from backbone.

T9's numbers were non-monotonic in edge count:

    1,648 edges (B, fixed sparse)   0.8254
    4,748 edges (null, random)      0.9198
   13,216 edges (D, dense)          0.8565

Two readings survive that table:

  H_backbone  ePC itself (inference loop, 16 wide, MSE+sigmoid head) is the
              problem, so any structure study built on it is measuring noise.
  H_structure the *structure mechanism* (prune-and-sprout) is the problem, and
              the non-monotonicity is a property of ePC's learning rule.

bp_baseline.py already showed width 16 is not a wall under BP (0.954 with CE).
But that used no masks.  This script closes the loop: it trains BP on the
identical masks, so the only thing that changes is the learner.

Conditions mirror T9 exactly:
  B      the fixed 1,648-edge mask from S.make_mask()
  null   the same mask grown at random to A's median 4,748-edge budget
  dense  no mask at all (13,216 edges)

Budget also mirrors T9: 20 rounds x 2 epochs = 40 epochs, batch 64, Adam.
Loss/activation are given as a flag because the 0.954 vs 0.8565 gap may be the
MSE+sigmoid head rather than the learner; `--recipe t9` keeps it, `--recipe ce`
swaps only the head.

Usage:
  python bp_masked.py --seeds 0 1 2 --recipe t9
  python bp_masked.py --seeds 0 1 2 --recipe ce
"""
from __future__ import annotations

import argparse
import json
import os
import statistics as st
import sys
import time

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, TensorDataset

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

import sparse_grow as S  # noqa: E402
from null_budget import grow_mask_to, median_a_targets  # noqa: E402

DEVICE = S.DEVICE
BATCH = 64
EPOCHS = S.ROUNDS * S.EPOCHS_PER_ROUND      # 40, same as T9
OUT = os.path.join(HERE, "results_bp_masked")
RESULTS_SPARSE = os.path.join(HERE, "results_sparse")


class MaskedLinear(torch.nn.Linear):
    """MyLinear init (orthogonal, zero bias) with a frozen boolean mask."""

    def __init__(self, n_in: int, n_out: int, mask: torch.Tensor):
        super().__init__(n_in, n_out)
        self.register_buffer("mask", mask)

    def reset_parameters(self):
        gain = torch.nn.init.calculate_gain("relu")
        torch.nn.init.orthogonal_(self.weight, gain)
        if self.bias is not None:
            torch.nn.init.zeros_(self.bias)

    def forward(self, x):
        return F.linear(x, self.weight * self.mask, self.bias)


def build(masks, recipe: str) -> torch.nn.Sequential:
    """784 -> 16 -> 16 -> 16 -> 10, T9's shapes, with or without the masks."""
    from get_arch import MyLinear

    dims = [S.N_IN, S.N_W, S.N_W, S.N_W, S.N_OUT]
    layers: list[torch.nn.Module] = []
    for l in range(4):
        if masks is None:
            layer = MyLinear(dims[l], dims[l + 1])   # repo init, dense
        else:
            layer = MaskedLinear(dims[l], dims[l + 1],
                                 torch.as_tensor(masks[l], device=DEVICE))
        layers.append(layer)
        if l < 3:
            layers.append(torch.nn.GELU())
    if recipe == "t9":
        layers.append(torch.nn.Sigmoid())
    return torch.nn.Sequential(*layers)


def load_data() -> tuple[torch.Tensor, ...]:
    """Same tensors as T9, but with *integer* labels.

    S.load_data returns one-hot targets; accuracy() and F.cross_entropy both
    need index labels, and the one-hot conversion is done inside run().
    """
    d = torch.load(S.CACHE, map_location="cpu")
    return (d["train_x"].float().to(DEVICE), d["train_y"].to(DEVICE),
            d["test_x"].float().to(DEVICE), d["test_y"].to(DEVICE))


@torch.no_grad()
def accuracy(model, x, y, bs: int = 1024) -> float:
    model.eval()
    right = 0
    for i in range(0, len(x), bs):
        right += (model(x[i:i + bs]).argmax(1) == y[i:i + bs]).sum().item()
    return right / len(x)


def run(cond: str, seed: int, recipe: str, data) -> dict:
    tx, ty, sx, sy = data
    onehot = F.one_hot(ty, 10).float()

    if cond == "dense":
        masks = None
        edges = None
    else:
        base = S.make_mask()
        if cond == "B":
            masks = base
        else:  # null = random growth to A's median budget
            targets = median_a_targets(RESULTS_SPARSE)
            if targets is None:
                targets = [1568 + 3150, 32 + 40, 32 + 40, 16]
            masks = grow_mask_to(base, targets, seed=7000 + seed)
        edges = S.edge_budget(masks)

    torch.manual_seed(seed)
    model = build(masks, recipe).to(DEVICE)
    opt = torch.optim.Adam(model.parameters(), lr=1e-4)
    loader = DataLoader(TensorDataset(tx, onehot), batch_size=BATCH,
                        shuffle=True, drop_last=True,
                        generator=torch.Generator().manual_seed(seed))

    curve: list[dict] = []
    t0 = time.time()
    for ep in range(EPOCHS):
        model.train()
        total, steps = 0.0, 0
        for xb, yb in loader:
            out = model(xb)
            loss = (0.5 * F.mse_loss(out, yb) if recipe == "t9"
                    else F.cross_entropy(out, yb))
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            total += loss.item()
            steps += 1
        acc = accuracy(model, sx, sy)
        curve.append({"epoch": ep + 1, "acc": acc, "loss": total / steps})
        if (ep + 1) % 10 == 0:
            print("  %-5s %-3s s%d ep%02d acc=%.4f loss=%.4f"
                  % (cond, recipe, seed, ep + 1, acc, total / steps),
                  flush=True)

    rec = {"cond": cond, "recipe": recipe, "seed": seed, "edges": edges,
           "epochs": EPOCHS, "curve": curve,
           "final_acc": curve[-1]["acc"],
           "best_acc": max(c["acc"] for c in curve),
           "seconds": time.time() - t0}
    os.makedirs(OUT, exist_ok=True)
    p = os.path.join(OUT, "%s_%s_seed%d.json" % (cond, recipe, seed))
    with open(p, "w", encoding="utf-8") as fh:
        json.dump(rec, fh)
    print("  -> %s final=%.4f best=%.4f"
          % (p, rec["final_acc"], rec["best_acc"]), flush=True)
    return rec


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    ap.add_argument("--confs", nargs="+", default=["B", "null", "dense"])
    ap.add_argument("--recipe", choices=["t9", "ce"], default="t9")
    args = ap.parse_args()

    data = load_data()
    print("data %s / %s  device=%s  epochs=%d  recipe=%s"
          % (tuple(data[0].shape), tuple(data[2].shape), DEVICE,
             EPOCHS, args.recipe), flush=True)

    for seed in args.seeds:
        for cond in args.confs:
            print("\n=== %s %s seed %d ===" % (cond, args.recipe, seed),
                  flush=True)
            run(cond, seed, args.recipe, data)

    print("\n--- summary (%s) ---" % args.recipe)
    import glob
    for cond in args.confs:
        vals = []
        for p in sorted(glob.glob(os.path.join(
                OUT, "%s_%s_seed*.json" % (cond, args.recipe)))):
            with open(p, encoding="utf-8") as fh:
                vals.append(json.load(fh)["final_acc"])
        if vals:
            print("%-6s n=%d median=%.4f  %s"
                  % (cond, len(vals), st.median(vals),
                     " ".join("%.4f" % v for v in vals)))


if __name__ == "__main__":
    main()
