"""Cycle-3 step-3: is T9's failure structural, or is the substrate broken?

T9 left three numbers that do not line up:

    null model (random 4,748 edges, no surgery)  0.9198
    dense 16x3 (13,216 edges)                    0.8565
    sparse 12% (1,648 edges)                     0.8254

More edges did *worse*, and one dense seed sat at energy 0.1635 with accuracy
0.676.  Either the structure mechanism is useless, or the thing it sits on
(ePC at width 16) is itself unreliable.  This script separates the two by
training the *same architecture* with ordinary backprop.

Variants
--------
Each variant is a different answer to "why would BP fail?".

  match    GELU, sigmoid head, MSE, Adam 1e-4, batch 64, 20 ep.
           Byte-for-byte the T9 recipe; only ePC is replaced by BP.
           If this also lands ~0.86, the recipe/width is the problem, not ePC.

  ce_1e4   Same as match but CE loss and a linear head, lr still 1e-4.
           Isolates "MSE + sigmoid on one-hot" from everything else.

  ce_1e3   CE loss, lr 1e-3.  Ordinary BP.
           This is the number the task's decision rule is really about.

  tanh_1e3 The task brief asked for tanh.  T9 actually used GELU, so this
           variant exists only to answer the brief as literally written.

  w128     CE, lr 1e-3, width 128x3.  Capacity reference: proves the data
           pipeline and the 20-epoch budget can reach the high 90s at all.

Every variant trains on the exact tensors T9 trained on (cache_mnist.pt:
60,000 train / 10,000 test) and uses the same orthogonal init as the repo's
MyLinear, so initialisation is not a confound.

Usage:  python bp_baseline.py [--seeds 0 1 2] [--variants match ce_1e4 ...]
"""
from __future__ import annotations

import argparse
import json
import os
import statistics as st
import sys
import time

import torch
import torch.nn.functional as F
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(HERE)
sys.path.insert(0, REPO)
sys.path.insert(0, HERE)

from get_arch import MyLinear  # noqa: E402
import sparse_grow as sg  # noqa: E402

DEVICE = sg.DEVICE
BATCH = 64
EPOCHS = 20
CACHE = sg.CACHE
OUT = os.path.join(HERE, "results_bp")


VARIANTS = {
    # name        widths              act     loss  lr
    "match":     ([16, 16, 16],      "gelu", "mse", 1e-4),
    "tanh_match": ([16, 16, 16],     "tanh", "mse", 1e-4),
    "ce_1e4":    ([16, 16, 16],      "gelu", "ce",  1e-4),
    "ce_1e3":    ([16, 16, 16],      "gelu", "ce",  1e-3),
    "tanh_1e3":  ([16, 16, 16],      "tanh", "ce",  1e-3),
    "w128":      ([128, 128, 128],   "gelu", "ce",  1e-3),
}

ACT = {"gelu": nn.GELU, "tanh": nn.Tanh}


def build(hidden: list[int], act: str, loss: str) -> nn.Sequential:
    """784 -> hidden... -> 10.  MyLinear keeps the repo's init."""
    dims = [784, *hidden]
    layers: list[nn.Module] = []
    for a, b in zip(dims[:-1], dims[1:]):
        layers += [MyLinear(a, b), ACT[act]()]
    layers.append(MyLinear(dims[-1], 10))
    if loss == "mse":
        layers.append(nn.Sigmoid())          # exactly the ePC head
    return nn.Sequential(*layers)


def load_data() -> tuple[torch.Tensor, ...]:
    """The same tensors T9 trained on.  cache_mnist.pt holds flattened,
    [-1, 1] normalised images from the repo's EMNIST(split='mnist')."""
    d = torch.load(CACHE, map_location="cpu")
    return (d["train_x"].float().to(DEVICE), d["train_y"].to(DEVICE),
            d["test_x"].float().to(DEVICE), d["test_y"].to(DEVICE))


@torch.no_grad()
def accuracy(model: nn.Sequential, x: torch.Tensor, y: torch.Tensor,
             bs: int = 1024) -> float:
    model.eval()
    right = 0
    for i in range(0, len(x), bs):
        pred = model(x[i:i + bs]).argmax(1)
        right += (pred == y[i:i + bs]).sum().item()
    return right / len(x)


def run(name: str, seed: int, data) -> dict:
    hidden, act, loss, lr = VARIANTS[name]
    tx, ty, sx, sy = data
    onehot = F.one_hot(ty, 10).float()

    torch.manual_seed(seed)
    model = build(hidden, act, loss).to(DEVICE)
    opt = torch.optim.Adam(model.parameters(), lr=lr)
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
            # ePC minimises 0.5 * sum / batch == 0.5 * mean
            batch_loss = (0.5 * F.mse_loss(out, yb)
                          if loss == "mse" else F.cross_entropy(out, yb))
            opt.zero_grad(set_to_none=True)
            batch_loss.backward()
            opt.step()
            total += batch_loss.item()
            steps += 1
        acc = accuracy(model, sx, sy)
        curve.append({"epoch": ep + 1, "acc": acc, "loss": total / steps})
        print("  %-9s s%d ep%02d acc=%.4f loss=%.4f"
              % (name, seed, ep + 1, acc, total / steps), flush=True)

    rec = {"variant": name, "seed": seed, "hidden": hidden,
           "act": act, "loss": loss, "lr": lr, "epochs": EPOCHS,
           "curve": curve, "final_acc": curve[-1]["acc"],
           "params": sum(p.numel() for p in model.parameters()),
           "seconds": time.time() - t0}
    os.makedirs(OUT, exist_ok=True)
    p = os.path.join(OUT, "%s_seed%d.json" % (name, seed))
    with open(p, "w", encoding="utf-8") as fh:
        json.dump(rec, fh)
    print("  %-9s s%d final=%.4f  %ds  %s"
          % (name, seed, rec["final_acc"], rec["seconds"], p), flush=True)
    return rec


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    ap.add_argument("--variants", nargs="+", default=list(VARIANTS))
    args = ap.parse_args()

    data = load_data()
    print("data: train %s test %s  device=%s"
          % (tuple(data[0].shape), tuple(data[2].shape), DEVICE), flush=True)

    for name in args.variants:
        for seed in args.seeds:
            print("\n=== %s seed %d ===" % (name, seed), flush=True)
            run(name, seed, data)

    print("\n--- summary ---")
    import glob
    for name in args.variants:
        vals = []
        for p in sorted(glob.glob(os.path.join(OUT, "%s_seed*.json" % name))):
            with open(p, encoding="utf-8") as fh:
                vals.append(json.load(fh)["final_acc"])
        if vals:
            print("%-9s n=%d  median=%.4f  %s"
                  % (name, len(vals), st.median(vals),
                     " ".join("%.4f" % v for v in vals)))


if __name__ == "__main__":
    main()
