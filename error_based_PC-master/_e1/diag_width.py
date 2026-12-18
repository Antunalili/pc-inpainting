"""Is the hand-written training loop faithful, and what is the 16-wide ceiling?

Two questions, one run each:
  1. dense 784-128-128-128-10 through *our* loop -- should track the official
     25-epoch run (98.05%) if the loop is faithful.
  2. dense 784-16-16-16-10 for enough epochs to see its plateau.
"""
from __future__ import annotations

import sys

sys.path.insert(0, r"C:\Users\86134\Desktop\code\forget project\error_based_PC-master\_e1")

import numpy as np
import torch
from torch import nn

import sparse_grow as S
from get_arch import MyLinear


def arch_of(width: int):
    return [
        nn.Sequential(MyLinear(S.N_IN, width), nn.GELU()),
        nn.Sequential(MyLinear(width, width), nn.GELU()),
        nn.Sequential(MyLinear(width, width), nn.GELU()),
        nn.Sequential(MyLinear(width, S.N_OUT), nn.Sigmoid()),
    ]


def train_dense(width: int, epochs: int, seed: int = 0):
    torch.manual_seed(seed)
    np.random.seed(seed)
    torch.cuda.manual_seed_all(seed)

    data = S.load_data()
    train_x, train_y, test_x, test_y = data

    pc = S.PCE(arch_of(width), iters=S.ITERS, e_lr=S.E_LR, w_lr=S.W_LR)
    pc = pc.to(S.DEVICE)
    pc.batch_size = S.BATCH
    opt = pc.configure_optimizers()

    # full all-ones mask so the loop is identical to the sparse path
    masks = [np.ones((width, S.N_IN), bool),
             np.ones((width, width), bool),
             np.ones((width, width), bool),
             np.ones((S.N_OUT, width), bool)]
    sp = S.Sparse(pc, masks)
    sp.pc._opt = opt

    n_params = sum(p.numel() for p in pc.parameters())
    print("\n=== dense width %d (%d params) ===" % (width, n_params), flush=True)
    for r in range(epochs):
        sp.round = r
        e = S.train_epoch(pc, opt, sp, train_x, train_y, r, 1)
        a = S.accuracy(pc, test_x, test_y)
        print("  ep%02d acc=%.4f E=%.4f" % (r + 1, a, e), flush=True)
    return a


if __name__ == "__main__":
    which = sys.argv[1] if len(sys.argv) > 1 else "both"
    ep = int(sys.argv[2]) if len(sys.argv) > 2 else 8
    if which in ("128", "both"):
        train_dense(128, ep)
    if which in ("16", "both"):
        train_dense(16, ep)
