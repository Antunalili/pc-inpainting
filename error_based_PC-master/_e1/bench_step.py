"""Measure real step cost: how long does one ePC training step take,
and is the GPU actually being used?

Runs a handful of training batches at iters=1/8/32/64 on the deep MLP so we
can fit cost = a + b * iters and extrapolate a full run.
"""
import os
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(HERE)
sys.path.insert(0, REPO)

import torch

from get_arch import get_architecture
from pc_variants import get_pc_variant


def bench(deep: int, iters: int, n_batches: int, batch_size: int = 64):
    arch_ds = "EMNIST-deep" if deep else "EMNIST"
    torch.manual_seed(0)
    architecture = get_architecture(dataset=arch_ds, use_CELoss=False)
    PCE = get_pc_variant("EO", False)
    pc = PCE(architecture, iters=iters, e_lr=0.1, w_lr=1e-4).cuda()
    pc.batch_size = batch_size

    x = torch.randn(batch_size, 784, device="cuda")
    y = torch.nn.functional.one_hot(
        torch.randint(0, 10, (batch_size,), device="cuda"), 10
    ).float()

    # warmup (also triggers cuda init + kernel selection)
    for _ in range(2):
        pc.training_step({"img": x, "y": y}, 0)
    torch.cuda.synchronize()

    t0 = time.time()
    for _ in range(n_batches):
        loss = pc.training_step({"img": x, "y": y}, 0)
        loss.backward()
        for p in pc.layers.parameters():
            p.grad = None
    torch.cuda.synchronize()
    dt = time.time() - t0
    return dt / n_batches


def main():
    print("cuda:", torch.cuda.is_available(), torch.cuda.get_device_name(0))
    print("torch.set_float32_matmul_precision:",
          torch.get_float32_matmul_precision())
    print()
    print("%-6s %-7s %s" % ("deep", "iters", "sec/step"))
    rows = []
    for deep in (0, 1):
        for iters in (1, 8, 32, 64):
            t = bench(deep, iters, 5)
            rows.append((deep, iters, t))
            print("%-6d %-7d %.4f" % (deep, iters, t), flush=True)

    print()
    # linear fit per depth: t = a + b*iters
    import statistics
    for deep in (0, 1):
        pts = [(i, t) for d, i, t in rows if d == deep]
        n = len(pts)
        sx = sum(p[0] for p in pts)
        sy = sum(p[1] for p in pts)
        sxx = sum(p[0] ** 2 for p in pts)
        sxy = sum(p[0] * p[1] for p in pts)
        b = (n * sxy - sx * sy) / (n * sxx - sx * sx)
        a = (sy - b * sx) / n
        print("deep=%d  t(iters) = %.4f + %.6f*iters" % (deep, a, b))
        for iters in (64, 256):
            per_step = a + b * iters
            bs = 64
            steps_per_epoch = 54000 // bs
            print("   iters=%d -> %.4f s/step, %d steps/epoch (+10%% val) -> %.0f s/epoch"
                  % (iters, per_step, steps_per_epoch,
                     per_step * steps_per_epoch * 1.1))


if __name__ == "__main__":
    main()
