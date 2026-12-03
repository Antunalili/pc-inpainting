"""Tune PC on NARROW bottlenecks (H2=4/8) until task-A accuracy catches BP.
H2=32 already converges with the pc_transfer3 defaults; narrow nets need a
smaller weight lr / more inference and more steps.

Writes incrementally to pc_tune_narrow.log so progress is pollable.
"""

import time
import statistics
import torch
import torch.nn.functional as F

from pc_transfer3 import PCNet, make_batch, eval_acc, BS, ALL, N_CLASSES_A

LOG = "pc_tune_narrow.log"


def log(msg):
    with open(LOG, "a", encoding="utf-8") as f:
        f.write(str(msg) + "\n")
        f.flush()


def train_pc_cfg(seed, h2, lr_w, inf_lr, T, clip, steps):
    net = PCNet(seed, h2)
    g = torch.Generator().manual_seed(seed + 1000)
    for _ in range(steps):
        x, pa, pc = make_batch(ALL, BS, g)
        y = F.one_hot(pa + pc, N_CLASSES_A).float()
        r1, r2, r3, (e1, e2, e3), (z1, z2) = net.infer(x, y, T=T, lr=inf_lr)
        d1 = e1 * net.relu_deriv(z1)
        d2 = e2 * net.relu_deriv(z2)
        u1 = (2 * (d1.T @ x) / x.size(0)).clamp(-clip, clip)
        u2 = (2 * (d2.T @ r1) / x.size(0)).clamp(-clip, clip)
        u3 = (2 * (e3.T @ r2) / x.size(0)).clamp(-clip, clip)
        net.W1 += lr_w * u1
        net.b1 += lr_w * 2 * d1.mean(0).clamp(-clip, clip)
        net.W2 += lr_w * u2
        net.b2 += lr_w * 2 * d2.mean(0).clamp(-clip, clip)
        net.W3 += lr_w * u3
        net.b3 += lr_w * 2 * e3.mean(0).clamp(-clip, clip)
    return net


def main():
    torch.set_num_threads(4)
    open(LOG, "w", encoding="utf-8").close()
    log(f"START {time.strftime('%H:%M:%S')}")
    seeds = [0, 1]
    grids = {
        4: [
            (0.005, 0.10, 24, 5.0, 6000),
            (0.003, 0.10, 32, 5.0, 8000),
            (0.003, 0.05, 48, 5.0, 10000),
            (0.002, 0.05, 64, 3.0, 12000),
        ],
        8: [
            (0.005, 0.10, 24, 5.0, 6000),
            (0.003, 0.10, 32, 5.0, 8000),
            (0.003, 0.05, 48, 5.0, 10000),
            (0.002, 0.05, 64, 3.0, 12000),
        ],
    }
    for h2, grid in grids.items():
        log("")
        log(f"===== H2={h2} =====")
        log(f"{'lr_w':>6} {'inf_lr':>6} {'T':>3} {'clip':>5} {'steps':>6} | "
            f"{'meanA':>6} {'minA':>6} {'maxA':>6}")
        best = None
        t0 = time.time()
        for lr_w, inf_lr, T, clip, steps in grid:
            accs = []
            for s in seeds:
                net = train_pc_cfg(s, h2, lr_w, inf_lr, T, clip, steps)
                accs.append(eval_acc(net.forward, s, lambda a, c: a + c))
            m = statistics.mean(accs)
            log(f"{lr_w:6.3f} {inf_lr:6.2f} {T:3d} {clip:5.1f} {steps:6d} | "
                f"{m:6.3f} {min(accs):6.3f} {max(accs):6.3f}  ({time.time()-t0:.0f}s)")
            if best is None or m > best[0]:
                best = (m, lr_w, inf_lr, T, clip, steps)
        log(f"BEST H2={h2}: meanA={best[0]:.3f} cfg "
            f"lr_w={best[1]} inf_lr={best[2]} T={best[3]} "
            f"clip={best[4]} steps={best[5]}")
    log("DONE")


if __name__ == "__main__":
    main()
