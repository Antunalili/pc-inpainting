"""Feasibility of the dim-8 design with the hand-written-gradient net.

Closed-form capacity said random features at K=96 reach only 0.9437 while linear
AR(1) is 0.9515. Gradient training adapts the features, so it may do better.
This measures whether the design can actually beat the linear baseline, and by
how much, per width and per seed.
"""

from __future__ import annotations

import json

import numpy as np

from _probe_design2 import r2, train
from _probe_dim import pairs, simulate

K_GAIN = 1.8


def main():
    A, C, trajs = simulate(K_GAIN)
    tr, va, te = trajs[:12], trajs[12:16], trajs[16:]
    xt, xn = pairs(tr)
    xv, xvn = pairs(va)
    xe, xne = pairs(te)
    ym = xn.mean(0)

    B = np.linalg.solve(xt.T @ xt, xt.T @ xn)
    r2_lin = r2(xe @ B, xne, ym)
    s_te = np.vstack([t['s'][:-1] for t in te])
    pred_or = 0.99 * np.tanh((A @ s_te.T).T) @ C.T
    r2_or = r2(pred_or, xne, ym)

    out = dict(linear_ar1=r2_lin, oracle=r2_or, widths={})
    for K in (16, 32, 64):
        runs = []
        for sd in (0, 1, 2):
            val, p, step = train(K, xt, xn, xv, xvn, ym, seed=sd)
            pe = np.tanh(xe @ p[0].T + p[2]) @ p[1].T + p[3] + ym
            runs.append(dict(seed=sd, val=val, test=r2(pe, xne, ym), step=step))
        arr = np.array([r['test'] for r in runs])
        out['widths'][K] = dict(runs=runs, mean=float(arr.mean()),
                                sd=float(arr.std(ddof=1)))
    with open('_out_dim_grad.json', 'w') as f:
        json.dump(out, f, indent=2)
    print('written')


if __name__ == '__main__':
    main()
