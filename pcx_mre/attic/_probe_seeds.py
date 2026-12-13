"""Seed variance only, results written to JSON so nothing is lost to console
truncation."""

from __future__ import annotations

import json

import numpy as np

from _probe_design2 import pairs, r2, simulate, train

KH = 1.8


def main():
    trajs = simulate()
    tr, va, te = trajs[:14], trajs[14:19], trajs[19:]
    xt, xn = pairs(tr)
    xv, xvn = pairs(va)
    xe, xne = pairs(te)
    ym = xn.mean(0)

    res = {}
    for K in (8, 16, 32, 48):
        tests = []
        for sd in (0, 1, 2):
            val, p, step = train(K, xt, xn, xv, xvn, ym, seed=sd)
            pe = np.tanh(xe @ p[0].T + p[2]) @ p[1].T + p[3] + ym
            tests.append(dict(seed=sd, val=val, test=r2(pe, xne, ym),
                              step=step))
        arr = np.array([t['test'] for t in tests])
        res[K] = dict(runs=tests, mean=float(arr.mean()),
                      sd=float(arr.std(ddof=1)))
    res['linear_ar1'] = None

    with open('_out_seeds.json', 'w') as f:
        json.dump(res, f, indent=2)
    print('written')


if __name__ == '__main__':
    main()
