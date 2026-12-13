"""Feasibility probe for the proposed design: same hand-written-gradient
single-hidden-layer net, but at the operating point k=1.8 where tanh is
actually nonlinear.

Trains K=16 and K=48 on pooled trajectories and reports pooled test R^2 so we
can compare against the closed-form capacity curve:
    linear AR(1) 0.9421 | K=16 0.9434 | K=32 0.9589 | K=48 0.9686
"""

from __future__ import annotations

import time

import numpy as np

KH, DECAY, Q, R_STD, S0_STD = 1.8, 0.99, 0.10, 0.1, 0.5
N_TRAJ, T_LEN, BURN = 24, 2000, 200
LR = 3e-3
STEPS = 12000
SEED = 0


def rot(th):
    c, s = np.cos(th), np.sin(th)
    return np.array([[c, -s], [s, c]])


def simulate():
    rng = np.random.default_rng(SEED)
    A = KH * np.block([[rot(0.3), np.zeros((2, 2))],
                       [np.zeros((2, 2)), rot(0.7)]])
    C = rng.normal(0.0, 1.0, size=(20, 4))
    out = []
    for _ in range(N_TRAJ):
        s = np.zeros((BURN + T_LEN + 1, 4))
        s[0] = rng.normal(0.0, S0_STD, 4)
        for t in range(1, BURN + T_LEN + 1):
            s[t] = DECAY * np.tanh(A @ s[t - 1]) + Q * rng.normal(0.0, 1.0, 4)
        s = s[BURN:]
        x = s @ C.T + R_STD * rng.normal(0.0, 1.0, (len(s), 20))
        out.append(dict(s=s, x=x))
    return out


def pairs(trajs):
    return (np.vstack([t['x'][:-1] for t in trajs]),
            np.vstack([t['x'][1:] for t in trajs]))


def r2(pred, tgt, mean):
    return 1.0 - float(((pred - tgt) ** 2).sum()) / float(((tgt - mean) ** 2).sum())


def train(K, xt, xn, xv, xvn, xmu, steps=STEPS, lr=LR, seed=SEED, bs=256):
    rng = np.random.default_rng(seed)
    W = rng.normal(0.0, 1.0 / np.sqrt(20), (K, 20))
    V = rng.normal(0.0, 1.0 / np.sqrt(K), (20, K))
    bh = np.zeros(K)
    bv = np.zeros(20)
    pars = [W, V, bh, bv]
    m = [np.zeros_like(p) for p in pars]
    v = [np.zeros_like(p) for p in pars]
    b1, b2, eps = 0.9, 0.999, 1e-8
    n = len(xt)
    ym = xmu
    t0 = time.perf_counter()
    best = (-9, None, 0)
    for it in range(1, steps + 1):
        idx = rng.integers(0, n, bs)
        xb, yb = xt[idx], xn[idx]
        W, V, bh, bv = pars
        a = xb @ W.T + bh
        h = np.tanh(a)
        pred = h @ V.T + bv
        e = pred - (yb - ym)
        gV = (e.T @ h) / bs
        gbv = e.mean(0)
        da = (e @ V) * (1.0 - h * h)
        gW = (da.T @ xb) / bs
        gbh = da.mean(0)
        grads = [gW, gV, gbh, gbv]
        for i in range(4):
            m[i] = b1 * m[i] + (1 - b1) * grads[i]
            v[i] = b2 * v[i] + (1 - b2) * grads[i] ** 2
            mh = m[i] / (1 - b1 ** it)
            vh = v[i] / (1 - b2 ** it)
            pars[i] = pars[i] - lr * mh / (np.sqrt(vh) + eps)
        if it % 200 == 0 or it == steps:
            pv = np.tanh(xv @ pars[0].T + pars[2]) @ pars[1].T + pars[3]
            score = r2(pv + ym, xvn, ym)
            if score > best[0]:
                best = (score, [p.copy() for p in pars], it)
    Wb, Vb, bhb, bvb = best[1]
    return best[0], best[2], time.perf_counter() - t0, (Wb, Vb, bhb, bvb)


def main():
    trajs = simulate()
    tr, va, te = trajs[:14], trajs[14:19], trajs[19:]
    xt, xn = pairs(tr)
    xv, xvn = pairs(va)
    xe, xne = pairs(te)
    ym = xn.mean(0)

    B = np.linalg.solve(xt.T @ xt, xt.T @ xn)
    print('linear AR(1)  %.4f' % r2(xe @ B, xne, ym))

    for K in (16, 48):
        val, step, el, params = train(K, xt, xn, xv, xvn, ym)
        W, V, bh, bv = params
        pe = np.tanh(xe @ W.T + bh) @ V.T + bv + ym
        print('K=%-3d  val %.4f (step %d)  test %.4f  %.1fs'
              % (K, val, step, r2(pe, xne, ym), el))


if __name__ == '__main__':
    main()
