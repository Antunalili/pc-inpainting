"""Two design prerequisites:

  1. Finite-difference gradient check of the hand-written backward pass
     (including the bias terms, which the original instruction never specified).
  2. Seed variance of the trained net at k=1.8 for several widths, so the
     design can state a minimum detectable effect instead of guessing.
"""

from __future__ import annotations

import numpy as np

KH, DECAY, Q, R_STD, S0_STD = 1.8, 0.99, 0.10, 0.1, 0.5
N_TRAJ, T_LEN, BURN = 24, 2000, 200
LR, STEPS, BS = 3e-3, 12000, 256


def rot(th):
    c, s = np.cos(th), np.sin(th)
    return np.array([[c, -s], [s, c]])


def simulate(seed=0):
    rng = np.random.default_rng(seed)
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


def loss_grad(pars, xb, yb, ym):
    W, V, bh, bv = pars
    a = xb @ W.T + bh
    h = np.tanh(a)
    pred = h @ V.T + bv
    e = pred - (yb - ym)
    loss = float((e ** 2).mean())
    gV = (e.T @ h) / len(xb)
    gbv = e.mean(0)
    da = (e @ V) * (1.0 - h * h)
    gW = (da.T @ xb) / len(xb)
    gbh = da.mean(0)
    return loss, [gW, gV, gbh, gbv]


def grad_check():
    rng = np.random.default_rng(7)
    K = 4
    pars = [rng.normal(0, 0.5, (K, 3)), rng.normal(0, 0.5, (2, K)),
            rng.normal(0, 0.1, K), rng.normal(0, 0.1, 2)]
    xb = rng.normal(0, 1, (5, 3))
    yb = rng.normal(0, 1, (5, 2))
    ym = np.zeros(2)
    loss, grads = loss_grad(pars, xb, yb, ym)
    print('gradient check (finite differences, rel error per tensor)')
    worst = 0.0
    for i, p in enumerate(pars):
        num = np.zeros_like(p)
        it = np.nditer(p, flags=['multi_index'])
        while not it.finished:
            idx = it.multi_index
            old = p[idx]
            p[idx] = old + 1e-6
            lp, _ = loss_grad(pars, xb, yb, ym)
            p[idx] = old - 1e-6
            lm, _ = loss_grad(pars, xb, yb, ym)
            p[idx] = old
            num[idx] = (lp - lm) / 2e-6
            it.iternext()
        denom = max(1e-9, np.abs(num).max())
        rel = float(np.abs(num - grads[i]).max() / denom)
        worst = max(worst, rel)
        print('  tensor %d  shape %-8s rel_err %.3e' % (i, str(p.shape), rel))
    print('  worst %.3e  -> %s' % (worst, 'PASS' if worst < 1e-5 else 'FAIL'))


def train(K, xt, xn, xv, xvn, ym, act_fn=None, seed=0, steps=STEPS, lr=LR):
    if act_fn is None:
        act_fn = np.tanh
    rng = np.random.default_rng(seed)
    pars = [rng.normal(0.0, 1.0 / np.sqrt(20), (K, 20)),
            rng.normal(0.0, 1.0 / np.sqrt(K), (20, K)),
            np.zeros(K), np.zeros(20)]
    m = [np.zeros_like(p) for p in pars]
    v = [np.zeros_like(p) for p in pars]
    b1, b2, eps = 0.9, 0.999, 1e-8
    n = len(xt)
    best = (-9, None, 0)
    for it in range(1, steps + 1):
        idx = rng.integers(0, n, BS)
        xb, yb = xt[idx], xn[idx]
        W, V, bh, bv = pars
        h = act_fn(xb @ W.T + bh)
        e = (h @ V.T + bv) - (yb - ym)
        grads = [(e.T @ h) / BS, e.mean(0)]
        da = (e @ V)
        if act_fn is np.tanh:
            da = da * (1.0 - h * h)
        grads = [(da.T @ xb) / BS, grads[0], da.mean(0), grads[1]]
        for i in range(4):
            m[i] = b1 * m[i] + (1 - b1) * grads[i]
            v[i] = b2 * v[i] + (1 - b2) * grads[i] ** 2
            pars[i] = pars[i] - lr * (m[i] / (1 - b1 ** it)) / (
                np.sqrt(v[i] / (1 - b2 ** it)) + eps)
        if it % 200 == 0 or it == steps:
            pv = act_fn(xv @ pars[0].T + pars[2]) @ pars[1].T + pars[3] + ym
            s = r2(pv, xvn, ym)
            if s > best[0]:
                best = (s, [p.copy() for p in pars], it)
    return best


def main():
    grad_check()

    trajs = simulate()
    tr, va, te = trajs[:14], trajs[14:19], trajs[19:]
    xt, xn = pairs(tr)
    xv, xvn = pairs(va)
    xe, xne = pairs(te)
    ym = xn.mean(0)

    B = np.linalg.solve(xt.T @ xt, xt.T @ xn)
    print('\nlinear AR(1)  %.4f' % r2(xe @ B, xne, ym))

    print('\ncontrol: identical net with a LINEAR activation (must match AR1)')
    val, p, _ = train(16, xt, xn, xv, xvn, ym, act_fn=lambda z: z, seed=0)
    pe = xe @ p[0].T + p[2]
    pe = pe @ p[1].T + p[3] + ym
    print('  linear-act net  val %.4f  test %.4f' % (val, r2(pe, xne, ym)))

    print('\ntanh net, 3 seeds per width')
    for K in (8, 16, 32, 48):
        vals, tests = [], []
        for sd in (0, 1, 2):
            val, p, step = train(K, xt, xn, xv, xvn, ym, seed=sd)
            pe = np.tanh(xe @ p[0].T + p[2]) @ p[1].T + p[3] + ym
            vals.append(val)
            tests.append(r2(pe, xne, ym))
        print('  K=%-3d  val %.4f +/- %.4f   test %.4f +/- %.4f  %s'
              % (K, np.mean(vals), np.std(vals), np.mean(tests),
                 np.std(tests), ' '.join('%.4f' % t for t in tests)))


if __name__ == '__main__':
    main()
