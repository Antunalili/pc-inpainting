"""How does random-tanh capacity scale with width at k=1.8?

Closed-form ridge readout only (no gradient training), so this isolates the
architecture's capacity from any optimisation issue.
"""

from __future__ import annotations

import numpy as np

KH, DECAY, Q, R_STD, S0_STD = 1.8, 0.99, 0.10, 0.1, 0.5
SEED = 0
N_TRAJ, T_LEN, BURN = 24, 2000, 200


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
    return A, C, out


def pairs(trajs):
    return (np.vstack([t['x'][:-1] for t in trajs]),
            np.vstack([t['x'][1:] for t in trajs]))


def r2(pred, tgt, mean):
    return 1.0 - float(((pred - tgt) ** 2).sum()) / float(((tgt - mean) ** 2).sum())


def ridge(F, Y, lam):
    mu, sd, ym = F.mean(0), F.std(0), Y.mean(0)
    keep = sd > 1e-3                      # drop saturated / near-constant units
    mu, sd = mu[keep], sd[keep]
    Fc = (F[:, keep] - mu) / sd
    G = Fc.T @ Fc
    G[np.diag_indices_from(G)] += lam * len(F)
    W = np.linalg.solve(G, Fc.T @ (Y - ym))
    return lambda Z: ((Z[:, keep] - mu) / sd) @ W + ym


def main():
    A, C, trajs = simulate()
    tr, va, te = trajs[:14], trajs[14:19], trajs[19:]
    xt, xn = pairs(tr)
    xv, xvn = pairs(va)
    xe, xne = pairs(te)
    ym = xn.mean(0)

    B = np.linalg.solve(xt.T @ xt, xt.T @ xn)
    print('linear AR(1)             %.4f' % r2(xe @ B, xne, ym))
    print('width   val      test     params')
    for K in (8, 12, 16, 20, 24, 32, 48, 64):
        best = (-9, None, None)
        for s in range(6):
            rng = np.random.default_rng(200 + s)
            W = rng.normal(0.0, 1.0 / np.sqrt(20), size=(20, K))
            b = np.full(K, -0.5)
            H = lambda Z, W=W, b=b: np.tanh(Z @ W + b)
            for lam in (1e-6, 1e-5, 1e-4, 1e-3):
                g = ridge(H(xt), xn, lam)
                v = r2(g(H(xv)), xvn, ym)
                if v > best[0]:
                    best = (v, H, g)
        _, Hb, gb = best
        print('K=%-4d  %.4f   %.4f   %d'
              % (K, best[0], r2(gb(Hb(xe)), xne, ym),
                 K * 20 + K + 20 * K + 20))


if __name__ == '__main__':
    main()
