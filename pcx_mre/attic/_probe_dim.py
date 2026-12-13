"""Does a higher-dimensional state make width a real variable?

State dim 8 (4 rotation blocks at different frequencies). Gain k is tuned so the
compression ratio sits near 0.6, i.e. the same nonlinearity strength as the
dim-4 task at k=1.8. Then closed-form capacity is measured vs hidden width.

If capacity keeps rising with width well past 16, the task is diagnostic for
width; if it saturates early, width is still not a useful variable.
"""

from __future__ import annotations

import numpy as np

THETAS = (0.15, 0.45, 0.80, 1.20)   # 4 oscillators, 8-dim state
R_STD, S0_STD = 0.1, 0.5
DECAY, Q = 0.99, 0.10
N_TRAJ, T_LEN, BURN = 20, 2000, 200
SEED = 0


def rot(th):
    c, s = np.cos(th), np.sin(th)
    return np.array([[c, -s], [s, c]])


def build_A(k):
    D = len(THETAS)
    A = np.zeros((2 * D, 2 * D))
    for i, th in enumerate(THETAS):
        A[2 * i:2 * i + 2, 2 * i:2 * i + 2] = rot(th)
    return k * A


def simulate(k, seed=SEED):
    rng = np.random.default_rng(seed)
    A = build_A(k)
    D = A.shape[0]
    C = rng.normal(0.0, 1.0, size=(20, D))
    out = []
    for _ in range(N_TRAJ):
        s = np.zeros((BURN + T_LEN + 1, D))
        s[0] = rng.normal(0.0, S0_STD, D)
        for t in range(1, BURN + T_LEN + 1):
            s[t] = DECAY * np.tanh(A @ s[t - 1]) + Q * rng.normal(0.0, 1.0, D)
        s = s[BURN:]
        x = s @ C.T + R_STD * rng.normal(0.0, 1.0, (len(s), 20))
        out.append(dict(s=s, x=x, As=s @ A.T))
    return A, C, out


def pairs(trajs):
    return (np.vstack([t['x'][:-1] for t in trajs]),
            np.vstack([t['x'][1:] for t in trajs]))


def r2(pred, tgt, mean):
    return 1.0 - float(((pred - tgt) ** 2).sum()) / float(((tgt - mean) ** 2).sum())


def ridge(F, Y, lam=1e-6):
    mu, sd, ym = F.mean(0), F.std(0), Y.mean(0)
    keep = sd > 1e-3
    mu, sd = mu[keep], sd[keep]
    Fc = (F[:, keep] - mu) / sd
    G = Fc.T @ Fc
    G[np.diag_indices_from(G)] += lam * len(F)
    W = np.linalg.solve(G, Fc.T @ (Y - ym))
    return lambda Z: ((Z[:, keep] - mu) / sd) @ W + ym


def main():
    for k in (1.6, 1.8, 2.0):
        A, C, trajs = simulate(k)
        a_all = np.vstack([t['As'] for t in trajs])
        ma = float(np.abs(a_all).mean())
        comp = float(np.abs(np.tanh(a_all)).mean() / ma)
        print('\nk=%.1f  mean|As|=%.3f  compression=%.3f' % (k, ma, comp))

        tr, va, te = trajs[:12], trajs[12:16], trajs[16:]
        xt, xn = pairs(tr)
        xv, xvn = pairs(va)
        xe, xne = pairs(te)
        ym = xn.mean(0)

        B = np.linalg.solve(xt.T @ xt, xt.T @ xn)
        r2_lin = r2(xe @ B, xne, ym)

        st = np.vstack([t['s'][:-1] for t in tr])
        Sig = st.T @ st / len(st)
        Kk = Sig @ C.T @ np.linalg.inv(C @ Sig @ C.T + R_STD ** 2 * np.eye(20))
        s_te = np.vstack([t['s'][:-1] for t in te])
        pred_or = DECAY * np.tanh((A @ s_te.T).T) @ C.T
        r2_or = r2(pred_or, xne, ym)

        print('  linear AR(1) %.4f   oracle %.4f   headroom %+.4f'
              % (r2_lin, r2_or, r2_or - r2_lin))

        line = []
        for K in (8, 16, 24, 32, 48, 64, 96):
            best = -9
            for sd in range(4):
                rng = np.random.default_rng(300 + sd)
                W = rng.normal(0.0, 1.0 / np.sqrt(20), (20, K))
                b = np.full(K, -0.5)
                H = lambda Z, W=W, b=b: np.tanh(Z @ W + b)
                g = ridge(H(xt), xn)
                v = r2(g(H(xv)), xvn, ym)
                if v > best:
                    best, gb, Hb = v, g, H
            line.append('K=%d:%.4f' % (K, r2(gb(Hb(xe)), xne, ym)))
        print('  closed-form capacity  ' + '  '.join(line))


if __name__ == '__main__':
    main()
