"""Debug why test R^2 explodes for some widths: inspect conditioning and the
magnitude of predictions on validation vs test."""

from __future__ import annotations

import numpy as np

KH, DECAY, Q, R_STD, S0_STD = 1.8, 0.99, 0.10, 0.1, 0.5
N_TRAJ, T_LEN, BURN = 24, 2000, 200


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


def main():
    trajs = simulate()
    tr, va, te = trajs[:14], trajs[14:19], trajs[19:]
    xt, xn = pairs(tr)
    xv, xvn = pairs(va)
    xe, xne = pairs(te)
    ym = xn.mean(0)

    for K in (16, 20):
        rng = np.random.default_rng(200)
        W = rng.normal(0.0, 1.0 / np.sqrt(20), size=(20, K))
        b = np.full(K, -0.5)
        H = lambda Z: np.tanh(Z @ W + b)

        F_tr, F_va, F_te = H(xt), H(xv), H(xe)
        mu, sd = F_tr.mean(0), F_tr.std(0)
        print('\nK=%d  sd(h) range [%.4f, %.4f]  frac<1e-3: %.2f'
              % (K, sd.min(), sd.max(), float((sd < 1e-3).mean())))
        print('  |h| mean train %.3f  val %.3f  test %.3f'
              % (np.abs(F_tr).mean(), np.abs(F_va).mean(), np.abs(F_te).mean()))

        keep = sd > 1e-3
        Fc = (F_tr[:, keep] - mu[keep]) / sd[keep]
        print('  n_features_kept %d  cond(Fc) %.3e'
              % (keep.sum(), np.linalg.cond(Fc)))

        for lam in (1e-6, 1e-5, 1e-4, 1e-3, 1e-2):
            G = Fc.T @ Fc
            G[np.diag_indices_from(G)] += lam * len(Fc)
            Wr = np.linalg.solve(G, Fc.T @ (xn - ym))
            f = lambda Z: ((Z[:, keep] - mu[keep]) / sd[keep]) @ Wr + ym
            pv, pe = f(F_va), f(F_te)
            print('    lam %.0e | val %.4f  test %.4f | max|pred_val| %.2f'
                  '  max|pred_test| %.2f'
                  % (lam, r2(pv, xvn, ym), r2(pe, xne, ym),
                     np.abs(pv).max(), np.abs(pe).max()))


if __name__ == '__main__':
    main()
