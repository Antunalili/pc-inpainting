"""Capacity probes at the chosen operating point (k=1.8).

Question: for a single tanh hidden layer h = tanh(x W + b) with a LINEAR readout,
how much of the headroom can be reached
  (a) with W fixed at random and only the readout fitted in closed form?
      -> capacity ceiling of the architecture WITHOUT gradient training
  (b) with quadratic features [x, x_i x_j] and a closed-form readout?
      -> is the nonlinearity generic-quadratic or specific to tanh structure?

If (a) already beats linear AR(1) clearly, then any failure of the hand-written
gradient net is an optimisation failure, not a capacity failure.
"""

from __future__ import annotations

import numpy as np

KH = 1.8
DECAY, Q = 0.99, 0.10
R_STD = 0.1
S0_STD = 0.5
SEED = 0

N_TRAJ, T_LEN, BURN = 24, 2000, 200


def rot(th):
    c, s = np.cos(th), np.sin(th)
    return np.array([[c, -s], [s, c]])


def simulate(n_traj=N_TRAJ, t_len=T_LEN, seed=SEED):
    rng = np.random.default_rng(seed)
    A = KH * np.block([[rot(0.3), np.zeros((2, 2))],
                       [np.zeros((2, 2)), rot(0.7)]])
    C = rng.normal(0.0, 1.0, size=(20, 4))
    out = []
    for _ in range(n_traj):
        s = np.zeros((BURN + t_len + 1, 4))
        s[0] = rng.normal(0.0, S0_STD, 4)
        for t in range(1, BURN + t_len + 1):
            s[t] = DECAY * np.tanh(A @ s[t - 1]) + Q * rng.normal(0.0, 1.0, 4)
        s = s[BURN:]
        x = s @ C.T + R_STD * rng.normal(0.0, 1.0, (len(s), 20))
        out.append(dict(s=s, x=x))
    return out


def pairs(trajs):
    xt = np.vstack([t['x'][:-1] for t in trajs])
    xn = np.vstack([t['x'][1:] for t in trajs])
    return xt, xn


def r2(pred, tgt, mean):
    return 1.0 - float(((pred - tgt) ** 2).sum()) / float(((tgt - mean) ** 2).sum())


def ridge(F, Y, lam):
    """Closed-form readout with intercept, one shared ridge strength."""
    mu = F.mean(0)
    Fc = F - mu
    G = Fc.T @ Fc
    G[np.diag_indices_from(G)] += lam * len(F)
    W = np.linalg.solve(G, Fc.T @ (Y - Y.mean(0)))
    return lambda Z: (Z - mu) @ W + Y.mean(0)


def main():
    trajs = simulate()
    tr, va, te = trajs[:14], trajs[14:19], trajs[19:]

    xt, xn = pairs(tr)
    xv, xvn = pairs(va)
    xe, xne = pairs(te)
    ymu = xn.mean(0)

    # reference: linear AR(1)
    B = np.linalg.solve(xt.T @ xt, xt.T @ xn)
    print('linear AR(1)                       %.4f' % r2(xe @ B, xne, ymu))

    # quadratic features
    iu = np.triu_indices(20)
    quad = lambda Z: np.hstack([Z, (Z[:, :, None] * Z[:, None, :])[:, iu[0], iu[1]]])
    f = ridge(quad(xt), xn, 1e-6)
    print('quadratic AR(1) (210 features)     %.4f' % r2(f(quad(xe)), xne, ymu))
    print('  n_params quadratic               %d' % (quad(xt).shape[1] * 20))

    # random tanh features, closed-form readout only
    for K in (32, 64, 128):
        best = (-9, None)
        for s in range(5):
            rng = np.random.default_rng(100 + s)
            W = rng.normal(0.0, 1.0 / np.sqrt(20), size=(20, K))
            b = np.full(K, -0.5)          # same meta-PE style offset as the net
            H = lambda Z: np.tanh(Z @ W + b)
            lam = 1e-6
            g = ridge(H(xt), xn, lam)
            v = r2(g(H(xv)), xvn, ymu)
            if v > best[0]:
                best = (v, s, g, r2(g(H(xe)), xne, ymu))
        print('random tanh K=%-4d  val %.4f  test %.4f  (n_params %d)'
              % (K, best[0], best[3], K * 20 + K + 20))

    # linear AR(1) per-trajectory spread for scale
    rs = [r2(t['x'][:-1] @ B, t['x'][1:], ymu) for t in te]
    print('\nper-trajectory linear R2: mean %.4f  sd %.4f'
          % (np.mean(rs), np.std(rs)))


if __name__ == '__main__':
    main()
