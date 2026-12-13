"""Can decay ALONE (no gain on A) push the original rule into the nonlinear
region?  s_{t+1} = decay * tanh(A s_t) + q xi,  |A| = 1.

Also re-check the noisy-observation case with more trajectories, where a
single-frame predictor provably cannot reach the oracle.
"""

from __future__ import annotations

import numpy as np

R_STD, S0_STD = 0.1, 0.5
N_TRAJ, T_LEN, BURN = 40, 1500, 200


def rot(th):
    c, s = np.cos(th), np.sin(th)
    return np.array([[c, -s], [s, c]])


def simulate(decay, q, k=1.0, r_std=R_STD, seed=0, n_traj=N_TRAJ):
    rng = np.random.default_rng(seed)
    A = k * np.block([[rot(0.3), np.zeros((2, 2))],
                      [np.zeros((2, 2)), rot(0.7)]])
    C = rng.normal(0.0, 1.0, size=(20, 4))
    out = []
    for _ in range(n_traj):
        s = np.zeros((BURN + T_LEN + 1, 4))
        s[0] = rng.normal(0.0, S0_STD, 4)
        for t in range(1, BURN + T_LEN + 1):
            s[t] = decay * np.tanh(A @ s[t - 1]) + q * rng.normal(0.0, 1.0, 4)
        s = s[BURN:]
        x = s @ C.T + r_std * rng.normal(0.0, 1.0, (len(s), 20))
        out.append(dict(s=s, x=x, As=s @ A.T))
    return A, C, out


def pairs(trajs):
    return (np.vstack([t['x'][:-1] for t in trajs]),
            np.vstack([t['x'][1:] for t in trajs]))


def r2(pred, tgt, mean):
    return 1.0 - float(((pred - tgt) ** 2).sum()) / float(((tgt - mean) ** 2).sum())


def report(tag, decay, q, k=1.0, r_std=R_STD, n_traj=N_TRAJ):
    A, C, trajs = simulate(decay, q, k, r_std, n_traj=n_traj)
    a = np.vstack([t['As'] for t in trajs])
    ma = float(np.abs(a).mean())
    comp = float(np.abs(np.tanh(a)).mean() / ma)

    ntr = int(round(0.6 * n_traj))
    nva = int(round(0.2 * n_traj))
    tr, te = trajs[:ntr], trajs[ntr + nva:]
    xt, xn = pairs(tr)
    xe, xne = pairs(te)
    ym = xn.mean(0)

    B = np.linalg.solve(xt.T @ xt, xt.T @ xn)
    r2_lin = r2(xe @ B, xne, ym)

    st = np.vstack([t['s'][:-1] for t in tr])
    Sig = st.T @ st / len(st)
    Kk = Sig @ C.T @ np.linalg.inv(C @ Sig @ C.T + r_std ** 2 * np.eye(20))
    r2_filt = r2(decay * np.tanh((A @ Kk @ (xe - ym).T).T) @ C.T, xne, ym)

    s_te = np.vstack([t['s'][:-1] for t in te])
    r2_or = r2(decay * np.tanh((A @ s_te.T).T) @ C.T, xne, ym)

    s_hat = (xe - ym) @ Kk.T
    r2_state = 1.0 - ((s_hat - s_te) ** 2).sum() / ((s_te - s_te.mean(0)) ** 2).sum()

    gate = 'PASS' if (0.8 <= ma <= 1.5 and comp < 0.75) else 'fail'
    print('%-22s decay=%.1f q=%.2f k=%.1f R=%.2f | mean|As|=%.3f comp=%.3f | '
          'AR1 %.4f filt %.4f orac %.4f | memory_gap %+.4f stateR2 %.3f [%s]'
          % (tag, decay, q, k, r_std, ma, comp,
             r2_lin, r2_filt, r2_or, r2_or - r2_filt, r2_state, gate))


def main():
    print('--- PART A: original rule (|A|=1), decay only ---')
    for decay in (1.0, 1.2, 1.5, 1.8, 2.0, 2.5):
        for q in (0.1, 0.2):
            report('orig', decay, q)

    print('\n--- PART B: gain on A (what I proposed) ---')
    report('gain', 0.99, 0.10, k=1.8)

    print('\n--- PART C: noisy observations, 40 trajectories ---')
    for r in (0.10, 0.50, 0.80, 1.20):
        report('noisy', 0.99, 0.10, k=1.8, r_std=r)


if __name__ == '__main__':
    main()
