"""Design probe: pick the operating point and check the achievable headroom.

Answers three questions that decide whether an experiment is worth running:

  1. At which gain k (A = k * block_diag(R)) does the state actually span the
     curved part of tanh?  Reports mean|A s| and the compression ratio.
  2. How much R^2 is available above the best linear predictor?  Compares
       - linear AR(1) on x_t            (the reference to beat)
       - C d tanh(A K x_t)              (Bayes filter: best possible from x_t)
       - C d tanh(A s_t)                (oracle: best possible from the state)
  3. Is one 2000-step test tail enough to resolve that headroom?  Splits many
     independent trajectories and reports the spread of test R^2.

Multiple independent trajectories are used throughout, so the estimates are
not fooled by autocorrelation inside a single long series.
"""

from __future__ import annotations

import numpy as np

TH1, TH2 = 0.3, 0.7
R_STD = 0.1
S0_STD = 0.5
SEED = 0

N_TRAJ = 24
T_LEN = 2000            # per trajectory, after a 200-step burn-in
BURN = 200


def rot(th):
    c, s = np.cos(th), np.sin(th)
    return np.array([[c, -s], [s, c]])


def simulate(k, decay, q_std, n_traj=N_TRAJ, t_len=T_LEN, seed=SEED):
    """Independent trajectories; returns list of dicts with s, x, As."""
    rng = np.random.default_rng(seed)
    A = k * np.block([[rot(TH1), np.zeros((2, 2))],
                      [np.zeros((2, 2)), rot(TH2)]])
    C = rng.normal(0.0, 1.0, size=(20, 4))
    out = []
    for _ in range(n_traj):
        s = np.zeros((BURN + t_len + 1, 4))
        s[0] = rng.normal(0.0, S0_STD, 4)
        for t in range(1, BURN + t_len + 1):
            s[t] = decay * np.tanh(A @ s[t - 1]) + q_std * rng.normal(0.0, 1.0, 4)
        s = s[BURN:]
        x = s @ C.T
        x = x + R_STD * rng.normal(0.0, 1.0, x.shape)
        out.append(dict(s=s, x=x, As=s @ A.T))
    return A, C, out


def pooled_r2(pred, tgt, mean):
    ss_res = float(((pred - tgt) ** 2).sum())
    ss_tot = float(((tgt - mean) ** 2).sum())
    return 1.0 - ss_res / ss_tot


def split_traj(trajs, frac_train=0.6, frac_val=0.2):
    n = len(trajs)
    a = int(round(n * frac_train))
    b = a + int(round(n * frac_val))
    return trajs[:a], trajs[a:b], trajs[b:]


def pairs(trajs):
    """All (x_t, x_{t+1}) pairs from a list of trajectories."""
    xt = np.vstack([t['x'][:-1] for t in trajs])
    xn = np.vstack([t['x'][1:] for t in trajs])
    return xt, xn


def main():
    decay, q = 0.99, 0.10
    print('decay %.3f  noise %.2f  |  %d trajectories x %d steps'
          % (decay, q, N_TRAJ, T_LEN))

    for k in (1.0, 1.4, 1.8, 2.2):
        A, C, trajs = simulate(k, decay, q)
        tr, va, te = split_traj(trajs)
        xt, xn = pairs(tr)
        xve, xvne = pairs(va)
        xte, xne = pairs(te)
        mean = xt.mean(0)

        a_all = np.vstack([t['As'] for t in trajs])
        ma = float(np.abs(a_all).mean())
        comp = float(np.abs(np.tanh(a_all)).mean() / ma)

        # linear AR(1)
        B = np.linalg.solve(xt.T @ xt, xt.T @ xn)
        r2_lin = pooled_r2(xte @ B, xne, mean)

        # Bayes filter: E[s_t|x_t] = K x_t with the empirical stationary cov
        st = np.vstack([t['s'][:-1] for t in tr])
        xt_c = xt - mean
        Sig = st.T @ st / len(st)
        K = Sig @ C.T @ np.linalg.inv(C @ Sig @ C.T + R_STD ** 2 * np.eye(20))
        # recovery quality of the linear state estimate
        s_hat = (xte - mean) @ K.T
        s_te = np.vstack([t['s'][:-1] for t in te])
        r2_state = 1.0 - ((s_hat - s_te) ** 2).sum() / ((s_te - s_te.mean(0)) ** 2).sum()

        pred_filt = decay * np.tanh((A @ K @ (xte - mean).T).T) @ C.T
        r2_filt = pooled_r2(pred_filt, xne, mean)

        pred_or = decay * np.tanh((A @ np.vstack([t['s'][:-1] for t in te]).T).T) @ C.T
        r2_or = pooled_r2(pred_or, xne, mean)

        print('\nk=%.1f  mean|A s|=%.3f  compression=%.3f  state|s| std=%.3f'
              % (k, ma, comp, np.vstack([t['s'] for t in trajs]).std()))
        print('   linear AR(1)      %.4f' % r2_lin)
        print('   filter ceiling    %.4f   (headroom %+.4f)'
              % (r2_filt, r2_filt - r2_lin))
        print('   oracle with s     %.4f   (headroom %+.4f)'
              % (r2_or, r2_or - r2_lin))
        print('   state recovery R2 %.4f' % r2_state)

        # spread of test R^2 across independent test trajectories
        rs = []
        for t in te:
            x1, x2 = t['x'][:-1], t['x'][1:]
            rs.append(pooled_r2(x1 @ B, x2, mean))
        print('   per-trajectory linear R2: mean %.4f  sd %.4f  range %.4f'
              % (np.mean(rs), np.std(rs), np.ptp(rs)))


if __name__ == '__main__':
    main()
