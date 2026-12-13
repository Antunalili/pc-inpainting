"""Can the ORIGINAL data rule (decay*tanh(A s)+noise, |A|=1) be pushed into the
nonlinear regime by raising the noise level only?

Also: how much does observation noise R_STD have to rise before x_t alone stops
being enough, i.e. before temporal memory (a recurrent net) can beat any
single-frame predictor?
"""

from __future__ import annotations

import numpy as np

SEED = 0
S0_STD = 0.5
N_TRAJ, T_LEN, BURN = 16, 1500, 200


def rot(th):
    c, s = np.cos(th), np.sin(th)
    return np.array([[c, -s], [s, c]])


def simulate(k, decay, q, r_std):
    rng = np.random.default_rng(SEED)
    A = k * np.block([[rot(0.3), np.zeros((2, 2))],
                      [np.zeros((2, 2)), rot(0.7)]])
    C = rng.normal(0.0, 1.0, size=(20, 4))
    out = []
    for _ in range(N_TRAJ):
        s = np.zeros((BURN + T_LEN + 1, 4))
        s[0] = rng.normal(0.0, S0_STD, 4)
        for t in range(1, BURN + T_LEN + 1):
            s[t] = decay * np.tanh(A @ s[t - 1]) + q * rng.normal(0.0, 1.0, 4)
        s = s[BURN:]
        x = s @ C.T + r_std * rng.normal(0.0, 1.0, (len(s), 20))
        out.append(dict(s=s, x=x, As=s @ A.T))
    return A, C, out


def r2(pred, tgt, mean):
    return 1.0 - float(((pred - tgt) ** 2).sum()) / float(((tgt - mean) ** 2).sum())


def run(k, decay, q, r_std):
    A, C, trajs = simulate(k, decay, q, r_std)
    tr, te = trajs[:11], trajs[13:]
    xt = np.vstack([t['x'][:-1] for t in tr])
    xn = np.vstack([t['x'][1:] for t in tr])
    xe = np.vstack([t['x'][:-1] for t in te])
    xne = np.vstack([t['x'][1:] for t in te])
    mean = xn.mean(0)

    a_all = np.vstack([t['As'] for t in trajs])
    ma = float(np.abs(a_all).mean())
    comp = float(np.abs(np.tanh(a_all)).mean() / ma)

    B = np.linalg.solve(xt.T @ xt, xt.T @ xn)
    r2_lin = r2(xe @ B, xne, mean)

    st = np.vstack([t['s'][:-1] for t in tr])
    Sig = st.T @ st / len(st)
    K = Sig @ C.T @ np.linalg.inv(C @ Sig @ C.T + r_std ** 2 * np.eye(20))
    pred_filt = decay * np.tanh((A @ K @ (xe - mean).T).T) @ C.T
    r2_filt = r2(pred_filt, xne, mean)

    # oracle with the TRUE state: E[x_{t+1}|s_t] = decay*tanh(A s_t) C^T
    s_te = np.vstack([t['s'][:-1] for t in te])
    pred_or = decay * np.tanh((A @ s_te.T).T) @ C.T
    r2_or = r2(pred_or, xne, mean)

    # state recovery from a single frame
    s_hat = (xe - mean) @ K.T
    r2_state = 1.0 - ((s_hat - s_te) ** 2).sum() / ((s_te - s_te.mean(0)) ** 2).sum()

    print('k=%.1f decay=%.2f q=%.2f R=%.2f | mean|As|=%.3f comp=%.3f '
          '| AR1 %.4f  filter %.4f  oracle %.4f  stateR2 %.3f'
          % (k, decay, q, r_std, ma, comp, r2_lin, r2_filt, r2_or, r2_state))


def main():
    print('--- original rule, |A|=1, raise noise only ---')
    for q in (0.20, 0.30, 0.40, 0.50, 0.60, 0.80):
        run(1.0, 0.99, q, 0.10)

    print('\n--- fixed good operating point, raise observation noise ---')
    for r in (0.10, 0.30, 0.50, 0.80):
        run(1.8, 0.99, 0.10, r)


if __name__ == '__main__':
    main()
