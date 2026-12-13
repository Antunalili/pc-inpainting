"""How much nonlinear headroom does the ORIGINAL task actually have?

If the filter ceiling sits only ~0.002 above linear AR(1), then "beat AR(1)" is
not a measurable test and any reported win/loss is noise.
"""

from __future__ import annotations

import numpy as np

N_TRAJ, T_LEN, BURN = 40, 1500, 200
S0_STD, R_STD = 0.5, 0.1


def rot(th):
    c, s = np.cos(th), np.sin(th)
    return np.array([[c, -s], [s, c]])


def simulate(decay, q, k=1.0, seed=0):
    rng = np.random.default_rng(seed)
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
        x = s @ C.T + R_STD * rng.normal(0.0, 1.0, (len(s), 20))
        out.append(dict(s=s, x=x, As=s @ A.T))
    return A, C, out


def pairs(trajs):
    return (np.vstack([t['x'][:-1] for t in trajs]),
            np.vstack([t['x'][1:] for t in trajs]))


def r2(pred, tgt, mean):
    return 1.0 - float(((pred - tgt) ** 2).sum()) / float(((tgt - mean) ** 2).sum())


def run(tag, decay, q, k=1.0):
    A, C, trajs = simulate(decay, q, k)
    a = np.vstack([t['As'] for t in trajs])
    ma, comp = float(np.abs(a).mean()), float(np.abs(np.tanh(a)).mean()
                                             / np.abs(a).mean())
    tr, te = trajs[:24], trajs[32:]
    xt, xn = pairs(tr)
    xe, xne = pairs(te)
    ym = xn.mean(0)

    B = np.linalg.solve(xt.T @ xt, xt.T @ xn)
    r2_lin = r2(xe @ B, xne, ym)

    st = np.vstack([t['s'][:-1] for t in tr])
    Sig = st.T @ st / len(st)
    Kk = Sig @ C.T @ np.linalg.inv(C @ Sig @ C.T + R_STD ** 2 * np.eye(20))
    r2_filt = r2(decay * np.tanh((A @ Kk @ (xe - ym).T).T) @ C.T, xne, ym)

    s_te = np.vstack([t['s'][:-1] for t in te])
    r2_or = r2(decay * np.tanh((A @ s_te.T).T) @ C.T, xne, ym)

    rs = [r2(t['x'][:-1] @ B, t['x'][1:], ym) for t in te]
    print('%-28s mean|As| %.3f  comp %.3f | AR1 %.4f | filt %.4f (headroom %+.4f)'
          ' | oracle %.4f | per-traj AR1 sd %.5f'
          % (tag, ma, comp, r2_lin, r2_filt, r2_filt - r2_lin, r2_or,
             float(np.std(rs))))


def main():
    print('exact original config')
    run('decay=0.98 q=0.05', 0.98, 0.05)
    print('\nproposed operating points (single-frame input)')
    run('decay=1.50 q=0.10', 1.50, 0.10)
    run('gain k=1.8 q=0.10', 0.99, 0.10, k=1.8)


if __name__ == '__main__':
    main()
