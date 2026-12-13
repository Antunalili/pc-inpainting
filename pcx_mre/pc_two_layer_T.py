"""Two-layer PC network, sweep the settling depth T.

Implements the spec literally:

    u1 = tanh(W1 x_t + b1)          prediction of h1
    u2 = tanh(W2 h1 + b2)           prediction of h2, from the SETTLED h1
    y  = V h2 + bv                  output from the SETTLED h2

    E  = ||h1 - u1||^2 + ||h2 - u2||^2 + ||x_{t+1} - y||^2

Settling: h1 = u1, h2 = f(W2 u1), then T steps of GD on E with lr_h = 1e-2.

Weight gradients are fully local, no autograd, and use (1 - u^2) at the
PREDICTION, not at the settled state:

    gW1 = -outer(e1 * (1 - u1^2), x_t)
    gb1 = -e1 * (1 - u1^2)
    gW2 = -outer(e2 * (1 - u2^2), h1)
    gb2 = -e2 * (1 - u2^2)
    gV  = -outer(e3, h2)
    gbv = -e3

with e1 = h1-u1, e2 = h2-u2, e3 = target-y.  These are the descent
directions of E (each is -1/2 dE/dtheta at fixed h), so Adam minimises E.

Run:  .\\.venv\\Scripts\\python.exe pcx_mre\\pc_two_layer_T.py
"""

from __future__ import annotations

import json
import sys
import time

import numpy as np

# ---------------------------------------------------------------- data -- #
THETAS = (0.3, 0.7, 1.1, 1.5)
GAIN = 1.8
DECAY = 0.98
Q_STD = 0.05
R_STD = 0.8
S0_STD = 0.5
N_TRAJ = 20
T_LEN = 1000
N_TRAIN_TRAJ = 15
SEED = 0
D_OUT = 20

# ----------------------------------------------------------- training -- #
K1, K2 = 16, 16
LR = 3e-3
STEPS = 15000
LR_H = 1e-2
TS = (0, 1, 2, 5, 20, 100, 400)
SEEDS = (0, 1, 2)
BATCH = 32


def rot(th):
    c, s = np.cos(th), np.sin(th)
    return np.array([[c, -s], [s, c]])


def build_A():
    n = 2 * len(THETAS)
    A = np.zeros((n, n))
    for i, th in enumerate(THETAS):
        A[2 * i:2 * i + 2, 2 * i:2 * i + 2] = rot(th)
    return GAIN * A


def generate(seed=SEED):
    rng = np.random.default_rng(seed)
    A = build_A()
    D = A.shape[0]
    C = rng.normal(0.0, 1.0, size=(D_OUT, D))
    trajs = []
    for _ in range(N_TRAJ):
        s = np.zeros((T_LEN + 1, D))
        s[0] = rng.normal(0.0, S0_STD, D)
        for t in range(1, T_LEN + 1):
            s[t] = DECAY * np.tanh(A @ s[t - 1]) + Q_STD * rng.normal(0.0, 1.0, D)
        x = s @ C.T + R_STD * rng.normal(0.0, 1.0, (T_LEN + 1, D_OUT))
        trajs.append(dict(s=s, x=x, As=s @ A.T))
    return A, C, trajs


def pooled_r2(pred, tgt, mean):
    ss_res = float(((pred - tgt) ** 2).sum())
    ss_tot = float(((tgt - mean) ** 2).sum())
    return 1.0 - ss_res / ss_tot


def pairs(trajs):
    xt = np.vstack([t['x'][:-1] for t in trajs])
    xn = np.vstack([t['x'][1:] for t in trajs])
    return xt, xn


# ------------------------------------------------------------ settling -- #
def settle_train(W1, b1, W2, b2, V, bv, X, target, T, lr_h=LR_H):
    """T steps of GD on the FULL energy.  target is already mean-centred."""
    u1 = np.tanh(X @ W1.T + b1)
    h1 = u1.copy()
    h2 = np.tanh(h1 @ W2.T + b2)

    for _ in range(T):
        u2 = np.tanh(h1 @ W2.T + b2)
        y = h2 @ V.T + bv
        e1 = h1 - u1
        e2 = h2 - u2
        e3 = target - y
        # dE/dh2 = 2 e2 - 2 V^T e3 ;  dE/dh1 = 2 e1 - 2 W2^T (e2 * (1-u2^2))
        dE_dh2 = 2.0 * e2 - 2.0 * (e3 @ V)
        dE_dh1 = 2.0 * e1 - 2.0 * ((e2 * (1.0 - u2 * u2)) @ W2)
        h1 = h1 - lr_h * dE_dh1
        h2 = h2 - lr_h * dE_dh2

    u2 = np.tanh(h1 @ W2.T + b2)
    y = h2 @ V.T + bv
    return h1, h2, u1, u2, y


def settle_internal(W1, b1, W2, b2, V, bv, X, T, lr_h=LR_H):
    """Test-time settling on the INTERNAL energy only (target unknown).

    Starting from h = u this is already a fixed point, so the result equals
    the forward pass for every T.  Kept explicit so P2-a2 is literally the
    quantity the spec asks for.
    """
    u1 = np.tanh(X @ W1.T + b1)
    h1 = u1.copy()
    h2 = np.tanh(h1 @ W2.T + b2)

    for _ in range(T):
        u2 = np.tanh(h1 @ W2.T + b2)
        e1 = h1 - u1
        e2 = h2 - u2
        dE_dh2 = 2.0 * e2
        dE_dh1 = 2.0 * e1 - 2.0 * ((e2 * (1.0 - u2 * u2)) @ W2)
        h1 = h1 - lr_h * dE_dh1
        h2 = h2 - lr_h * dE_dh2

    u2 = np.tanh(h1 @ W2.T + b2)
    y = h2 @ V.T + bv
    return h1, h2, u1, u2, y


def h2_forward(W1, b1, W2, b2, X):
    return np.tanh(np.tanh(X @ W1.T + b1) @ W2.T + b2)


def forward_only(W1, b1, W2, b2, V, bv, X):
    return h2_forward(W1, b1, W2, b2, X) @ V.T + bv


# ------------------------------------------------------------- trainer -- #
def init_params(rng):
    return [
        rng.normal(0.0, 1.0 / np.sqrt(D_OUT), (K1, D_OUT)),
        np.zeros(K1),
        rng.normal(0.0, 1.0 / np.sqrt(K1), (K2, K1)),
        np.zeros(K2),
        rng.normal(0.0, 1.0 / np.sqrt(K2), (D_OUT, K2)),
        np.zeros(D_OUT),
    ]


def train_one(T, seed, xt, xn, ym, log=None):
    rng = np.random.default_rng(seed)
    pars = init_params(rng)
    V_init = pars[4].copy()

    m = [np.zeros_like(p) for p in pars]
    v = [np.zeros_like(p) for p in pars]
    b1m, b2m, eps = 0.9, 0.999, 1e-8
    n = len(xt)

    t0 = time.perf_counter()
    for it in range(1, STEPS + 1):
        idx = rng.integers(0, n, BATCH)
        X, Y = xt[idx], xn[idx]
        W1, b1, W2, b2, V, bv = pars

        h1, h2, u1, u2, y = settle_train(W1, b1, W2, b2, V, bv,
                                         X, Y - ym, T)

        e1 = h1 - u1
        e2 = h2 - u2
        e3 = (Y - ym) - y

        gW1 = -((e1 * (1.0 - u1 * u1)).T @ X) / BATCH
        gb1 = -(e1 * (1.0 - u1 * u1)).mean(0)
        gW2 = -((e2 * (1.0 - u2 * u2)).T @ h1) / BATCH
        gb2 = -(e2 * (1.0 - u2 * u2)).mean(0)
        gV = -(e3.T @ h2) / BATCH
        gbv = -e3.mean(0)

        grads = [gW1, gb1, gW2, gb2, gV, gbv]
        for i in range(6):
            m[i] = b1m * m[i] + (1 - b1m) * grads[i]
            v[i] = b2m * v[i] + (1 - b2m) * grads[i] ** 2
            pars[i] = pars[i] - LR * (m[i] / (1 - b1m ** it)) / (
                np.sqrt(v[i] / (1 - b2m ** it)) + eps)

        if log is not None and it % 3000 == 0:
            pv = forward_only(*pars, xt[::7])
            log('      step %5d  train fwd R2 %.4f'
                % (it, pooled_r2(pv + ym, xn[::7], ym)))

    elapsed = time.perf_counter() - t0
    return pars, V_init, elapsed


def evaluate(pars, xt, xne, ym, T, xt_tr=None, xn_tr=None):
    W1, b1, W2, b2, V, bv = pars
    r2_fwd = pooled_r2(forward_only(*pars, xt) + ym, xne, ym)

    h1s, h2s, u1s, u2s, ys = settle_internal(W1, b1, W2, b2, V, bv, xt, T)
    r2_settled = pooled_r2(ys + ym, xne, ym)

    h2_f = h2_forward(W1, b1, W2, b2, xt)
    gap = float(np.linalg.norm(h2s - h2_f) / (np.linalg.norm(h2_f) + 1e-12))

    # training-side gap, measured on TRAIN data only: how far the settled
    # state the readout actually saw sits from the forward state.
    if xt_tr is None:
        xt_tr, xn_tr = xt, xne
    h1t, h2t, u1t, u2t, yt = settle_train(W1, b1, W2, b2, V, bv,
                                          xt_tr, xn_tr - ym, T)
    h2_ft = h2_forward(W1, b1, W2, b2, xt_tr)
    gap_tr = float(np.linalg.norm(h2t - h2_ft)
                   / (np.linalg.norm(h2_ft) + 1e-12))

    e3 = (yt + ym) - xn_tr
    e3_rms = float(np.sqrt((e3 ** 2).mean()))
    return dict(r2_forward=r2_fwd, r2_settled=r2_settled,
                gap_h2=gap, gap_h2_train=gap_tr, e3_rms=e3_rms)


def main():
    global STEPS, SEEDS, TS
    args = sys.argv[1:]
    if '--fast' in args:
        STEPS, SEEDS = 3000, (0,)
    if '--steps' in args:
        STEPS = int(args[args.index('--steps') + 1])
    if '--seeds' in args:
        SEEDS = tuple(int(s) for s in args[args.index('--seeds') + 1].split(','))
    if '--ts' in args:
        TS = tuple(int(t) for t in args[args.index('--ts') + 1].split(','))

    A, C, trajs = generate()
    tr = trajs[:N_TRAIN_TRAJ]
    te = trajs[N_TRAIN_TRAJ:]

    xt, xne = pairs(tr)
    xe, xne_test = pairs(te)
    ym = xne.mean(0)

    # ---------------------------------------------------- stage 0 gate -- #
    a_all = np.vstack([t['As'] for t in trajs])
    p0_1 = float(np.abs(a_all).mean())
    p0_2 = float(np.abs(np.tanh(a_all)).mean() / np.abs(a_all).mean())

    B = np.linalg.solve(xt.T @ xt, xt.T @ xne)
    p0_3 = pooled_r2(xe @ B, xne_test, ym)

    s_te = np.vstack([t['s'][:-1] for t in te])
    p0_4 = pooled_r2(DECAY * np.tanh((A @ s_te.T).T) @ C.T, xne_test, ym)
    p0_5 = p0_4 - p0_3

    print('P0-1 mean|A s|          %.6f   [0.8, 1.5]  %s'
          % (p0_1, 'PASS' if 0.8 <= p0_1 <= 1.5 else 'FAIL'))
    print('P0-2 compression        %.6f   < 0.70      %s'
          % (p0_2, 'PASS' if p0_2 < 0.70 else 'FAIL'))
    print('P0-3 linear AR(1) R2    %.6f' % p0_3)
    print('P0-4 oracle R2          %.6f' % p0_4)
    print('P0-5 headroom           %.6f   >= 0.05     %s'
          % (p0_5, 'PASS' if p0_5 >= 0.05 else 'FAIL'))

    gate = (0.8 <= p0_1 <= 1.5) and (p0_2 < 0.70) and (p0_5 >= 0.05)
    if not gate:
        print('\nSTAGE 0 FAILED - stopping, no training.')
        return

    # ------------------------------------------------- stage 1 refs ----- #
    print('\nP1-1 linear AR(1)       %.6f' % p0_3)
    print('P1-3 oracle             %.6f' % p0_4)

    rf_scores = []
    for rs in range(4):
        rng = np.random.default_rng(500 + rs)
        W1 = rng.normal(0.0, 1.0 / np.sqrt(D_OUT), (K1, D_OUT))
        W2 = rng.normal(0.0, 1.0 / np.sqrt(K1), (K2, K1))
        H_tr = h2_forward(W1, np.zeros(K1), W2, np.zeros(K2), xt)
        H_te = h2_forward(W1, np.zeros(K1), W2, np.zeros(K2), xe)
        mu, ym2 = H_tr.mean(0), xne.mean(0)
        Hc = H_tr - mu
        Wv = np.linalg.solve(Hc.T @ Hc + 1e-6 * np.eye(K2),
                             Hc.T @ (xne - ym2))
        pred = (H_te - mu) @ Wv + ym2
        rf_scores.append(pooled_r2(pred, xne_test, ym))
    print('P1-2 random features    %s  median %.6f'
          % (' '.join('%.5f' % s for s in rf_scores),
             float(np.median(rf_scores))))

    # ------------------------------------------------- stage 2 sweep ---- #
    print('\nstage 2: T sweep')
    results = {}
    baseline_time = None
    for T in TS:
        runs = []
        for sd in SEEDS:
            print('  T=%-4d seed %d' % (T, sd))
            pars, V_init, el = train_one(T, sd, xt, xne, ym)
            ev = evaluate(pars, xe, xne_test, ym, T, xt, xne)
            ev['V_drift'] = float(np.linalg.norm(pars[4] - V_init)
                                  / (np.linalg.norm(V_init) + 1e-12))
            ev['elapsed'] = el
            ev['seed'] = sd
            if baseline_time is None:
                baseline_time = el
            runs.append(ev)
            print('    fwd %.4f  settled %.4f  gap %.4f  e3rms %.4f  '
                  'Vdrift %.3f  %.1fs'
                  % (ev['r2_forward'], ev['r2_settled'], ev['gap_h2'],
                     ev['e3_rms'], ev['V_drift'], el))

        keys = ('r2_forward', 'r2_settled', 'gap_h2', 'gap_h2_train',
                'e3_rms', 'V_drift', 'elapsed')
        results[T] = dict(runs=runs,
                          median={k: float(np.median([r[k] for r in runs]))
                                  for k in keys})
        d = results[T]['median']
        print('    -> median fwd %.4f  settled %.4f  gap %.4f  Vdrift %.3f'
              % (d['r2_forward'], d['r2_settled'], d['gap_h2'], d['V_drift']))

        if T == 0:
            diff = abs(d['r2_forward'] - float(np.median(rf_scores)))
            print('    T=0 check |%.4f - %.4f| = %.4f  (need < 0.02)  %s'
                  % (d['r2_forward'], float(np.median(rf_scores)), diff,
                     'PASS' if diff < 0.02 else 'FAIL'))
            if diff >= 0.02:
                print('\nT=0 CHECK FAILED - stopping.')
                return

    # ------------------------------------------------- stage 3 table ---- #
    print('\n%-5s %8s %8s %8s %8s %8s %9s %9s'
          % ('T', 'P2-a1', 'P2-a2', 'P2-a3', 'a3train', 'P2-a4', 'P2-a5', 'P2-a7'))
    for T in TS:
        d = results[T]['median']
        print('%-5d %8.4f %8.4f %8.4f %8.4f %8.4f %9.2f %9.4f'
              % (T, d['r2_forward'], d['r2_settled'], d['gap_h2'],
                 d['gap_h2_train'], d['e3_rms'],
                 d['elapsed'] / baseline_time, d['V_drift']))

    out = dict(config=dict(gain=GAIN, decay=DECAY, q=Q_STD, r_std=R_STD,
                           n_traj=N_TRAJ, t_len=T_LEN, ts=list(TS),
                           steps=STEPS, lr=LR, lr_h=LR_H, seeds=list(SEEDS)),
               stage0=dict(p0_1=p0_1, p0_2=p0_2, p0_3=p0_3, p0_4=p0_4,
                           p0_5=p0_5),
               stage1=dict(ar1=p0_3, oracle=p0_4, random_features=rf_scores,
                           rf_median=float(np.median(rf_scores))),
               stage2={str(k): v for k, v in results.items()})
    with open('_pc_two_layer_T.json', 'w') as f:
        json.dump(out, f, indent=2)
    print('\nwritten _pc_two_layer_T.json')


if __name__ == '__main__':
    main()
