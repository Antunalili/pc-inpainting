"""Cycle-2 width matrix: random-feature line vs gradient-trained line.

Pre-registered design (fixed before running, do not edit after seeing results):

  operating point   s_{t+1} = 0.99 * tanh(k A s_t) + 0.10 xi,  k = 1.8
  gate              mean|A s| in [0.8, 1.5] and compression < 0.70
  state dims        D = 4  (two oscillators, th = 0.3 / 0.7)
                    D = 8  (four oscillators, th = 0.15 / 0.45 / 0.80 / 1.20)
  widths            K = 4, 8, 16, 32, 64
  seeds             0, 1, 2
  steps             12000, Adam 3e-3, batch 256
  split             BY TRAJECTORY: 12 train / 4 val / 4 test, 2000 steps each

  reference lines   linear AR(1)  closed form
                    oracle       0.99 * tanh(A s_t) C^T using the true state
                    random feat  tanh(x W + b), W frozen, ridge readout

  abort rules (any hit -> stop, report the anomaly, do not continue):
    A1  seed-to-seed sd of gradient test R^2 > 0.01
    A2  gradient test R^2 > oracle
    A3  linear control (identity activation) fails to reproduce AR(1) within 1e-3

Not in scope: observation-noise / memory group. Do not run it here.
"""

from __future__ import annotations

import json
import time

import numpy as np

from _probe_design2 import r2, train, grad_check

GAIN = 1.8
DECAY, Q, R_STD, S0_STD = 0.99, 0.10, 0.1, 0.5
N_TRAJ, T_LEN, BURN = 20, 2000, 200
WIDTHS = (4, 8, 16, 32, 64)
SEEDS = (0, 1, 2)
N_TRAJ_TRAIN, N_TRAJ_VAL = 12, 4

DIMS = {
    4: (0.3, 0.7),
    8: (0.15, 0.45, 0.80, 1.20),
}


def rot(th):
    c, s = np.cos(th), np.sin(th)
    return np.array([[c, -s], [s, c]])


def build_A(dim, gain=GAIN):
    ths = DIMS[dim]
    n = 2 * len(ths)
    A = np.zeros((n, n))
    for i, th in enumerate(ths):
        A[2 * i:2 * i + 2, 2 * i:2 * i + 2] = rot(th)
    return gain * A


def simulate(dim, seed=0):
    rng = np.random.default_rng(seed)
    A = build_A(dim)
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


def ridge(F, Y, lam=1e-6):
    mu, sd, ym = F.mean(0), F.std(0), Y.mean(0)
    keep = sd > 1e-3
    mu, sd = mu[keep], sd[keep]
    Fc = (F[:, keep] - mu) / sd
    G = Fc.T @ Fc
    G[np.diag_indices_from(G)] += lam * len(F)
    W = np.linalg.solve(G, Fc.T @ (Y - ym))
    return lambda Z: ((Z[:, keep] - mu) / sd) @ W + ym


def random_feature_line(K, xt, xn, xv, xvn, xe, xne, ym, n_restart=4):
    """W frozen random, only the linear readout fitted. Best restart on val."""
    best = (-9.0, None, None)
    for rs in range(n_restart):
        rng = np.random.default_rng(300 + rs)
        W = rng.normal(0.0, 1.0 / np.sqrt(20), (20, K))
        b = np.full(K, -0.5)
        H = lambda Z, W=W, b=b: np.tanh(Z @ W + b)
        g = ridge(H(xt), xn)
        v = r2(g(H(xv)), xvn, ym)
        if v > best[0]:
            best = (v, H, g)
    _, H, g = best
    return r2(g(H(xe)), xne, ym)


def run_dim(dim, log):
    A, C, trajs = simulate(dim)
    tr = trajs[:N_TRAJ_TRAIN]
    va = trajs[N_TRAJ_TRAIN:N_TRAJ_TRAIN + N_TRAJ_VAL]
    te = trajs[N_TRAJ_TRAIN + N_TRAJ_VAL:]

    xt, xn = pairs(tr)
    xv, xvn = pairs(va)
    xe, xne = pairs(te)
    ym = xn.mean(0)

    a_all = np.vstack([t['As'] for t in trajs])
    ma = float(np.abs(a_all).mean())
    comp = float(np.abs(np.tanh(a_all)).mean() / ma)
    gate_ok = (0.8 <= ma <= 1.5) and (comp < 0.70)
    log('D=%d  mean|A s| %.3f  compression %.3f  gate %s'
        % (dim, ma, comp, 'PASS' if gate_ok else 'FAIL'))
    if not gate_ok:
        raise SystemExit('gate failed for D=%d' % dim)

    B = np.linalg.solve(xt.T @ xt, xt.T @ xn)
    r2_lin = r2(xe @ B, xne, ym)

    s_te = np.vstack([t['s'][:-1] for t in te])
    r2_or = r2(DECAY * np.tanh((A @ s_te.T).T) @ C.T, xne, ym)

    log('  linear AR(1) %.6f   oracle %.6f   headroom %+.6f'
        % (r2_lin, r2_or, r2_or - r2_lin))

    # A3: the same training loop with identity activation must reproduce AR(1)
    t0 = time.perf_counter()
    _, p_lin, _ = train(16, xt, xn, xv, xvn, ym, act_fn=lambda z: z, seed=0)
    pred_lin = (xe @ p_lin[0].T + p_lin[2]) @ p_lin[1].T + p_lin[3] + ym
    r2_ctrl = r2(pred_lin, xne, ym)
    ctrl_gap = abs(r2_ctrl - r2_lin)
    log('  A3 linear control %.6f vs AR(1) %.6f  |gap| %.2e  %s'
        % (r2_ctrl, r2_lin, ctrl_gap, 'PASS' if ctrl_gap < 1e-3 else 'FAIL'))

    rows = []
    for K in WIDTHS:
        r2_rf = random_feature_line(K, xt, xn, xv, xvn, xe, xne, ym)

        runs = []
        for sd in SEEDS:
            val, p, step = train(K, xt, xn, xv, xvn, ym, seed=sd)
            pe = np.tanh(xe @ p[0].T + p[2]) @ p[1].T + p[3] + ym
            runs.append(dict(seed=sd, val=val, test=r2(pe, xne, ym), step=step))

        arr = np.array([r['test'] for r in runs])
        row = dict(K=K, random_feature=r2_rf, grad_runs=runs,
                   grad_mean=float(arr.mean()),
                   grad_sd=float(arr.std(ddof=1)) if len(arr) > 1 else 0.0,
                   grad_min=float(arr.min()), grad_max=float(arr.max()),
                   n_params=K * 20 + K + 20 * K + 20)
        rows.append(row)
        log('  K=%-3d | random-feature %.6f | grad %.6f (sd %.2e, range %.6f..%.6f)'
            % (K, r2_rf, row['grad_mean'], row['grad_sd'],
               row['grad_min'], row['grad_max']))

    return dict(dim=dim, mean_abs_As=ma, compression=comp,
                linear_ar1=r2_lin, oracle=r2_or,
                linear_control=dict(r2=r2_ctrl, gap=ctrl_gap,
                                    pass_=(ctrl_gap < 1e-3)),
                rows=rows, elapsed_s=time.perf_counter() - t0)


def main():
    lines = []

    def log(msg):
        print(msg, flush=True)
        lines.append(msg)

    t0 = time.perf_counter()
    log('=' * 78)
    log('gradient check (finite differences)')
    grad_check()

    out = dict(config=dict(gain=GAIN, decay=DECAY, q=Q, r_std=R_STD,
                           widths=list(WIDTHS), seeds=list(SEEDS),
                           n_traj=N_TRAJ, t_len=T_LEN),
               dims={})

    for dim in (4, 8):
        log('-' * 78)
        out['dims'][dim] = run_dim(dim, log)

    # --- abort checks -----------------------------------------------------
    anomalies = []
    for dim, res in out['dims'].items():
        if not res['linear_control']['pass_']:
            anomalies.append('A3: D=%d linear control gap %.2e'
                             % (dim, res['linear_control']['gap']))
        for row in res['rows']:
            if row['grad_sd'] > 0.01:
                anomalies.append('A1: D=%d K=%d seed sd %.4f'
                                 % (dim, row['K'], row['grad_sd']))
            if row['grad_mean'] > res['oracle']:
                anomalies.append('A2: D=%d K=%d grad %.6f > oracle %.6f'
                                 % (dim, row['K'], row['grad_mean'],
                                    res['oracle']))

    out['anomalies'] = anomalies
    out['clean'] = len(anomalies) == 0
    out['elapsed_s'] = time.perf_counter() - t0

    log('-' * 78)
    log('abort checks: ' + ('CLEAN' if not anomalies else 'ANOMALY'))
    for a in anomalies:
        log('  ' + a)
    log('total %.1fs' % out['elapsed_s'])

    with open('_matrix_width.json', 'w') as f:
        json.dump(out, f, indent=2)
    with open('_matrix_width.txt', 'w') as f:
        f.write('\n'.join(lines) + '\n')
    print('written _matrix_width.json')


if __name__ == '__main__':
    main()
