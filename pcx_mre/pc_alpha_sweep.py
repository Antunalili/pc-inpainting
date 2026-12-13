"""Init interpolation alpha x settling depth T.

Only the settling initial value changes:

    u1 = tanh(W1 x_t + b1),  u2 = tanh(W2 u1 + b2)     (pure forward)
    h1(0) = alpha * h1(t-1) + (1 - alpha) * u1
    h2(0) = alpha * h2(t-1) + (1 - alpha) * u2
    alpha is forced to 0 for the first pair of each trajectory.

h(t-1) is the T-step internal settling of x_{t-1}, the same definition as the
T4 script, so alpha=0 reproduces T4 "fwd" and alpha=1 reproduces T4 "prev"
bit for bit (same RNG stream, same data).

Everything else is inherited unchanged: data seed 0 generated once, 20-16-16-20,
948 params, Adam 3e-3, lr_h 1e-2, 30000 steps, batch 32, hand-written weight
gradients (no autograd).

Run:  .\\.venv\\Scripts\\python.exe pcx_mre\\pc_alpha_sweep.py
"""

from __future__ import annotations

import json
import sys
import time

import numpy as np

from pc_two_layer_T import (
    BATCH, D_OUT, K1, K2, LR, LR_H, N_TRAIN_TRAJ, generate, pairs, pooled_r2,
)
from pc_init_prev import (
    build_prev, forward_only, h2_forward, init_params, settle,
)

STEPS = 30000
ALPHAS = (0.0, 0.3, 0.5, 0.7, 1.0)
TS = (5, 10, 20)
SEEDS = (0, 1, 2)
GRAD_WINDOW = (10000, 20000)
EVAL_EVERY = 1000


def init_alpha(W1, b1, W2, b2, V, bv, X, PX, has_prev, T, alpha):
    """Interpolated settling init.  alpha=0 -> return None (pure forward)."""
    if alpha == 0.0:
        return None, None
    u1 = np.tanh(X @ W1.T + b1)
    u2 = np.tanh(u1 @ W2.T + b2)
    p1, p2, _, _, _ = settle(W1, b1, W2, b2, V, bv, PX, None, T, full=False)
    a = (alpha * has_prev.astype(np.float64))[:, None]
    return a * p1 + (1.0 - a) * u1, a * p2 + (1.0 - a) * u2


def train_one(alpha, T, seed, xt, xn, px, has_prev, xe, pxe, has_te,
              xne_test, ym):
    rng = np.random.default_rng(seed)
    pars = init_params(rng)
    V_init = pars[4].copy()

    m = [np.zeros_like(p) for p in pars]
    v = [np.zeros_like(p) for p in pars]
    b1m, b2m, eps = 0.9, 0.999, 1e-8
    n = len(xt)

    gnorms = []
    r2_trace = []

    t0 = time.perf_counter()
    for it in range(1, STEPS + 1):
        idx = rng.integers(0, n, BATCH)
        X, Y, PX, HP = xt[idx], xn[idx], px[idx], has_prev[idx]
        W1, b1, W2, b2, V, bv = pars

        h1_0, h2_0 = init_alpha(W1, b1, W2, b2, V, bv,
                                X, PX, HP, T, alpha)
        h1, h2, u1, u2, y = settle(W1, b1, W2, b2, V, bv, X, Y - ym, T,
                                   h1=h1_0, h2=h2_0, full=True)

        e1 = h1 - u1
        e2 = h2 - u2
        e3 = (Y - ym) - y

        gW1 = -((e1 * (1.0 - u1 * u1)).T @ X) / BATCH
        gb1 = -(e1 * (1.0 - u1 * u1)).mean(0)
        gW2 = -((e2 * (1.0 - u2 * u2)).T @ h1) / BATCH
        gb2 = -(e2 * (1.0 - u2 * u2)).mean(0)
        gV = -(e3.T @ h2) / BATCH
        gbv = -e3.mean(0)

        if GRAD_WINDOW[0] < it <= GRAD_WINDOW[1]:
            gnorms.append((float(np.linalg.norm(gW1)),
                           float(np.linalg.norm(gW2)),
                           float(np.linalg.norm(gV))))

        grads = [gW1, gb1, gW2, gb2, gV, gbv]
        for i in range(6):
            m[i] = b1m * m[i] + (1 - b1m) * grads[i]
            v[i] = b2m * v[i] + (1 - b2m) * grads[i] ** 2
            pars[i] = pars[i] - LR * (m[i] / (1 - b1m ** it)) / (
                np.sqrt(v[i] / (1 - b2m ** it)) + eps)

        if it % EVAL_EVERY == 0:
            pv = forward_only(*pars, xe)
            r2_trace.append(float(pooled_r2(pv + ym, xne_test, ym)))

    elapsed = time.perf_counter() - t0
    g = np.array(gnorms).mean(0) if gnorms else np.array([np.nan] * 3)
    trace = r2_trace if r2_trace else [np.nan]

    ev = evaluate(pars, xt, xn, px, has_prev, xe, pxe, has_te,
                  xne_test, ym, T, alpha)
    ev.update(gW1=g[0], gW2=g[1], gV=g[2],
              V_drift=float(np.linalg.norm(pars[4] - V_init)
                            / (np.linalg.norm(V_init) + 1e-12)),
              elapsed=elapsed, seed=seed, T=T, alpha=alpha,
              r2_min=float(np.min(trace)), r2_final=float(trace[-1]),
              crashed=bool(np.min(trace) < 0.0))
    return ev


def evaluate(pars, xt, xn, px, has_prev, xe, pxe, has_te, xne_test, ym,
             T, alpha):
    W1, b1, W2, b2, V, bv = pars

    r2_fwd = pooled_r2(forward_only(*pars, xe) + ym, xne_test, ym)

    t1, t2 = init_alpha(W1, b1, W2, b2, V, bv, xe, pxe, has_te, T, alpha)
    h1s, h2s, u1s, u2s, ys = settle(W1, b1, W2, b2, V, bv, xe, None, T,
                                    h1=t1, h2=t2, full=False)
    r2_settled = pooled_r2(ys + ym, xne_test, ym)
    h2_f = h2_forward(W1, b1, W2, b2, xe)
    gap = float(np.linalg.norm(h2s - h2_f) / (np.linalg.norm(h2_f) + 1e-12))

    i1, i2 = init_alpha(W1, b1, W2, b2, V, bv, xt, px, has_prev, T, alpha)
    h1t, h2t, u1t, u2t, yt = settle(W1, b1, W2, b2, V, bv, xt, xn - ym, T,
                                    h1=i1, h2=i2, full=True)
    e1 = h1t - u1t
    e2 = h2t - u2t
    e3 = (xn - ym) - yt

    en = np.array([0.5 * float((e1 ** 2).sum()),
                   0.5 * float((e2 ** 2).sum()),
                   0.5 * float((e3 ** 2).sum())])
    sh = en / en.sum()
    return dict(r2_forward=r2_fwd, r2_settled=r2_settled, gap_h2=gap,
                e1_share=float(sh[0]), e2_share=float(sh[1]),
                e3_share=float(sh[2]),
                e_out_rms=float(np.sqrt((e3 ** 2).mean())))


def main():
    global STEPS, SEEDS, TS, ALPHAS
    args = sys.argv[1:]
    log = lambda s='': print(s, flush=True)
    if '--steps' in args:
        STEPS = int(args[args.index('--steps') + 1])
    if '--seeds' in args:
        SEEDS = tuple(int(s) for s in args[args.index('--seeds') + 1].split(','))
    if '--ts' in args:
        TS = tuple(int(t) for t in args[args.index('--ts') + 1].split(','))
    if '--alphas' in args:
        ALPHAS = tuple(float(a) for a in
                       args[args.index('--alphas') + 1].split(','))
    out_path = args[args.index('--out') + 1] if '--out' in args else \
        '_pc_alpha_sweep.json'

    A, C, trajs = generate()
    tr, te = trajs[:N_TRAIN_TRAJ], trajs[N_TRAIN_TRAJ:]
    xt, xne = pairs(tr)
    xe, xne_test = pairs(te)
    ym = xne.mean(0)
    px, has_prev = build_prev(tr)
    pxe, has_te = build_prev(te)

    a_all = np.vstack([t['As'] for t in trajs])
    p0_1 = float(np.abs(a_all).mean())
    p0_2 = float(np.abs(np.tanh(a_all)).mean() / np.abs(a_all).mean())
    log('P0-1 mean|A s|      %.6f   [0.8, 1.5]  %s'
        % (p0_1, 'PASS' if 0.8 <= p0_1 <= 1.5 else 'FAIL'))
    log('P0-2 compression    %.6f   < 0.70      %s'
        % (p0_2, 'PASS' if p0_2 < 0.70 else 'FAIL'))
    if not (0.8 <= p0_1 <= 1.5 and p0_2 < 0.70):
        log('ADMISSION FAILED - stopping.')
        return

    B = np.linalg.solve(xt.T @ xt, xt.T @ xne)
    ar1 = pooled_r2(xe @ B, xne_test, ym)
    s_te = np.vstack([t['s'][:-1] for t in te])
    oracle = pooled_r2(0.98 * np.tanh((A @ s_te.T).T) @ C.T, xne_test, ym)
    log('AR(1) %.6f   oracle %.6f   params %d'
        % (ar1, oracle,
           sum(p.size for p in init_params(np.random.default_rng(0)))))

    out = dict(config=dict(dims=(D_OUT, K1, K2, D_OUT), steps=STEPS,
                           lr=LR, lr_h=LR_H, batch=BATCH,
                           alphas=list(ALPHAS), ts=list(TS),
                           seeds=list(SEEDS), grad_window=list(GRAD_WINDOW)),
               admission=dict(p0_1=p0_1, p0_2=p0_2, ar1=ar1, oracle=oracle),
               results={})
    keys = ('r2_forward', 'r2_settled', 'gap_h2', 'e1_share', 'e2_share',
            'e3_share', 'gW1', 'gW2', 'gV', 'e_out_rms', 'V_drift',
            'r2_min', 'r2_final', 'elapsed')

    for alpha in ALPHAS:
        out['results'][str(alpha)] = {}
        for T in TS:
            runs = []
            for sd in SEEDS:
                log('  a=%.1f T=%-3d seed %d' % (alpha, T, sd))
                ev = train_one(alpha, T, sd, xt, xne, px, has_prev,
                               xe, pxe, has_te, xne_test, ym)
                runs.append(ev)
                log('    R2 %8.4f  gW1/gW2 %7.4f  e1%% %7.4f  gap %6.3f  '
                    'eout %.4f  min %8.4f  %.1fs'
                    % (ev['r2_forward'], ev['gW1'] / ev['gW2'],
                       100 * ev['e1_share'], ev['gap_h2'],
                       ev['e_out_rms'], ev['r2_min'], ev['elapsed']))
            med = {k: float(np.median([r[k] for r in runs])) for k in keys}
            med['n_crash'] = int(sum(r['crashed'] for r in runs))
            med['worst_r2'] = float(np.min([r['r2_min'] for r in runs]))
            out['results'][str(alpha)][str(T)] = dict(runs=runs, median=med)
            d = med
            log('    -> R2 %.4f  gW1/gW2 %.4f  e1%% %.4f  gap %.4f  '
                'crash %d/3'
                % (d['r2_forward'], d['gW1'] / d['gW2'],
                   100 * d['e1_share'], d['gap_h2'], d['n_crash']))
            with open(out_path, 'w') as f:
                json.dump(out, f, indent=2)

    out['controls'] = dict(
        C1=out['results']['0.0']['5']['median']['r2_forward'],
        C2=out['results']['1.0']['5']['median']['r2_forward'])

    with open(out_path, 'w') as f:
        json.dump(out, f, indent=2)
    log('')
    log('written %s' % out_path)


if __name__ == '__main__':
    main()
