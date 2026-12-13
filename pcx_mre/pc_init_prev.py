"""Settling init: forward value vs previous-observation state.

The ONLY change against pc_two_layer_T.py is where the T settling steps start:

    init="fwd"  : h1 <- u1(x_t),  h2 <- tanh(W2 u1 + b2)      [baseline]
    init="prev" : h1 <- h1(t-1),  h2 <- h2(t-1)

"h(t-1)" is operationalised as the state obtained by settling x_{t-1} on the
INTERNAL energy for T steps starting from its forward value.  This keeps the
definition identical in training and in evaluation (no target is used to build
the initial state), and it makes T=0 under init="prev" the pure-memory control
the spec asks for: the readout then sees u(x_{t-1}), i.e. the previous
observation only.  Pairs with no t-1 (first pair of each trajectory) fall back
to the forward init, as specified.

Everything else is byte-for-byte the baseline: same data (generated once with
seed 0), same 20-16-16-20 net, 948 params, Adam 3e-3, lr_h 1e-2,
hand-written local weight gradients (no autograd), 30000 steps, batch 32.

Run:  .\\.venv\\Scripts\\python.exe pcx_mre\\pc_init_prev.py
"""

from __future__ import annotations

import json
import sys
import time

import numpy as np

from pc_two_layer_T import (
    BATCH, D_OUT, GAIN, K1, K2, LR, LR_H, N_TRAIN_TRAJ, Q_STD, R_STD, SEED,
    generate, pairs, pooled_r2,
)

# ---------------------------------------------------------------- config -- #
STEPS = 30000
TS = (0, 1, 2, 5)
SEEDS = (0, 1, 2)
MODES = ('fwd', 'prev')
GRAD_WINDOW = (10000, 20000)
EVAL_EVERY = 1000
DIMS = (K1, K2, D_OUT)


# ------------------------------------------------------------ settling -- #
def settle(W1, b1, W2, b2, V, bv, X, target, T, lr_h=LR_H,
           h1=None, h2=None, full=True):
    """T steps of GD on the energy.

    full=True  -> E = |h1-u1|^2 + |h2-u2|^2 + |target-y|^2
    full=False -> internal part only (target unused, may be None)
    h1/h2 given -> start there, else start at the forward value.
    """
    u1 = np.tanh(X @ W1.T + b1)
    if h1 is None:
        h1 = u1.copy()
        h2 = np.tanh(h1 @ W2.T + b2)
    else:
        h1 = np.array(h1, copy=True)
        h2 = np.array(h2, copy=True)

    for _ in range(T):
        u2 = np.tanh(h1 @ W2.T + b2)
        e1 = h1 - u1
        e2 = h2 - u2
        dE_dh2 = 2.0 * e2
        if full:
            y = h2 @ V.T + bv
            dE_dh2 = dE_dh2 - 2.0 * ((target - y) @ V)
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


def init_state(W1, b1, W2, b2, V, bv, X, PX, has_prev, T, mode):
    """Return (h1_0, h2_0) or (None, None) for the forward init."""
    if mode == 'fwd':
        return None, None
    # state at the previous instant: internal settling of x_{t-1}
    p1, p2, _, _, _ = settle(W1, b1, W2, b2, V, bv, PX, None, T, full=False)
    u1x = np.tanh(X @ W1.T + b1)
    h2x = np.tanh(u1x @ W2.T + b2)
    h1 = np.where(has_prev[:, None], p1, u1x)
    h2 = np.where(has_prev[:, None], p2, h2x)
    return h1, h2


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


def train_one(T, seed, mode, xt, xn, px, has_prev, xe, pxe, has_te,
              xne_test, ym):
    rng = np.random.default_rng(seed)
    pars = init_params(rng)
    V_init = pars[4].copy()

    m = [np.zeros_like(p) for p in pars]
    v = [np.zeros_like(p) for p in pars]
    b1m, b2m, eps = 0.9, 0.999, 1e-8
    n = len(xt)

    gnorms = []            # (gW1, gW2, gV) inside the mid-training window
    r2_trace = []

    t0 = time.perf_counter()
    for it in range(1, STEPS + 1):
        idx = rng.integers(0, n, BATCH)
        X, Y, PX, HP = xt[idx], xn[idx], px[idx], has_prev[idx]
        W1, b1, W2, b2, V, bv = pars

        h1_0, h2_0 = init_state(W1, b1, W2, b2, V, bv, X, PX, HP, T, mode)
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

    ev = evaluate(pars, xt, xn, px, has_prev, xe, pxe, has_te,
                  xne_test, ym, T, mode)
    trace = r2_trace if r2_trace else [ev['r2_forward']]
    ev.update(gW1=g[0], gW2=g[1], gV=g[2],
              V_drift=float(np.linalg.norm(pars[4] - V_init)
                            / (np.linalg.norm(V_init) + 1e-12)),
              elapsed=elapsed, seed=seed, T=T, init=mode,
              r2_min=float(np.min(trace)),
              r2_final=float(trace[-1]),
              crashed=bool(np.min(trace) < 0.0))
    return ev


def evaluate(pars, xt, xn, px, has_prev, xe, pxe, has_te, xne_test, ym,
             T, mode):
    W1, b1, W2, b2, V, bv = pars

    r2_fwd = pooled_r2(forward_only(*pars, xe) + ym, xne_test, ym)

    # test-side settling on the internal energy, started the same way as
    # training; "fwd" makes it an identity, "prev" does not.
    t1, t2 = init_state(W1, b1, W2, b2, V, bv, xe, pxe, has_te, T, mode)
    h1s, h2s, u1s, u2s, ys = settle(W1, b1, W2, b2, V, bv, xe, None, T,
                                    h1=t1, h2=t2, full=False)
    r2_settled = pooled_r2(ys + ym, xne_test, ym)
    h2_f = h2_forward(W1, b1, W2, b2, xe)
    gap = float(np.linalg.norm(h2s - h2_f) / (np.linalg.norm(h2_f) + 1e-12))

    # train-side: the same path training used, on the full training set
    i1, i2 = init_state(W1, b1, W2, b2, V, bv, xt, px, has_prev, T, mode)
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


# --------------------------------------------------------------- helpers -- #
def build_prev(trajs):
    """x_{t-1} aligned with the pair list, plus the has-previous mask."""
    out = []
    for t in trajs:
        x = t['x'][:-1]
        # prev[i] = x[i-1] for i >= 1; position 0 is a placeholder that the
        # mask switches back to the forward init.
        prev = np.vstack([x[0:1], x[:-1]])
        out.append(prev)
    px = np.vstack(out)
    n_per = px.shape[0] // len(trajs)
    has = np.zeros(n_per, dtype=bool)
    has[1:] = True
    return px, np.tile(has, len(trajs))


def main():
    global STEPS, SEEDS, TS
    args = sys.argv[1:]
    if '--fast' in args:
        STEPS, SEEDS = 2000, (0,)
    if '--steps' in args:
        STEPS = int(args[args.index('--steps') + 1])
    if '--seeds' in args:
        SEEDS = tuple(int(s) for s in args[args.index('--seeds') + 1].split(','))
    if '--ts' in args:
        TS = tuple(int(t) for t in args[args.index('--ts') + 1].split(','))
    if '--modes' in args:
        global MODES
        MODES = tuple(args[args.index('--modes') + 1].split(','))
    if '--out' in args:
        out_path = args[args.index('--out') + 1]
    else:
        out_path = '_pc_init_prev.json'

    A, C, trajs = generate()
    tr, te = trajs[:N_TRAIN_TRAJ], trajs[N_TRAIN_TRAJ:]
    xt, xne = pairs(tr)
    xe, xne_test = pairs(te)
    ym = xne.mean(0)

    px, has_prev = build_prev(tr)
    pxe, has_te = build_prev(te)

    # ------------------------------------------------------- admission -- #
    a_all = np.vstack([t['As'] for t in trajs])
    p0_1 = float(np.abs(a_all).mean())
    p0_2 = float(np.abs(np.tanh(a_all)).mean() / np.abs(a_all).mean())
    print('P0-1 mean|A s|      %.6f   [0.8, 1.5]  %s'
          % (p0_1, 'PASS' if 0.8 <= p0_1 <= 1.5 else 'FAIL'))
    print('P0-2 compression    %.6f   < 0.70      %s'
          % (p0_2, 'PASS' if p0_2 < 0.70 else 'FAIL'))
    if not (0.8 <= p0_1 <= 1.5 and p0_2 < 0.70):
        print('ADMISSION FAILED - stopping.')
        return

    B = np.linalg.solve(xt.T @ xt, xt.T @ xne)
    ar1 = pooled_r2(xe @ B, xne_test, ym)
    s_te = np.vstack([t['s'][:-1] for t in te])
    oracle = pooled_r2(0.98 * np.tanh((A @ s_te.T).T) @ C.T, xne_test, ym)
    print('AR(1) %.6f   oracle %.6f' % (ar1, oracle))
    print('params %d   steps %d   seeds %s   T %s   modes %s'
          % (sum(p.size for p in init_params(np.random.default_rng(0))),
             STEPS, SEEDS, TS, MODES))

    out = dict(config=dict(dims=(D_OUT, K1, K2, D_OUT), steps=STEPS,
                           lr=LR, lr_h=LR_H, batch=BATCH, ts=list(TS),
                           seeds=list(SEEDS), modes=list(MODES),
                           grad_window=list(GRAD_WINDOW)),
               admission=dict(p0_1=p0_1, p0_2=p0_2, ar1=ar1, oracle=oracle),
               results={})
    keys = ('r2_forward', 'r2_settled', 'gap_h2', 'e1_share', 'e2_share',
            'e3_share', 'gW1', 'gW2', 'gV', 'e_out_rms', 'V_drift',
            'r2_min', 'r2_final', 'elapsed')

    for mode in MODES:
        out['results'][mode] = {}
        for T in TS:
            runs = []
            for sd in SEEDS:
                print('  %-4s T=%-3d seed %d' % (mode, T, sd))
                ev = train_one(T, sd, mode, xt, xne, px, has_prev,
                               xe, pxe, has_te, xne_test, ym)
                runs.append(ev)
                print('    R2 %.4f  gap %.4f  e1/e2 %7.4f/%7.4f  '
                      'gW1 %.3e gW2 %.3e gV %.3e  eout %.4f  min %.4f  %.1fs'
                      % (ev['r2_forward'], ev['gap_h2'],
                         100 * ev['e1_share'], 100 * ev['e2_share'],
                         ev['gW1'], ev['gW2'], ev['gV'],
                         ev['e_out_rms'], ev['r2_min'], ev['elapsed']))
            med = {k: float(np.median([r[k] for r in runs])) for k in keys}
            med['n_crash'] = int(sum(r['crashed'] for r in runs))
            out['results'][mode][str(T)] = dict(runs=runs, median=med)

    def ratio(mode, T):
        cell = out['results'].get(mode, {}).get(str(T))
        if cell is None:
            return None
        d = cell['median']
        return float(d['gW1'] / d['gW2'])

    def share(mode, T):
        cell = out['results'].get(mode, {}).get(str(T))
        return None if cell is None else 100 * cell['median']['e1_share']

    out['summary'] = dict(
        R1=ratio('fwd', 1), R2=ratio('prev', 1),
        R3=ratio('fwd', 5), R4=ratio('prev', 5),
        E1=share('fwd', 5), E2=share('prev', 5))

    with open(out_path, 'w') as f:
        json.dump(out, f, indent=2)
    print('\nwritten %s' % out_path)


if __name__ == '__main__':
    main()
