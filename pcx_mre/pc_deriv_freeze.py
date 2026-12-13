"""Freeze only the activation derivative: (1-u^2) from the forward pass.

Two conditions:

    A  baseline sPC : dE/dz_l = e_l - W_{l+1}^T [ e_{l+1} * (1 - u_{l+1}(t)^2) ]
    B  frozen deriv : dE/dz_l = e_l - W_{l+1}^T [ e_{l+1} * (1 - u_{l+1}(0)^2) ]

u(0) is the forward pass at the START of each settling episode (recomputed
every weight update, because W changes).  Predictions u and errors e still use
the current z.  The frozen factor is also used in the local weight gradient
for condition B; everything else is shared.

Data is imported from pc_two_layer_T.generate() unchanged (seed 0, 20 x 1000,
15 train / 5 test).  Architectures: shallow 20-16-16-20 (948 params),
deep 20-16-16-16-16-20 (1492).  Zero b.  Adam 3e-3 on locally computed weight
gradients, no autograd.

Init defaults to "old" = normal(0, 1/sqrt(fan_in)), the exact scheme used by
pc_two_layer_T.py / pc_alpha_sweep.py.  That is what makes seed 0 reproduce the
T1 baseline bit for bit, which the C1-C3 controls require.  "glorot" is kept
only as a diagnostic switch; using it silently shifts the whole RNG stream.

eta is the settling step on the UNHALVED energy, i.e. z <- z - eta * dE_unhalved/dz,
which equals z <- z - 2*eta * dE_half/dz.  eta = 0.01 therefore reproduces the
lr_h = 1e-2 used in T1/T4/T5.

Run:
  .\\.venv\\Scripts\\python.exe pc_deriv_freeze.py --conds A --etas 0.01 \
      --depths shallow --ts 5 --seeds 0 --out _p7_probe.json
"""

from __future__ import annotations

import json
import sys
import time

import numpy as np

from pc_two_layer_T import (  # data generation reused untouched
    BATCH, N_TRAIN_TRAJ, generate, pairs, pooled_r2,
)

STEPS = 30000
LR = 3e-3
ETA_SCALE = 2.0          # eta multiplies dE_unhalved/dz = 2*grad(half energy)
GRAD_WINDOW = (10000, 20000)
EVAL_EVERY = 1000

DIMS = {
    'shallow': [20, 16, 16, 20],
    'deep': [20, 16, 16, 16, 16, 20],
}

INIT = 'old'


def init_params(rng, dims):
    global INIT
    pars = []
    for i in range(len(dims) - 1):
        fan_in, fan_out = dims[i], dims[i + 1]
        if INIT == 'old':
            W = rng.normal(0.0, 1.0 / np.sqrt(fan_in),
                           (fan_out, fan_in))
        else:
            lim = np.sqrt(6.0 / (fan_in + fan_out))
            W = rng.uniform(-lim, lim, (fan_out, fan_in))
        pars.append([W, np.zeros(fan_out)])
    return pars


def forward(pars, X):
    """Forward activations u_1..u_L (u_L linear)."""
    L = len(pars)
    us = []
    z = X
    for l, (W, b) in enumerate(pars):
        pre = z @ W.T + b
        out = np.tanh(pre) if l < L - 1 else pre
        us.append(out)
        z = out
    return us


def settle(pars, X, Y, T, eta, cond, need_dz=False):
    """T settling steps on E = 1/2 sum ||e_l||^2.

    Y=None  -> internal energy only (no output term).
    Returns z (list, L-1 arrays), u, e, and last-step dz ratios if asked.
    """
    L = len(pars)
    us0 = forward(pars, X)
    z = [us0[l].copy() for l in range(L - 1)]
    step = eta * ETA_SCALE
    dz_last = None

    for t in range(T):
        u = [None] * L
        u[0] = np.tanh(X @ pars[0][0].T + pars[0][1])
        for l in range(1, L):
            pre = z[l - 1] @ pars[l][0].T + pars[l][1]
            u[l] = np.tanh(pre) if l < L - 1 else pre

        e = [z[l] - u[l] for l in range(L - 1)]
        if Y is not None:
            e.append(Y - u[L - 1])

        g = [e[l].copy() for l in range(L - 1)]
        if Y is not None:
            g[L - 2] = g[L - 2] - e[L - 1] @ pars[L - 1][0]
        for l in range(L - 3, -1, -1):
            fac = ((1.0 - u[l + 1] ** 2) if cond == 'A'
                   else (1.0 - us0[l + 1] ** 2))
            g[l] = g[l] - (e[l + 1] * fac) @ pars[l + 1][0]

        if need_dz and t == T - 1:
            dz_last = [float(np.linalg.norm(-step * g[l], axis=1).mean()
                             / (np.linalg.norm(z[l], axis=1).mean() + 1e-12))
                       for l in range(L - 1)]
        for l in range(L - 1):
            z[l] = z[l] - step * g[l]

    # recompute predictions from the FINAL z, exactly as the baseline does
    u = [None] * L
    u[0] = np.tanh(X @ pars[0][0].T + pars[0][1])
    for l in range(1, L):
        pre = z[l - 1] @ pars[l][0].T + pars[l][1]
        u[l] = np.tanh(pre) if l < L - 1 else pre
    e = [z[l] - u[l] for l in range(L - 1)]
    if Y is not None:
        e.append(Y - u[L - 1])
    return z, u, e, dz_last


def weight_grads(pars, z, u, e, X, cond, us0):
    """Local weight gradients of E = 1/2 sum ||e_l||^2 (mean over batch)."""
    L = len(pars)
    n = X.shape[0]
    gW = []
    gb = []
    zprev = [X] + z
    for l in range(L):
        fac = ((1.0 - u[l] ** 2) if cond == 'A'
               else (1.0 - us0[l] ** 2)) if l < L - 1 else None
        delta = e[l] if l == L - 1 else e[l] * fac
        gW.append(-(delta.T @ zprev[l]) / n)
        gb.append(-delta.mean(0))
    return gW, gb


def evaluate(pars, xt, xn, xe, xne_test, ym, T, eta, cond):
    L = len(pars)
    ue = forward(pars, xe)
    r2_fwd = pooled_r2(ue[L - 1] + ym, xne_test, ym)

    zs, us, es, _ = settle(pars, xe, None, T, eta, cond)
    # P7-4: how far settling moved the last free state away from the forward
    # init z^(0) = u(x).  (Comparing against the post-settling prediction
    # would just measure the residual, which decays to zero by construction.)
    gap = float(np.linalg.norm(zs[L - 2] - ue[L - 2])
                / (np.linalg.norm(ue[L - 2]) + 1e-12))

    zt, ut, et, _ = settle(pars, xt, xn - ym, T, eta, cond)
    en = np.array([0.5 * float((e ** 2).sum()) for e in et])
    sh = en / en.sum()
    eL_rms = float(np.sqrt((et[L - 1] ** 2).mean()))
    # P8-5 uses the pure forward residual so that A and B are measured on the
    # same footing (group B has no settled output: c_L is the prediction).
    uf = forward(pars, xt)[L - 1]
    eL_fwd_rms = float(np.sqrt(((xn - ym - uf) ** 2).mean()))
    return dict(r2_forward=r2_fwd, gap=gap,
                e_shares=[float(v) for v in sh],
                eL_rms=eL_rms, eL_fwd_rms=eL_fwd_rms)


def train_one(depth, cond, eta, T, seed, xt, xn, xe, xne_test, ym, log=print,
              steps=None):
    global STEPS
    n_steps = STEPS if steps is None else steps
    dims = DIMS[depth]
    L = len(dims) - 1
    rng = np.random.default_rng(seed)
    pars = init_params(rng, dims)
    m = [[np.zeros_like(W), np.zeros_like(b)] for W, b in pars]
    v = [[np.zeros_like(W), np.zeros_like(b)] for W, b in pars]
    b1m, b2m, eps = 0.9, 0.999, 1e-8
    n = len(xt)

    gnorms = []
    dzs = []
    trace = []

    t0 = time.perf_counter()
    for it in range(1, n_steps + 1):
        idx = rng.integers(0, n, BATCH)
        X, Y = xt[idx], xn[idx] - ym
        cond_eff = cond if L > 1 else cond

        us0 = forward(pars, X)
        in_win = GRAD_WINDOW[0] < it <= GRAD_WINDOW[1]
        z, u, e, dz_last = settle(pars, X, Y, T, eta, cond_eff,
                                  need_dz=in_win)
        gW, gb = weight_grads(pars, z, u, e, X, cond_eff, us0)

        if in_win:
            gnorms.append([float(np.linalg.norm(g)) for g in gW])
            dzs.append(dz_last)

        for l in range(L):
            for k, g in enumerate((gW[l], gb[l])):
                mm = m[l][k]
                vv = v[l][k]
                mm[:] = b1m * mm + (1 - b1m) * g
                vv[:] = b2m * vv + (1 - b2m) * g ** 2
                pars[l][k] = pars[l][k] - LR * (mm / (1 - b1m ** it)) / (
                    np.sqrt(vv / (1 - b2m ** it)) + eps)

        if it % EVAL_EVERY == 0:
            pv = forward(pars, xe)[L - 1]
            trace.append(float(pooled_r2(pv + ym, xne_test, ym)))
            print('       step %5d  fwd test R2 %.4f' % (it, trace[-1]),
                  flush=True)

    elapsed = time.perf_counter() - t0
    ev = evaluate(pars, xt, xn, xe, xne_test, ym, T, eta, cond)
    g = np.array(gnorms).mean(0) if gnorms else np.full(L, np.nan)
    dz = np.array(dzs).mean(0) if dzs else np.full(L - 1, np.nan)
    ev.update(depth=depth, cond=cond, eta=eta, T=T, seed=seed,
              gnorms=[float(x) for x in g],
              ratios=[float(g[i] / g[i + 1]) for i in range(L - 1)],
              dz_ratios=[float(x) for x in dz],
              wnorms=[float(np.linalg.norm(W, 2)) for W, _ in pars],
              r2_min=float(np.min(trace)), r2_final=float(trace[-1]),
              crashed=bool(np.min(trace) < 0.0), elapsed=elapsed)
    return ev


def main():
    global STEPS, INIT
    args = sys.argv[1:]

    def arg(name, default):
        return args[args.index(name) + 1] if name in args else default

    if '--steps' in args:
        STEPS = int(arg('--steps', STEPS))
    INIT = arg('--init', INIT)
    conds = tuple(arg('--conds', 'A,B').split(','))
    etas = tuple(float(x) for x in arg('--etas', '0.01,0.2').split(','))
    depths = tuple(arg('--depths', 'shallow,deep').split(','))
    ts = tuple(int(x) for x in arg('--ts', '5,20').split(','))
    seeds = tuple(int(x) for x in arg('--seeds', '0,1,2').split(','))
    out_path = arg('--out', '_p7_deriv_freeze.json')

    A, C, trajs = generate()
    tr, te = trajs[:N_TRAIN_TRAJ], trajs[N_TRAIN_TRAJ:]
    xt, xne = pairs(tr)
    xe, xne_test = pairs(te)
    ym = xne.mean(0)

    a_all = np.vstack([t['As'] for t in trajs])
    p0_1 = float(np.abs(a_all).mean())
    p0_2 = float(np.abs(np.tanh(a_all)).mean() / np.abs(a_all).mean())
    B = np.linalg.solve(xt.T @ xt, xt.T @ xne)
    ar1 = float(pooled_r2(xe @ B, xne_test, ym))
    s_te = np.vstack([t['s'][:-1] for t in te])
    oracle = float(pooled_r2(0.98 * np.tanh((A @ s_te.T).T) @ C.T,
                             xne_test, ym))
    print('P0 mean|As| %.6f  [0.8,1.5]  %s'
          % (p0_1, 'PASS' if 0.8 <= p0_1 <= 1.5 else 'FAIL'))
    print('P0 compress %.6f  <0.70      %s'
          % (p0_2, 'PASS' if p0_2 < 0.70 else 'FAIL'))
    print('P0 AR1 %.6f   P0 oracle %.6f' % (ar1, oracle), flush=True)
    if not (0.8 <= p0_1 <= 1.5 and p0_2 < 0.70):
        print('ADMISSION FAILED - stop.')
        return

    out = dict(config=dict(steps=STEPS, lr=LR, eta_scale=ETA_SCALE,
                           init=INIT,
                           batch=BATCH, dims=DIMS,
                           conds=list(conds), etas=list(etas),
                           depths=list(depths), ts=list(ts),
                           seeds=list(seeds),
                           grad_window=list(GRAD_WINDOW)),
               admission=dict(p0_1=p0_1, p0_2=p0_2, ar1=ar1, oracle=oracle),
               results={})

    keys = ('r2_forward', 'gap', 'eL_rms', 'r2_min', 'r2_final', 'elapsed')
    for depth in depths:
        for cond in conds:
            for eta in etas:
                for T in ts:
                    runs = []
                    for sd in seeds:
                        print('  %s %s eta=%.2f T=%-2d seed %d'
                              % (depth, cond, eta, T, sd), flush=True)
                        ev = train_one(depth, cond, eta, T, sd,
                                       xt, xne, xe, xne_test, ym)
                        runs.append(ev)
                        print('     R2 %.4f  ratio %s  gap %.4f  '
                              'eL %.4f  min %.3f  %.1fs'
                              % (ev['r2_forward'],
                                 ' '.join('%.3f' % r for r in ev['ratios']),
                                 ev['gap'], ev['eL_rms'], ev['r2_min'],
                                 ev['elapsed']), flush=True)
                    med = {}
                    for k in keys:
                        med[k] = float(np.median([r[k] for r in runs]))
                    med['e_shares'] = [float(np.median(
                        [r['e_shares'][l] for r in runs]))
                        for l in range(len(runs[0]['e_shares']))]
                    med['gnorms'] = [float(np.median(
                        [r['gnorms'][l] for r in runs]))
                        for l in range(len(runs[0]['gnorms']))]
                    med['ratios'] = [float(np.median(
                        [r['ratios'][l] for r in runs]))
                        for l in range(len(runs[0]['ratios']))]
                    med['dz_ratios'] = [float(np.median(
                        [r['dz_ratios'][l] for r in runs]))
                        for l in range(len(runs[0]['dz_ratios']))]
                    med['n_crash'] = int(sum(r['crashed'] for r in runs))
                    med['n_final_neg'] = int(sum(r['r2_final'] < 0
                                                 for r in runs))
                    med['worst_r2'] = float(min(r['r2_final'] for r in runs))
                    med['worst_trace'] = float(min(r['r2_min']
                                                   for r in runs))
                    out['results'].setdefault(depth, {}).setdefault(
                        cond, {}).setdefault(str(eta), {})[str(T)] = dict(
                            runs=runs, median=med)
                    with open(out_path, 'w') as f:
                        json.dump(out, f, indent=1)
    print('written %s' % out_path)


if __name__ == '__main__':
    main()
