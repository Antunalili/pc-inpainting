"""P8 - Meta-PCN components (meta-PE loss + variance normalisation) on the
8-dim flow task.

Paper indexing:  z_1 = x (clamped), z_2 .. z_{L-1} free, z_L = y (clamped).
W_j maps z_j -> z_{j+1}; the output layer W_{L-1} is linear.

Group A : plain sPC, executed by p7.train_one unchanged, so the T5/T7 numbers
          and the C1-C3 controls are reproduced exactly.
Group B : Meta-PCN.
          (i)   one forward pass per weight update freezes c_2..c_L;
          (ii)  inference in delta space on
                    J = 1/2 sum_{l=2}^{L-1} || d_l - g_l(d_{l+1}) ||^2,
                d_l = z_l - c_l,   g_l(d) = W_l^T [ d * (1 - c_{l+1}^2) ],
                g_{L-1}(d) = W_{L-1}^T d     (linear output, no factor),
                d_{l+1} held constant inside J;
          (iii) meta-PE loss  L(theta) = 1/2 sum_{l=2}^{L-1} || d_l^(T) ||^2,
                differentiated with autograd through the whole episode;
          (iv)  after every update each weight except the linear output layer
                is rescaled, W_l <- W_l / ((sqrt(m) + sqrt(n)) * sigma_w).

Deviations from the paper:
  batch 32 instead of 1 / 128   our regression pairs are independent draws,
                                so batching is legal and matches T5/T7
  output layer linear           regression target, as specified
  activation tanh               (1-u^2) is exact and checkable
  init     T5/T7 stream         keeps A and B paired and makes C1-C3 exact
  eta applied to the unhalved energy in both groups (factor 2), so A and B
  settle with the same step at the same nominal eta.

Run:
  python pc_meta_pcn.py --stage bench
  python pc_meta_pcn.py --stage controls --out _p8_controls.json
  python pc_meta_pcn.py --stage 1 --out _p8_grid.json
  python pc_meta_pcn.py --stage 2 --out _p8_grid.json
"""

from __future__ import annotations

import json
import math
import os
import sys
import time

import numpy as np
import torch

import pc_deriv_freeze as p7
from pc_two_layer_T import (
    BATCH, N_TRAIN_TRAJ, generate, pairs, pooled_r2,
)

STEPS = p7.STEPS
LR = 3e-3
WD = 5e-4
EVAL_EVERY = 1000
GRAD_WINDOW = p7.GRAD_WINDOW
ETA_SCALE = p7.ETA_SCALE      # 2.0, same convention as group A
LOSS_OUT = False              # True: include l=L in L(theta) (diagnostic only)

DIMS = {
    'shallow16': [20, 16, 16, 20],
    'deep16': [20, 16, 16, 16, 16, 20],
    'shallow64': [20, 64, 64, 20],
    'deep64': [20, 64, 64, 64, 64, 20],
}

p7.DIMS.update(DIMS)          # let the reused trainer see the new widths

torch.set_num_threads(1)


def param_count(dims):
    return sum(dims[j + 1] * dims[j] + dims[j + 1]
               for j in range(len(dims) - 1))


# ------------------------------------------------------------------ data -- #
def load_data():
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
    return (dict(p0_1=p0_1, p0_2=p0_2, ar1=ar1, oracle=oracle),
            xt, xne, xe, xne_test, ym)


# ------------------------------------------------------------- group B ---- #
def init_B(dims, seed):
    rng = np.random.default_rng(seed)
    Ws_np, bs_np = [], []
    for j in range(len(dims) - 1):
        fan_in, fan_out = dims[j], dims[j + 1]
        Ws_np.append(rng.normal(0.0, 1.0 / np.sqrt(fan_in),
                                (fan_out, fan_in)))
        bs_np.append(np.zeros(fan_out))
    Ws = [torch.tensor(W, dtype=torch.float64, requires_grad=True)
          for W in Ws_np]
    bs = [torch.tensor(b, dtype=torch.float64, requires_grad=True)
          for b in bs_np]
    return rng, Ws, bs


def forward_B(Ws, bs, X):
    """u_2 .. u_L, output layer linear."""
    us = []
    z = X
    for j in range(len(Ws)):
        pre = z @ Ws[j].t() + bs[j]
        z = torch.tanh(pre) if j < len(Ws) - 1 else pre
        us.append(z)
    return us


def _g(Ws, c, d, k, nz):
    """W_{k+2}^T [ d_{k+1} * (1 - c_{k+3}^2) ]; linear for the last layer."""
    if k < nz - 1:
        return (d[k + 1] * (1.0 - c[k + 1] ** 2)) @ Ws[k + 1]
    return d[k + 1] @ Ws[k + 1]


def meta_settle(Ws, bs, X, Y, T, eta, need_dz=False):
    """Frozen-c delta-space inference.  Returns z, c, d, J, dz_last."""
    L = len(Ws) + 1
    nz = L - 2                        # free layers z_2 .. z_{L-1}
    c = forward_B(Ws, bs, X)          # c_2 .. c_L
    z = [c[k] for k in range(nz)]
    dL = Y - c[nz]
    step = eta * ETA_SCALE
    dz_last = None
    for t in range(T):
        d = [z[k] - c[k] for k in range(nz)] + [dL]
        grads = [d[k] - _g(Ws, c, d, k, nz) for k in range(nz)]
        if need_dz and t == T - 1:
            dz_last = [float(grads[k].detach().norm(dim=1).mean()
                             / (z[k].norm(dim=1).mean() + 1e-12))
                       for k in range(nz)]
        z = [z[k] - step * grads[k] for k in range(nz)]

    d = [z[k] - c[k] for k in range(nz)] + [dL]
    J = sum(float((((d[k] - _g(Ws, c, d, k, nz)) ** 2).sum()).detach())
            for k in range(nz))
    J = 0.5 * J / X.shape[0]
    return z, c, d, J, dz_last


def normalise(Ws):
    """Unit spectral norm for every weight except the linear output layer."""
    with torch.no_grad():
        for j in range(len(Ws) - 1):
            W = Ws[j]
            m, n = W.shape
            sig = W.std(unbiased=False)
            W.div_((math.sqrt(m) + math.sqrt(n)) * sig)


def eval_B(Ws, bs, xt, xn, xe, xne_test, ym, T, eta):
    L = len(Ws) + 1
    nz = L - 2
    with torch.no_grad():
        Xe = torch.tensor(xe, dtype=torch.float64)
        fwd_e = forward_B(Ws, bs, Xe)[-1].numpy()
        r2_fwd = float(pooled_r2(fwd_e + ym,
                                 xne_test, ym))
        Xtr = torch.tensor(xt, dtype=torch.float64)
        Ytr = torch.tensor(xn - ym, dtype=torch.float64)
        fwd_tr = forward_B(Ws, bs, Xtr)[-1]
        eL_fwd_rms = float(torch.sqrt(((Ytr - fwd_tr) ** 2).mean()))
        z, c, d, J, _ = meta_settle(Ws, bs, Xtr, Ytr, T, eta)
        en = np.array([0.5 * float((d[k] ** 2).sum())
                       for k in range(nz + 1)])
        sh = en / en.sum()
        eL_rms = float(torch.sqrt((d[-1] ** 2).mean()))
        wn = [float(torch.linalg.matrix_norm(W, 2)) for W in Ws]
    return dict(r2_forward=r2_fwd,
                e_shares=[float(v) for v in sh],
                eL_rms=eL_rms, eL_fwd_rms=eL_fwd_rms, J=J, wnorms=wn)


def train_B(depth, eta, T, seed, xt, xn, xe, xne_test, ym, log=print,
            steps=None, loss_out=None):
    global LOSS_OUT
    loss_out = LOSS_OUT if loss_out is None else loss_out
    steps = STEPS if steps is None else steps
    dims = DIMS[depth]
    L = len(dims)                 # z_1 .. z_L
    nz = L - 2
    rng, Ws, bs = init_B(dims, seed)
    opt = torch.optim.AdamW(Ws + bs, lr=LR, weight_decay=WD)

    Xall, Yall = xt, xn - ym
    n = len(Xall)
    dzs, trace = [], []

    t0 = time.perf_counter()
    for it in range(1, steps + 1):
        idx = rng.integers(0, n, BATCH)
        X = torch.tensor(Xall[idx], dtype=torch.float64)
        Y = torch.tensor(Yall[idx], dtype=torch.float64)

        in_win = GRAD_WINDOW[0] < it <= GRAD_WINDOW[1]
        z, c, d, J, dz_last = meta_settle(Ws, bs, X, Y, T, eta,
                                          need_dz=in_win)
        if in_win and dz_last is not None:
            dzs.append(dz_last)

        # meta-PE loss.  Spec: hidden layers only (l = 2..L-1).  The
        # diagnostic switch appends l = L, which is what makes the objective
        # depend on the target at all.
        dl = [z[k] - c[k] for k in range(nz)]
        if loss_out:
            dl = dl + [Y - c[nz]]
        loss = 0.5 * sum((t ** 2).sum() for t in dl) / X.shape[0]

        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        normalise(Ws)

        if it % EVAL_EVERY == 0:
            with torch.no_grad():
                pv = forward_B(Ws, bs,
                               torch.tensor(xe, dtype=torch.float64))[-1]
            trace.append(float(pooled_r2(pv.numpy() + ym, xne_test, ym)))
            print('       step %5d  fwd test R2 %.4f' % (it, trace[-1]),
                  flush=True)

    elapsed = time.perf_counter() - t0
    ev = eval_B(Ws, bs, xt, xn, xe, xne_test, ym, T, eta)
    dz = np.array(dzs).mean(0) if dzs else np.full(nz, np.nan)
    r2_min = float(np.min(trace)) if trace else float('nan')
    r2_final = float(trace[-1]) if trace else float('nan')
    ev.update(depth=depth, cond='B', eta=eta, T=T, seed=seed,
              dz_ratios=[float(x) for x in dz],
              r2_min=r2_min, r2_final=r2_final,
              crashed=bool(trace and np.min(trace) < 0.0), elapsed=elapsed)
    return ev


# ----------------------------------------------------------------- grid --- #
def run_cell(depth, cond, eta, T, seeds, data, log=print, steps=None):
    xt, xne, xe, xne_test, ym = data
    runs = []
    for sd in seeds:
        print('  %s %s eta=%.2f T=%-2d seed %d'
              % (depth, cond, eta, T, sd), flush=True)
        if cond == 'A':
            ev = p7.train_one(depth, 'A', eta, T, sd,
                              xt, xne, xe, xne_test, ym, log=log,
                              steps=steps)
        else:
            ev = train_B(depth, eta, T, sd, xt, xne, xe, xne_test, ym,
                         log=log, steps=steps)
        runs.append(ev)
        print('     R2 %.4f  e%% %s  wn %s  eL %.4f  min %.3f  %.1fs'
              % (ev['r2_forward'],
                 ' '.join('%.1f' % (100 * v) for v in ev['e_shares']),
                 ' '.join('%.2f' % v for v in ev['wnorms']),
                 ev['eL_rms'], ev['r2_min'], ev['elapsed']), flush=True)

        keys = ('r2_forward', 'eL_rms', 'eL_fwd_rms', 'r2_min', 'r2_final',
            'elapsed')
    med = {k: float(np.median([r[k] for r in runs])) for k in keys}
    med['e_shares'] = [float(np.median([r['e_shares'][l] for r in runs]))
                       for l in range(len(runs[0]['e_shares']))]
    med['wnorms'] = [float(np.median([r['wnorms'][l] for r in runs]))
                     for l in range(len(runs[0]['wnorms']))]
    med['dz_ratios'] = [float(np.median([r['dz_ratios'][l] for r in runs]))
                        for l in range(len(runs[0]['dz_ratios']))]
    if 'J' in runs[0]:
        med['J'] = float(np.median([r['J'] for r in runs]))
    med['n_crash'] = int(sum(r['crashed'] for r in runs))
    med['worst_trace'] = float(min(r['r2_min'] for r in runs))
    med['worst_final'] = float(min(r['r2_final'] for r in runs))
    return dict(runs=runs, median=med)


def main():
    global LOSS_OUT
    args = sys.argv[1:]

    def arg(name, default):
        return args[args.index(name) + 1] if name in args else default

    if '--loss-out' in args:
        LOSS_OUT = arg('--loss-out', '0') not in ('0', 'false', 'False')

    stage = arg('--stage', '1')
    out_path = arg('--out', '_p8_grid.json')
    seeds = tuple(int(x) for x in arg('--seeds', '0,1,2').split(','))
    T = int(arg('--T', '20'))
    steps_override = int(arg('--steps', '0')) or None

    adm, xt, xne, xe, xne_test, ym = load_data()
    print('P0 mean|As| %.6f  compress %.6f  AR1 %.6f  oracle %.6f'
          % (adm['p0_1'], adm['p0_2'], adm['ar1'], adm['oracle']),
          flush=True)
    print('params ' + '  '.join('%s %d' % (k, param_count(v))
                                for k, v in DIMS.items()), flush=True)

    if stage == 'shard':
        spec = arg('--cells', '')
        arm = 'fix' if LOSS_OUT else 'spec'
        cells = []
        for tok in [t for t in spec.split(',') if t]:
            d_, c_, e_ = tok.split(':')
            cells.append((d_, c_, float(e_)))
        out = dict(arm=arm, loss_out=bool(LOSS_OUT),
                   config=dict(steps=STEPS, lr=LR, wd=WD, batch=BATCH,
                               eta_scale=ETA_SCALE, T=T,
                               seeds=list(seeds)),
                   admission=adm, results={})
        for depth, cond, eta in cells:
            ev = run_cell(depth, cond, eta, T, seeds,
                          (xt, xne, xe, xne_test, ym),
                          steps=steps_override)
            out['results'].setdefault(depth, {}).setdefault(
                cond, {}).setdefault('%.2f' % eta, {})[str(T)] = ev
            with open(out_path, 'w') as f:
                json.dump(out, f, indent=1)
        print('written %s' % out_path, flush=True)
        return

    if stage == 'bench':
        for depth in ('shallow16', 'deep16', 'shallow64', 'deep64'):
            t0 = time.perf_counter()
            train_B(depth, 0.2, T, 0, xt, xne, xe, xne_test, ym,
                    log=lambda *a: None, steps=500)
            dt = time.perf_counter() - t0
            print('BENCH %s 500 steps %.1fs  -> 30000 ~%.0fs'
                  % (depth, dt, dt * 60), flush=True)
        return

    if stage == 'controls':
        cells = [('shallow16', 'A', 0.01), ('deep16', 'A', 0.01)]
    elif stage == '1':
        cells = [(d, c, e) for d in ('shallow16', 'deep16')
                 for c in ('A', 'B') for e in (0.01, 0.2)]
    elif stage == '2':
        cells = [(d, c, 0.2) for d in ('shallow64', 'deep64')
                 for c in ('A', 'B')]
    elif stage == 'grid':
        cells = [(d, c, e) for d in DIMS
                 for c in ('A', 'B') for e in (0.01, 0.2)]
    else:
        raise SystemExit('unknown stage %s' % stage)

    out = dict(config=dict(steps=STEPS, lr=LR, wd=WD, batch=BATCH,
                           dims={k: param_count(v) for k, v in DIMS.items()},
                           init='T5/T7 normal(0,1/sqrt(fan_in))',
                           eta_scale=ETA_SCALE, T=T, stage=stage,
                           seeds=list(seeds)),
               admission=adm, results={})
    if os.path.exists(out_path):
        with open(out_path) as f:
            prev = json.load(f)
        out['results'] = prev.get('results', {})
        out['config'] = prev.get('config', out['config'])

    for depth, cond, eta in cells:
        ev = run_cell(depth, cond, eta, T, seeds,
                      (xt, xne, xe, xne_test, ym))
        out['results'].setdefault(depth, {}).setdefault(cond, {}).setdefault(
            '%.2f' % eta, {})[str(T)] = ev
        with open(out_path, 'w') as f:
            json.dump(out, f, indent=1)
    print('written %s' % out_path, flush=True)


if __name__ == '__main__':
    main()
