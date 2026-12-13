"""Reproduce the five-layer PC experiment (instruction 14, group A) with pcx.

The torch reference lives in ../pc5l (net5.py / run5.py): a 20-16-16-16-16-1
predictive-coding network trained for 8000 steps at lr 3e-3 with T=400
inference steps per batch, on the split from pc/step8_grow_ls.build_split(0).

To make the comparison a test of the *implementation* rather than of sampling
noise, this script seeds the pcx model with the exact same initial weights and
feeds it the exact same mini-batches as the torch run. Both are produced by the
torch generators in net5.Net5 / run5.train, reproduced here so that importing
pc5l does not truncate the unrelated reg_pc_sweep log.

Mapping of the two implementations:

    torch pc5l                       pcx
    -----------------------------    ----------------------------------------
    z[0] = x (clamped)               input activation, not a Vode
    z[l] = tanh(W z[l-1] + b)        Vode(act(Linear(...)))
    z[L] = y (clamped)               last Vode, h.frozen = True
    E = sum_l ||e_l||^2              sum_l 0.5 ||e_l||^2   (factor 2 -> Adam
                                                           is scale invariant)
    z -= 0.02 * dE/dz                optim_h = sgd(0.04): z -= 0.04 * dE_half/dz
                                                           = 0.04 * (e - ...)
    W += lr * Adam(-dE/dW / n)       optim_w = adam(lr): W -= lr * dE_half/dW

Group B of instruction 14 adds two things on top of group A: variance
normalisation of every weight matrix (--norm) and "meta-PE" inference on a
quadratic in the offsets from the frozen feedforward path (--meta).

Meta-PE is NOT a sum of per-node energies: r_l couples z_l, z_{l+1} and the
frozen path c.  pcx's per-Vode `energy_fn` contract cannot express that, but
`EnergyModule.energy()` is only a convenience: an inference step can use any
objective as long as it is a function of the module's parameters.  This script
therefore defines `meta_energy`, a vmapped objective that recomputes the frozen
path from x and the weights and returns 0.5 * sum_l ||r_l||^2, and settles on
it with the same SGD.  The weight update stays the plain PC energy rule, as in
pc5l.

`_probe_meta.py` verifies that one meta-PE settle step matches
`pc5l.net5.infer(meta=True)` to machine precision (delta ratio 1.0000, cosine
+1.000000 on the only layer with a non-zero update).

Run from the repository root:

    .\\.venv\\Scripts\\python.exe pcx_mre\\repro_five_layer.py --steps 8000

Results go to pcx_mre/results/five_layer_<tag>.{json,log,csv}.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import os
import platform
import time
from importlib.metadata import version
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
import optax
import torch

import pcx as px
import pcx.functional as pxf
import pcx.nn as pxnn
import pcx.predictive_coding as pxc
import pcx.utils as pxu

SIGMA = 0.2
Z_DIM = 10
X_DIM = 2 * Z_DIM
N_TRAIN, N_VAL, N_TEST = 16_000, 4_000, 5_000
DIMS = (20, 16, 16, 16, 16, 1)
ILR = 0.02          # torch inference rate; the settle step is 2 * ILR
BS = 128
N_PARAMS = 1104 + 65

HERE = Path(__file__).resolve().parent
OUT = HERE / 'results'


def rss_mb() -> float:
    """Resident set size in MiB.

    The group-A run grew from ~1 GiB to ~8.9 GiB and slowed from 128 to
    ~1000 ms/step, so the memory trace matters as much as the R^2 trace.
    Uses the platform APIs directly so the reproduction stays dependency-free.
    """
    if os.name == 'nt':
        import ctypes
        from ctypes import wintypes

        class PROCESS_MEMORY_COUNTERS(ctypes.Structure):
            _fields_ = [
                ('cb', wintypes.DWORD),
                ('PageFaultCount', wintypes.DWORD),
                ('PeakWorkingSetSize', ctypes.c_size_t),
                ('WorkingSetSize', ctypes.c_size_t),
                ('QuotaPeakPagedPoolUsage', ctypes.c_size_t),
                ('QuotaPagedPoolUsage', ctypes.c_size_t),
                ('QuotaPeakNonPagedPoolUsage', ctypes.c_size_t),
                ('QuotaNonPagedPoolUsage', ctypes.c_size_t),
                ('PagefileUsage', ctypes.c_size_t),
                ('PeakPagefileUsage', ctypes.c_size_t),
            ]

        counters = PROCESS_MEMORY_COUNTERS()
        counters.cb = ctypes.sizeof(counters)
        kernel32 = ctypes.WinDLL('kernel32', use_last_error=True)
        psapi = ctypes.WinDLL('psapi', use_last_error=True)
        kernel32.GetCurrentProcess.restype = wintypes.HANDLE
        psapi.GetProcessMemoryInfo.argtypes = [
            wintypes.HANDLE,
            ctypes.POINTER(PROCESS_MEMORY_COUNTERS),
            wintypes.DWORD,
        ]
        psapi.GetProcessMemoryInfo.restype = wintypes.BOOL
        ok = psapi.GetProcessMemoryInfo(
            kernel32.GetCurrentProcess(), ctypes.byref(counters),
            counters.cb)
        return counters.WorkingSetSize / 2 ** 20 if ok else float('nan')
    try:
        with open('/proc/self/status', encoding='utf-8') as fh:
            for line in fh:
                if line.startswith('VmRSS:'):
                    return float(line.split()[1]) / 1024.0
    except OSError:
        pass
    return float('nan')


# --------------------------------------------------------------------------- #
# Data and initialisation: byte-identical to the torch experiment.
# --------------------------------------------------------------------------- #
def f_true(z: np.ndarray) -> np.ndarray:
    z0, z1, z2, z3, z4 = (z[:, i] for i in range(5))
    return np.sin(z0 * z1) + z2 ** 2 - np.log1p(np.abs(z3)) + np.tanh(z4) * z0


def make_data(n: int, seed: int):
    rng = np.random.default_rng(seed)
    z = rng.standard_normal((n, Z_DIM))
    x = np.empty((n, X_DIM), dtype=np.float64)
    x[:, :Z_DIM] = z + SIGMA * rng.standard_normal((n, Z_DIM))
    x[:, Z_DIM:] = z + SIGMA * rng.standard_normal((n, Z_DIM))
    return x, f_true(z)


def build_split(seed: int = 0):
    xtr_raw, ytr_raw = make_data(N_TRAIN, seed)
    xva_raw, yva_raw = make_data(N_VAL, seed + 1)
    xte_raw, yte_raw = make_data(N_TEST, seed + 2)
    mu = xtr_raw.mean(0, keepdims=True)
    sd = xtr_raw.std(0, keepdims=True)
    sd[sd < 1e-8] = 1.0
    ym, ys = float(ytr_raw.mean()), float(ytr_raw.std()) or 1.0
    tfx = lambda a: ((a - mu) / sd).astype('float32')  # noqa: E731
    tfy = lambda a: ((a - ym) / ys).astype('float32')  # noqa: E731
    return dict(
        xtr=torch.from_numpy(tfx(xtr_raw)),
        # pc5l passes y as (batch, 1); a per-sample scalar would break the
        # frozen output Vode's shape bookkeeping inside vmap.
        ytr=torch.from_numpy(tfy(ytr_raw)[:, None]),
        xva=torch.from_numpy(tfx(xva_raw)),
        yva=torch.from_numpy(tfy(yva_raw)[:, None]),
        xte=torch.from_numpy(tfx(xte_raw)),
        yte=torch.from_numpy(tfy(yte_raw)[:, None]),
    )


def torch_initial_weights(seed: int, dims=DIMS):
    """Same draw as pc5l.net5.Net5.__init__ (generator seed + 7000)."""
    g = torch.Generator().manual_seed(seed + 7000)
    W, b = [], []
    for l in range(1, len(dims)):
        m, n = dims[l], dims[l - 1]
        W.append((torch.randn(m, n, generator=g) * math.sqrt(1.0 / n)).numpy())
        b.append(np.zeros(m, dtype=np.float32))
    return W, b


def torch_batches(seed: int, steps: int):
    """Same index stream as pc5l.run5.train (generator seed + 1000)."""
    g = torch.Generator().manual_seed(seed + 1000)
    return [
        torch.randint(0, N_TRAIN, (BS,), generator=g).numpy()
        for _ in range(steps)
    ]


# --------------------------------------------------------------------------- #
# Model
# --------------------------------------------------------------------------- #
class Model(pxc.EnergyModule):
    def __init__(self, dims=DIMS, act=jax.nn.tanh):
        super().__init__()
        self.act = px.static(act)
        self.layers = [pxnn.Linear(i, o) for i, o in zip(dims[:-1], dims[1:])]
        self.vodes = [pxc.Vode() for _ in self.layers]
        self.vodes[-1].h.frozen = True

    def __call__(self, x, y=None):
        for layer, vode in zip(self.layers[:-1], self.vodes[:-1]):
            x = vode(self.act(layer(x)))
        x = self.vodes[-1](self.layers[-1](x))
        if y is not None:
            self.vodes[-1].set('h', y)
        return self.vodes[-1].get('u')


vode_mask = pxu.M(pxc.VodeParam | pxc.VodeParam.Cache).to((None, 0))


@pxf.vmap(vode_mask, in_axes=(0, 0), out_axes=0)
def forward(x, y, *, model):
    return model(x, y)


@pxf.vmap(vode_mask, in_axes=(0,), out_axes=(None, 0), axis_name='batch')
def energy(x, *, model):
    y_ = model(x, None)
    return jax.lax.psum(model.energy().sum(), 'batch'), y_


def _meta_j(x, model):
    """Per-sample meta-PE objective J of pc5l.net5.Net5.meta_parts.

    J = 1/2 sum_{l=1..L-1} ||r_l||^2 with
        d_l = z_l - c_l                     (offset from the frozen path)
        r_l = d_l - (d_{l+1} * fp_{l+1}) @ W[l]
    where c and fp are the feedforward path and its Jacobian recomputed from x.
    The batch-sum convention of the torch code is irrelevant for the per-sample
    gradient, so it is dropped here.
    """
    L = len(model.layers)
    # The frozen path must be recomputed from x and the *weights*: the Vode
    # input u_l is recomputed from the current h_{l-1} at every settle step, so
    # it is NOT frozen (and using it makes J a different function).
    c = [x]
    for layer in model.layers[:-1]:
        c.append(jax.nn.tanh(layer(c[-1])))
    c.append(model.layers[-1](c[-1]))
    d = [None] + [model.vodes[l - 1].get('h') - c[l] for l in range(1, L + 1)]
    fp = [None] * (L + 1)
    for l in range(1, L):
        fp[l] = 1.0 - c[l] ** 2
    fp[L] = jnp.ones_like(c[L])
    tot = 0.0
    for l in range(1, L):
        W = model.layers[l].nn.weight.get()
        r = d[l] - (d[l + 1] * fp[l + 1]) @ W
        tot = tot + 0.5 * (r * r).sum()
    return tot


@pxf.vmap(vode_mask, in_axes=(0,), out_axes=(None, 0), axis_name='batch')
def meta_energy(x, *, model):
    y_ = model(x, None)
    return jax.lax.psum(_meta_j(x, model), 'batch'), y_


@pxf.vmap(vode_mask, in_axes=(0,), out_axes=0)
def meta_j(x, *, model):
    model(x, None)
    return _meta_j(x, model)


@pxf.vmap(vode_mask, in_axes=(0,), out_axes=0)
def layer_errors(x, *, model):
    """Per-sample squared error of every layer, with h left at its current
    value: call after settling, this is e_l = h_l - u_l of the torch code."""
    model(x, None)
    return jnp.stack([v.energy() for v in model.vodes], axis=-1)


@pxf.jit()
def init_step(x, y, *, model):
    with pxu.step(model, pxc.STATUS.INIT, clear_params=pxc.VodeParam.Cache):
        forward(x, y, model=model)


@pxf.jit()
def inference_step(x, *, model, optim_h):
    with pxu.step(model, clear_params=pxc.VodeParam.Cache):
        (e, _), g = pxf.value_and_grad(
            pxu.M_hasnot(pxc.VodeParam, frozen=True).to([False, True]),
            has_aux=True,
        )(energy)(x, model=model)
    optim_h.step(model, g['model'])
    return e


@pxf.jit()
def weight_step(x, y, *, model, optim_w):
    with pxu.step(model, clear_params=pxc.VodeParam.Cache):
        (e, _), g = pxf.value_and_grad(
            pxu.M(pxnn.LayerParam).to([False, True]), has_aux=True
        )(energy)(x, model=model)
    optim_w.step(model, g['model'], scale_by=1.0 / x.shape[0])
    return e


def make_settle(T, meta=False):
    """Fuse the T inference steps into one lax.scan.

    Numerically identical to calling inference_step T times (verified bit for
    bit in pcx_mre/_probe_scan.py) but about 10x faster, because the Python
    loop never re-enters the jitted function.
    """
    obj = meta_energy if meta else energy

    def settle_body(_, x, *, model, optim_h):
        with pxu.step(model, clear_params=pxc.VodeParam.Cache):
            (e, _), g = pxf.value_and_grad(
                pxu.M_hasnot(pxc.VodeParam, frozen=True).to([False, True]),
                has_aux=True,
            )(obj)(x, model=model)
        optim_h.step(model, g['model'])
        return (x,), e

    @pxf.jit()
    def settle(x, *, model, optim_h):
        with pxu.step(model, clear_params=pxc.VodeParam.Cache):
            (_,), _ = pxf.scan(settle_body, xs=jnp.arange(T))(
                x, model=model, optim_h=optim_h)
    return settle


@pxf.jit()
def eval_forward(x, *, model):
    with pxu.step(model, pxc.STATUS.INIT, clear_params=pxc.VodeParam.Cache):
        y_ = forward(x, None, model=model)
    return y_


def r2_score(pred, target) -> float:
    pred = np.asarray(pred, dtype=np.float64).reshape(-1)
    target = np.asarray(target, dtype=np.float64).reshape(-1)
    ss_res = float(((pred - target) ** 2).sum())
    ss_tot = float(((target - target.mean()) ** 2).sum())
    return 1.0 - ss_res / ss_tot if ss_tot > 1e-12 else float('nan')


def median(xs):
    if not xs:
        return float('nan')
    xs = sorted(xs)
    n = len(xs)
    return xs[n // 2] if n % 2 else 0.5 * (xs[n // 2 - 1] + xs[n // 2])


class Logger:
    def __init__(self, path: Path):
        path.parent.mkdir(parents=True, exist_ok=True)
        self._fh = open(path, 'w', encoding='utf-8')

    def log(self, msg=''):
        print(msg, flush=True)
        self._fh.write(str(msg) + '\n')
        self._fh.flush()

    def close(self):
        self._fh.close()


def per_layer_errors(model, x):
    """Mean per-sample squared error e_l, exactly the torch definition."""
    with pxu.step(model, clear_params=pxc.VodeParam.Cache):
        e = layer_errors(x, model=model)
    return [float(v) for v in np.asarray(e, dtype=np.float64).mean(axis=0)]


def normalise(model):
    """Group-B variance normalisation, applied after each weight update."""
    pre, post = [], []
    for layer in model.layers:
        W = layer.nn.weight.get()
        m, n = W.shape
        s = float(jnp.linalg.svd(W, compute_uv=False)[0])
        pre.append(s)
        # torch's W.std() is unbiased (ddof=1); jnp.std defaults to ddof=0.
        sw = float(jnp.std(W, ddof=1))
        if sw > 0.0:
            W = W / ((math.sqrt(m) + math.sqrt(n)) * sw)
            layer.nn.weight.set(W)
        post.append(float(jnp.linalg.svd(W, compute_uv=False)[0]))
    return pre, post


def run(args, log: Logger) -> dict:
    log.log(f'pcx five-layer reproduction | {platform.platform()} | '
            f'python {platform.python_version()}')
    log.log(f'jax {jax.__version__} | devices {[str(d) for d in jax.devices()]}')
    log.log('versions: ' + ', '.join(
        f'{name} {version(name)}'
        for name in ('pcx', 'jaxlib', 'optax', 'equinox')))
    log.log(f'config: {vars(args)}')

    split = build_split(args.seed)
    xt, yt = split['xtr'], split['ytr']
    xv, yv = split['xva'], split['yva']
    xe, ye = split['xte'], split['yte']
    log.log(f'data: train {tuple(xt.shape)} val {tuple(xv.shape)} '
            f'test {tuple(xe.shape)} (split seed {args.seed})')

    W0, b0 = torch_initial_weights(args.seed)
    torch.manual_seed(args.seed)
    px.RKG.seed(args.seed)
    model = Model()
    for l, layer in enumerate(model.layers):
        layer.nn.weight.set(jnp.asarray(W0[l]))
        layer.nn.bias.set(jnp.asarray(b0[l]))
    log.log(f'architecture {DIMS} tanh hidden | injected torch init '
            f'(generator seed {args.seed + 7000}) | params {N_PARAMS}')

    optim_w = pxu.Optim(lambda: optax.adam(args.lr), pxu.M(pxnn.LayerParam)(model))
    # torch settles with z -= ILR * dE/dz where E = sum e^2, i.e. the step is
    # 2*ILR * (e - ...).  The Vode energy is 0.5 * sum e^2, so its gradient is
    # already (e - ...) and the matching SGD rate is lr_h = 2 * ILR.
    #
    # Meta-PE is different: torch's J is also a half-sum, so z -= ILR * dJ/dz
    # maps one-to-one onto sgd(ILR) on pcx's meta_energy.  Using 2*ILR here
    # (as a plain-E run does) overshoots and is what made group B diverge from
    # the torch trajectory.
    lr_h = ILR if args.meta else 2.0 * ILR
    optim_h = pxu.Optim(lambda: optax.sgd(lr_h))
    settle = make_settle(args.T, meta=args.meta)

    warm_idx = np.arange(BS)
    with pxu.step(model, pxc.STATUS.INIT, clear_params=pxc.VodeParam.Cache):
        forward(jnp.asarray(xt[warm_idx]), jnp.asarray(yt[warm_idx]), model=model)
    model.clear_params(pxc.VodeParam)

    # The h-optimizer is re-initialised for every mini-batch so that the settle
    # state does not carry over.  Optim.init() also rebuilds its *static* filter
    # pytree, and a fresh static object identity is a fresh jax.jit cache key:
    # without this hoist jax retains one compiled `settle` per training step,
    # which is exactly the linear RSS growth and the per-step slowdown reported
    # in REPORT_pcx_vs_torch.md.  Measured in pcx_mre/_probe_leak.py: cache
    # 1 -> N and +60 ms/step with the per-step init, cache 1 and flat time with
    # the filter built once.  Only the dynamic state is reset per step.
    optim_h.init(pxu.M_hasnot(pxc.VodeParam, frozen=True)(model))
    h_filter0 = optim_h.filter.get()
    h_state0 = optim_h.state.get()

    def reset_h():
        optim_h.filter.set(h_filter0)
        optim_h.state.set(h_state0)

    xte_j = jnp.asarray(xe)
    batch_ref = jnp.asarray(xv[:128])
    ybatch_ref = jnp.asarray(yv[:128])

    def eval_all():
        model.clear_params(pxc.VodeParam)
        pred = eval_forward(xte_j, model=model)
        model.clear_params(pxc.VodeParam)
        return r2_score(np.asarray(pred), ye.numpy())

    def probe(T):
        """Settle the probe batch for T steps, then read the layer errors."""
        reset_h()
        init_step(batch_ref, ybatch_ref, model=model)
        settle(batch_ref, model=model, optim_h=optim_h)
        errs = per_layer_errors(model, batch_ref)
        model.clear_params(pxc.VodeParam)
        return errs

    r2_init = eval_all()
    e_init = probe(args.T)
    total0 = sum(e_init)
    log.log('before training: test R^2 %+.4f | probe energy %.4f'
            % (r2_init, total0))

    batches = torch_batches(args.seed, args.steps)
    rows = []
    t0 = time.perf_counter()
    step = 0
    crash = ''
    stop_reason = 'steps'

    for step in range(1, args.steps + 1):
        idx = batches[step - 1]
        xb = jnp.asarray(xt[idx])
        yb = jnp.asarray(yt[idx])

        init_step(xb, yb, model=model)
        reset_h()
        settle(xb, model=model, optim_h=optim_h)
        weight_step(xb, yb, model=model, optim_w=optim_w)
        model.clear_params(pxc.VodeParam)

        if args.norm:
            normalise(model)

        if step % args.eval_every == 0:
            r2 = eval_all()
            errs = probe(args.T)
            got_finite = all(math.isfinite(v) for v in errs + [r2])
            rows.append(dict(step=step, test_r2=r2, energy=sum(errs),
                             e=errs,
                             wmax=max(float(np.abs(np.asarray(W.get())).max())
                                      for W in (l.nn.weight for l in model.layers)),
                             rss_mb=rss_mb(),
                             elapsed=time.perf_counter() - t0))
            if not got_finite or r2 < -1.0:
                crash = 'non-finite or R^2 < -1'
                stop_reason = 'crash'
                log.log('CRASH at step %d: %s' % (step, crash))
                break
            if step % args.log_every == 0 or step <= args.eval_every:
                log.log('step %4d  test %+.4f  E %.3e  wmax %.2f  '
                    'rss %.0f MB  %.0fs'
                        % (step, r2, sum(errs), rows[-1]['wmax'],
                       rows[-1]['rss_mb'], time.perf_counter() - t0))

    elapsed = time.perf_counter() - t0
    last = rows[-1]
    tail = [r for r in rows if r['step'] > args.steps - 2000]
    m1 = [r['test_r2'] for r in rows
          if args.steps - 1999 <= r['step'] <= args.steps - 1000]
    m2 = [r['test_r2'] for r in rows if r['step'] > args.steps - 1000]
    M1, M2 = median(m1), median(m2)

    res = dict(tag=args.tag, seed=args.seed, steps_run=step,
               steps_requested=args.steps, T=args.T, lr=args.lr,
               lr_h=lr_h, batch=BS, norm=args.norm, meta=args.meta,
               stop_reason=stop_reason, crash=crash, elapsed_s=elapsed,
               n_params=N_PARAMS, r2_init=r2_init,
               e_init=e_init,
               test_r2_tail_med=median([r['test_r2'] for r in tail]),
               test_r2_final=last['test_r2'],
               best_test_r2=max(r['test_r2'] for r in rows),
               best_test_step=max(rows, key=lambda r: r['test_r2'])['step'],
               energy_final=last['energy'],
               e_final=last['e'],
               e_shares=[v / last['energy'] for v in last['e']],
               wmax_final=last['wmax'],
               rss_mb_first=rows[0]['rss_mb'],
               rss_mb_final=last['rss_mb'],
               rss_mb_peak=max(r['rss_mb'] for r in rows),
               M1=M1, M2=M2, M2_minus_M1=M2 - M1,
               converged=abs(M2 - M1) < 0.005)

    with open(OUT / ('five_layer_%s.json' % args.tag), 'w',
              encoding='utf-8') as fh:
        json.dump(res, fh, indent=2)
    with open(OUT / ('five_layer_%s.csv' % args.tag), 'w', newline='',
              encoding='utf-8') as fh:
        w = csv.writer(fh)
        w.writerow(['step', 'test_r2', 'energy'] +
                   ['e%d' % (l + 1) for l in range(len(DIMS) - 1)] +
                   ['wmax', 'rss_mb', 'elapsed_s'])
        for r in rows:
            w.writerow([r['step'], '%.10g' % r['test_r2'], '%.10g' % r['energy']]
                       + ['%.10g' % v for v in r['e']]
                       + ['%.10g' % r['wmax'], '%.1f' % r['rss_mb'],
                          '%.2f' % r['elapsed']])

    log.log('')
    tag_desc = ('B (meta-PE%s)' % (' + norm' if args.norm else '')
                if args.meta else
                ('A + norm' if args.norm else 'A'))
    log.log('--- numbers (pcx, group %s) ---' % tag_desc)
    log.log('1) test  R^2, tail-2000 median = %.4f  (final %.4f, best %.4f @ %d)'
            % (res['test_r2_tail_med'], res['test_r2_final'],
               res['best_test_r2'], res['best_test_step']))
    log.log('2) e shares at the last eval   = '
            + ' : '.join('%.3f' % v for v in res['e_shares']))
    log.log('   raw e                       = '
            + ' / '.join('%.3e' % v for v in res['e_final']))
    log.log('3) max|w| final                = %.3f' % res['wmax_final'])
    log.log('4) crash                       = %s'
            % (crash if crash else 'no (ran %d steps)' % step))
    log.log('5) M1 %.4f -> M2 %.4f  diff %+.4f  %s'
            % (M1, M2, M2 - M1, 'CONVERGED' if res['converged']
               else 'NOT converged'))
    log.log('6) wall time                   = %.1f s (%d steps, %.1f ms/step)'
            % (elapsed, step, 1000.0 * elapsed / max(step, 1)))
    log.log('7) rss                         = %.0f MB first -> %.0f MB final '
            '(peak %.0f MB)'
            % (res['rss_mb_first'], res['rss_mb_final'], res['rss_mb_peak']))
    log.log('finish marker: DONE')
    return res


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--seed', type=int, default=0)
    ap.add_argument('--steps', type=int, default=8000)
    ap.add_argument('--T', type=int, default=400)
    ap.add_argument('--lr', type=float, default=3e-3)
    ap.add_argument('--eval-every', type=int, default=250)
    ap.add_argument('--log-every', type=int, default=1000)
    ap.add_argument('--norm', action='store_true',
                    help='also apply group-B variance normalisation')
    ap.add_argument('--meta', action='store_true',
                    help='settle on the meta-PE objective J instead of E')
    ap.add_argument('--tag', default='A')
    args = ap.parse_args(argv)

    torch.set_num_threads(8)
    log = Logger(OUT / ('five_layer_%s.log' % args.tag))
    try:
        res = run(args, log)
    finally:
        log.close()
    return 0 if res['stop_reason'] == 'steps' else 1


if __name__ == '__main__':
    raise SystemExit(main())
