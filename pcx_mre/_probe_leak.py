"""Probe the per-step memory/time growth of the five-layer reproduction.

Hypothesis: `optim_h.init(...)` is called inside the training loop, and it
does `self.optax_opt.set(self.optax_opt_fn())` with
`optax_opt_fn = lambda: optax.sgd(lr)`.  That builds a *fresh*
`GradientTransformation` object (new closures) on every call.  The object is
stored in a `StaticParam`, so it becomes a static argument of the jitted
`settle`.  `StaticParam` has a value-based `__eq__` but the default
identity-based `__hash__`, so every step is a cache miss that lands in the
same hash bucket: one compiled executable retained per step, and a linear
scan over the growing bucket on every later call.

This probe measures, on a short run, whether
  (a) the jax cache of `settle` grows by one entry per training step, and
  (b) step time grows with cache size,
then repeats with a singleton optax transform to show the fix.

Run:

    .\\.venv\\Scripts\\python.exe pcx_mre\\_probe_leak.py
"""

from __future__ import annotations

import time

import jax
import jax.numpy as jnp
import numpy as np
import optax
import torch

import pcx as px
import pcx.predictive_coding as pxc
import pcx.utils as pxu

from repro_five_layer import (
    BS, DIMS, ILR, Model, build_split, energy, forward, init_step,
    make_settle, normalise, torch_initial_weights,
)

N_STEPS = 20
T = 20
LR = 3e-3


def cache_size(fn) -> int:
    """Number of compiled executables retained by a jax.jit function."""
    try:
        return int(fn._cache_size())
    except Exception as exc:  # pragma: no cover - jax version drift
        print('  (cache size unavailable: %s)' % exc)
        return -1


def build(seed: int = 0):
    split = build_split(seed)
    xt, yt = split['xtr'], split['ytr']
    W0, b0 = torch_initial_weights(seed)
    torch.manual_seed(seed)
    px.RKG.seed(seed)
    model = Model()
    for l, layer in enumerate(model.layers):
        layer.nn.weight.set(jnp.asarray(W0[l]))
        layer.nn.bias.set(jnp.asarray(b0[l]))
    return split, xt, yt, model


def run_batch(xt, yt, model, optim_w, optim_h, settle, batches, n):
    t0 = time.perf_counter()
    rows = []
    for step in range(1, n + 1):
        idx = batches[step - 1]
        xb = jnp.asarray(xt[idx])
        yb = jnp.asarray(yt[idx])
        init_step(xb, yb, model=model)
        optim_h.init(pxu.M_hasnot(pxc.VodeParam, frozen=True)(model))
        settle(xb, model=model, optim_h=optim_h)
        optim_h.clear()
        from repro_five_layer import weight_step
        weight_step(xb, yb, model=model, optim_w=optim_w)
        model.clear_params(pxc.VodeParam)
        normalise(model)
        rows.append((step, time.perf_counter() - t0,
                     cache_size(settle.wrap_fn)))
    return rows


def run_batch_reuse(xt, yt, model, optim_w, optim_h, settle, batches, n):
    """Same loop, but the h-optimizer's static filter is built once and
    re-installed by identity on every step instead of being rebuilt by
    `Optim.init()`."""
    from repro_five_layer import weight_step

    optim_h.init(pxu.M_hasnot(pxc.VodeParam, frozen=True)(model))
    filter0 = optim_h.filter.get()
    state0 = optim_h.state.get()

    t0 = time.perf_counter()
    rows = []
    for step in range(1, n + 1):
        idx = batches[step - 1]
        xb = jnp.asarray(xt[idx])
        yb = jnp.asarray(yt[idx])
        init_step(xb, yb, model=model)
        optim_h.filter.set(filter0)
        optim_h.state.set(state0)
        settle(xb, model=model, optim_h=optim_h)
        weight_step(xb, yb, model=model, optim_w=optim_w)
        model.clear_params(pxc.VodeParam)
        normalise(model)
        rows.append((step, time.perf_counter() - t0,
                     cache_size(settle.wrap_fn)))
    return rows


def main() -> int:
    torch.set_num_threads(8)
    split, xt, yt, model = build()
    idx_all = np.arange(len(xt))
    rng = np.random.default_rng(0)
    batches = [rng.choice(idx_all, BS, replace=False) for _ in range(N_STEPS)]

    print('DIMS %s  T=%d  steps=%d  jax %s'
          % (DIMS, T, N_STEPS, jax.__version__))

    # --- variant 1: current code, fresh optax transform on every init -----
    px.RKG.seed(0)
    model = Model()
    W0, b0 = torch_initial_weights(0)
    for l, layer in enumerate(model.layers):
        layer.nn.weight.set(jnp.asarray(W0[l]))
        layer.nn.bias.set(jnp.asarray(b0[l]))
    optim_w = pxu.Optim(lambda: optax.adam(LR), pxu.M(__import__(
        'pcx.nn', fromlist=['x']).LayerParam)(model))
    optim_h = pxu.Optim(lambda: optax.sgd(ILR))
    settle = make_settle(T, meta=True)
    print('\n[variant 1] fresh optax.sgd(...) on every optim_h.init()')
    rows = run_batch(xt, yt, model, optim_w, optim_h, settle, batches,
                     N_STEPS)
    for step, t, c in rows:
        if step <= 5 or step % 5 == 0:
            print('  step %2d  t=%6.2fs  cache=%d' % (step, t, c))

    # --- variant 2: singleton optax transform -----------------------------
    px.RKG.seed(0)
    model = Model()
    for l, layer in enumerate(model.layers):
        layer.nn.weight.set(jnp.asarray(W0[l]))
        layer.nn.bias.set(jnp.asarray(b0[l]))
    import pcx.nn as pxnn
    optim_w = pxu.Optim(lambda: optax.adam(LR),
                        pxu.M(pxnn.LayerParam)(model))
    sgd_once = optax.sgd(ILR)
    optim_h = pxu.Optim(lambda: sgd_once)
    settle = make_settle(T, meta=True)
    print('\n[variant 2] one optax.sgd(...) reused')
    rows = run_batch(xt, yt, model, optim_w, optim_h, settle, batches,
                     N_STEPS)
    for step, t, c in rows:
        if step <= 5 or step % 5 == 0:
            print('  step %2d  t=%6.2fs  cache=%d' % (step, t, c))

    # --- variant 3: reuse the static filter by identity -------------------
    px.RKG.seed(0)
    model = Model()
    for l, layer in enumerate(model.layers):
        layer.nn.weight.set(jnp.asarray(W0[l]))
        layer.nn.bias.set(jnp.asarray(b0[l]))
    optim_w = pxu.Optim(lambda: optax.adam(LR),
                        pxu.M(pxnn.LayerParam)(model))
    optim_h = pxu.Optim(lambda: sgd_once)
    settle = make_settle(T, meta=True)
    print('\n[variant 3] static filter reused by identity, no per-step init')
    rows = run_batch_reuse(xt, yt, model, optim_w, optim_h, settle, batches,
                           N_STEPS)
    for step, t, c in rows:
        if step <= 5 or step % 5 == 0:
            print('  step %2d  t=%6.2fs  cache=%d' % (step, t, c))

    print('\nDONE')
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
