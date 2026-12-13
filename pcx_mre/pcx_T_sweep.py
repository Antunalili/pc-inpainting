"""The T sweep again, this time built out of pcx components.

Purpose: cross-check the hand-written NumPy result.  If pcx reproduces
T=5 -> 0.8314 (and T=0 -> 0.5873) then the two implementations agree and the
T curve is not an artefact of one code base.  If they disagree, the cause is
semantics (which energy pcx minimises), not numerics.

Mapping between the spec and pcx:

    spec                     pcx
    ----------------------   ------------------------------------------------
    u1 = tanh(W1 x + b1)     layer 0 + Vode 0
    u2 = tanh(W2 h1 + b2)    layer 1 + Vode 1
    y  = V h2 + bv           layer 2 + Vode 2, FROZEN and set to the target
    E = |h1-u1|^2
      + |h2-u2|^2
      + |target-y|^2         the frozen Vode 2 is exactly this third term

pcx's Vode energy is 0.5*|h-u|^2, i.e. half the spec's E, so the settle rate
must be doubled: SGD(2 * LR_H) on the pcx energy == GD(LR_H) on E.

Everything else (data, init scale, Adam, 15000 steps, batch 32) is taken from
pc_two_layer_T so the comparison is like for like.

Run:  .\\.venv\\Scripts\\python.exe pcx_mre\\pcx_T_sweep.py --ts 0,2,5
"""

from __future__ import annotations

import argparse
import json
import time

import jax
import jax.numpy as jnp
import numpy as np
import optax
import pcx as px
import pcx.functional as pxf
import pcx.nn as pxnn
import pcx.predictive_coding as pxc
import pcx.utils as pxu

from pc_two_layer_T import (
    BATCH, D_OUT, K1, K2, LR, LR_H, STEPS, generate, pairs, pooled_r2,
)

DIMS = (D_OUT, K1, K2, D_OUT)          # 20 -> 16 -> 16 -> 20
N_PARAMS = D_OUT * K1 + K1 + K1 * K2 + K2 + K2 * D_OUT + D_OUT


class Model(pxc.EnergyModule):
    def __init__(self, dims=DIMS, act=jax.nn.tanh):
        super().__init__()
        self.act = px.static(act)
        self.layers = [pxnn.Linear(i, o) for i, o in zip(dims[:-1], dims[1:])]
        self.vodes = [pxc.Vode() for _ in self.layers]
        # The readout node holds the target, so it must not settle.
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


@pxf.vmap(vode_mask, in_axes=(0,), out_axes=None, axis_name='batch')
def layer_energies(x, *, model):
    model(x, None)
    return jax.lax.psum(jnp.stack([v.energy() for v in model.vodes]), 'batch'), 0.0


@pxf.jit()
def init_step(x, y, *, model):
    with pxu.step(model, pxc.STATUS.INIT, clear_params=pxc.VodeParam.Cache):
        forward(x, y, model=model)


@pxf.jit()
def weight_step(x, y, *, model, optim_w):
    with pxu.step(model, clear_params=pxc.VodeParam.Cache):
        (e, _), g = pxf.value_and_grad(
            pxu.M(pxnn.LayerParam).to([False, True]), has_aux=True
        )(energy)(x, model=model)
    optim_w.step(model, g['model'], scale_by=1.0 / x.shape[0])
    return e


def make_settle(T):
    def body(_, x, *, model, optim_h):
        with pxu.step(model, clear_params=pxc.VodeParam.Cache):
            (e, _), g = pxf.value_and_grad(
                pxu.M_hasnot(pxc.VodeParam, frozen=True).to([False, True]),
                has_aux=True,
            )(energy)(x, model=model)
        optim_h.step(model, g['model'])
        return (x,), e

    @pxf.jit()
    def settle(x, *, model, optim_h):
        with pxu.step(model, clear_params=pxc.VodeParam.Cache):
            (_,), _ = pxf.scan(body, xs=jnp.arange(T))(
                x, model=model, optim_h=optim_h)
    return settle


@pxf.jit()
def eval_forward(x, *, model):
    with pxu.step(model, pxc.STATUS.INIT, clear_params=pxc.VodeParam.Cache):
        y_ = forward(x, None, model=model)
    return y_


def per_layer_energy(model, x):
    with pxu.step(model, clear_params=pxc.VodeParam.Cache):
        e, _ = layer_energies(x, model=model)
    return np.asarray(e, dtype=np.float64)


def run(T, seed, xt, xne, xe, xne_test, ym, steps, log=print):
    """Train with settling depth T.  Returns a dict of the reported numbers."""
    px.RKG.seed(seed)
    model = Model()

    # Same init distribution as the NumPy implementation (std = 1/sqrt(n_in)).
    rng = np.random.default_rng(seed)
    for l, layer in enumerate(model.layers):
        n_in = layer.nn.weight.get().shape[1]
        layer.nn.weight.set(jnp.asarray(
            rng.normal(0.0, 1.0 / np.sqrt(n_in),
                       layer.nn.weight.get().shape), dtype=jnp.float32))
        layer.nn.bias.set(jnp.zeros(layer.nn.bias.get().shape, jnp.float32))

    V_init = np.asarray(model.layers[-1].nn.weight.get(), dtype=np.float64)

    optim_w = pxu.Optim(lambda: optax.adam(LR), pxu.M(pxnn.LayerParam)(model))
    # pcx energy = 0.5 * spec E  =>  double the settle rate.
    optim_h = pxu.Optim(lambda: optax.sgd(2.0 * LR_H))
    settle = make_settle(T)

    warm = np.arange(BATCH)
    init_step(jnp.asarray(xt[warm]), jnp.asarray(xne[warm] - ym), model=model)
    model.clear_params(pxc.VodeParam)

    # Build the h-optimiser state once: re-initialising per step makes the
    # static filter identity a new jit cache key and leaks memory.
    optim_h.init(pxu.M_hasnot(pxc.VodeParam, frozen=True)(model))
    h_filter0 = optim_h.filter.get()
    h_state0 = optim_h.state.get()

    def reset_h():
        optim_h.filter.set(h_filter0)
        optim_h.state.set(h_state0)

    xe_j = jnp.asarray(xe)

    def eval_all():
        model.clear_params(pxc.VodeParam)
        pred = eval_forward(xe_j, model=model)
        model.clear_params(pxc.VodeParam)
        return pooled_r2(np.asarray(pred, dtype=np.float64) + ym, xne_test, ym)

    rng_b = np.random.default_rng(seed)
    n = len(xt)
    t0 = time.perf_counter()
    for it in range(1, steps + 1):
        idx = rng_b.integers(0, n, BATCH)
        xb = jnp.asarray(xt[idx])
        yb = jnp.asarray(xne[idx] - ym)

        init_step(xb, yb, model=model)
        reset_h()
        settle(xb, model=model, optim_h=optim_h)
        weight_step(xb, yb, model=model, optim_w=optim_w)
        model.clear_params(pxc.VodeParam)

        if log is not None and it % 3000 == 0:
            log('      step %5d  test fwd R2 %.4f'
                % (it, eval_all()))
    elapsed = time.perf_counter() - t0

    r2_fwd = eval_all()

    # gap and per-layer energy on a training probe batch, as in the NumPy run
    pidx = np.arange(256)
    pb = jnp.asarray(xt[pidx])
    yb = jnp.asarray(xne[pidx] - ym)
    init_step(pb, yb, model=model)
    reset_h()
    settle(pb, model=model, optim_h=optim_h)
    errs = per_layer_energy(model, pb)
    model.clear_params(pxc.VodeParam)

    # readout drift
    V_fin = np.asarray(model.layers[-1].nn.weight.get(), dtype=np.float64)
    drift = float(np.linalg.norm(V_fin - V_init) / np.linalg.norm(V_init))

    return dict(r2_forward=r2_fwd, e_layers=[float(v) for v in errs],
                V_drift=drift, elapsed=elapsed, T=T, seed=seed)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--ts', default='0,2,5')
    ap.add_argument('--seeds', default='0')
    ap.add_argument('--steps', type=int, default=STEPS)
    ap.add_argument('--out', default='_pcx_T_sweep.json')
    args = ap.parse_args()

    ts = [int(t) for t in args.ts.split(',')]
    seeds = [int(s) for s in args.seeds.split(',')]

    A, C, trajs = generate()
    xt, xne = pairs(trajs[:15])
    xe, xne_test = pairs(trajs[15:])
    ym = xne.mean(0)

    B = np.linalg.solve(xt.T @ xt, xt.T @ xne)
    ar1 = pooled_r2(xe @ B, xne_test, ym)

    print('data: %s train, %s test | params %d | AR(1) %.4f'
          % (xt.shape, xe.shape, N_PARAMS, ar1))

    out = dict(config=dict(dims=DIMS, params=N_PARAMS, lr=LR, lr_h=LR_H,
                           pcx_settle_rate=2.0 * LR_H, steps=args.steps,
                           batch=BATCH, ts=ts, seeds=seeds),
               ar1=ar1, results={})
    for T in ts:
        rows = []
        for sd in seeds:
            print('  T=%-4d seed %d' % (T, sd))
            r = run(T, sd, xt, xne, xe, xne_test, ym, args.steps)
            print('    fwd %.4f  e_layers %s  Vdrift %.3f  %.1fs'
                  % (r['r2_forward'],
                     ' '.join('%.3e' % v for v in r['e_layers']),
                     r['V_drift'], r['elapsed']))
            rows.append(r)
        out['results'][str(T)] = rows

    print('\n%-5s %10s %10s %10s' % ('T', 'pcx fwd R2', 'e_out', 'V drift'))
    for T in ts:
        m = float(np.median([r['r2_forward'] for r in out['results'][str(T)]]))
        eo = float(np.median([r['e_layers'][-1] for r in out['results'][str(T)]]))
        vd = float(np.median([r['V_drift'] for r in out['results'][str(T)]]))
        print('%-5d %10.4f %10.4f %10.3f' % (T, m, eo, vd))

    with open(args.out, 'w') as f:
        json.dump(out, f, indent=2)
    print('\nwritten %s' % args.out)


if __name__ == '__main__':
    main()
