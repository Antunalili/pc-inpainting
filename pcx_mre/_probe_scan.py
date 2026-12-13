"""Probe: can the T-step PC settling loop be fused into one lax.scan?"""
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

DIMS = (20, 16, 16, 16, 16, 1)
ILR = 0.02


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


@pxf.jit()
def init_step(x, y, *, model):
    with pxu.step(model, pxc.STATUS.INIT, clear_params=pxc.VodeParam.Cache):
        forward(x, y, model=model)


def settle_body(_, x, *, model, optim_h):
    with pxu.step(model, clear_params=pxc.VodeParam.Cache):
        (e, _), g = pxf.value_and_grad(
            pxu.M_hasnot(pxc.VodeParam, frozen=True).to([False, True]),
            has_aux=True,
        )(energy)(x, model=model)
    optim_h.step(model, g['model'])
    return (x,), e


def make_settle(T):
    @pxf.jit()
    def settle(x, *, model, optim_h):
        with pxu.step(model, clear_params=pxc.VodeParam.Cache):
            (e,), es = pxf.scan(settle_body, xs=jnp.arange(T))(
                x, model=model, optim_h=optim_h)
        return es
    return settle


def unfused_settle(model, optim_h, x, y, T):
    """The reference loop used by pcx_mre/mre_regression.py."""
    optim_h.clear()
    init_step(x, y, model=model)
    optim_h.init(pxu.M_hasnot(pxc.VodeParam, frozen=True)(model))
    out = []
    for _ in range(T):
        out.append(float(inference_step(x, model=model, optim_h=optim_h)))
    optim_h.clear()
    model.clear_params(pxc.VodeParam)
    return out


@pxf.jit()
def inference_step(x, *, model, optim_h):
    with pxu.step(model, clear_params=pxc.VodeParam.Cache):
        (e, _), g = pxf.value_and_grad(
            pxu.M_hasnot(pxc.VodeParam, frozen=True).to([False, True]),
            has_aux=True,
        )(energy)(x, model=model)
    optim_h.step(model, g['model'])
    return e


def main():
    key = jax.random.PRNGKey(0)
    px.RKG.seed(0)
    model = Model()
    optim_h = pxu.Optim(lambda: optax.sgd(4.0 * ILR))

    rng = np.random.default_rng(0)
    x = jnp.asarray(rng.standard_normal((128, 20)).astype('float32'))
    y = jnp.asarray(rng.standard_normal((128, 1)).astype('float32'))

    init_step(x, y, model=model)
    optim_h.init(pxu.M_hasnot(pxc.VodeParam, frozen=True)(model))

    settle = make_settle(10)
    t0 = time.perf_counter()
    es = settle(x, model=model, optim_h=optim_h)
    print('first call (compile):', time.perf_counter() - t0, 's')
    print('energies', np.asarray(es).ravel()[:5], '...')

    settle400 = make_settle(400)
    t0 = time.perf_counter()
    for _ in range(3):
        es = settle400(x, model=model, optim_h=optim_h)
    dt = (time.perf_counter() - t0) / 3
    print('T=400 fused:', dt, 's per settle')
    print('energy first/last:', float(np.asarray(es).ravel()[0]),
          float(np.asarray(es).ravel()[-1]))

    # Equivalence: same 40 steps, unfused reference vs fused scan.
    ref = unfused_settle(model, optim_h, x, y, 40)[:5]
    optim_h.clear()
    init_step(x, y, model=model)
    optim_h.init(pxu.M_hasnot(pxc.VodeParam, frozen=True)(model))
    fused = np.asarray(make_settle(40)(x, model=model,
                                       optim_h=optim_h)).ravel()[:5]
    print('unfused first 5:', ['%.6f' % v for v in ref])
    print('fused   first 5:', ['%.6f' % v for v in fused])
    print('max abs diff:', float(np.max(np.abs(np.array(ref) - fused))))


if __name__ == '__main__':
    main()
