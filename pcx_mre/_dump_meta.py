"""Dump J and per-layer ||d||, ||r|| for torch and pcx at the initial state."""

from __future__ import annotations

import sys
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent / 'pc5l'))

import pcx as px
import pcx.predictive_coding as pxc
import pcx.utils as pxu

import net5
import repro_five_layer as R

B = 128
SEED = 0


def torch_dump():
    torch.manual_seed(SEED)
    net = net5.Net5(SEED)
    s = R.build_split(SEED)
    x, y = s['xtr'][:B], s['ytr'][:B]
    with torch.no_grad():
        L = net.L
        c, a_c, fp_c = net.feedforward(x)
        z = [x] + [c[l].clone() for l in range(1, L)] + [y.clone()]
        d = [None] + [z[l] - c[l] for l in range(1, L + 1)]
        r = [None] * (L + 1)
        for l in range(1, L):
            r[l] = d[l] - (d[l + 1] * fp_c[l + 1]) @ net.W[l]
        J = 0.5 * sum(float((r[l] ** 2).sum()) for l in range(1, L))
    print('torch  J/sample = %.10e' % (J / B))
    for l in range(1, L + 1):
        nd = float(torch.sqrt((d[l] ** 2).sum()))
        nr = (float(torch.sqrt((r[l] ** 2).sum()))
              if r[l] is not None else float('nan'))
        print('  torch l=%d  ||d||=%.6e  ||r||=%.6e' % (l, nd, nr))


def pcx_dump():
    s = R.build_split(SEED)
    xt, yt = s['xtr'][:B], s['ytr'][:B]
    W0, b0 = R.torch_initial_weights(SEED)
    px.RKG.seed(SEED)
    model = R.Model()
    for l, layer in enumerate(model.layers):
        layer.nn.weight.set(jnp.asarray(W0[l]))
        layer.nn.bias.set(jnp.asarray(b0[l]))
    xj, yj = jnp.asarray(xt), jnp.asarray(yt)
    with pxu.step(model, pxc.STATUS.INIT, clear_params=pxc.VodeParam.Cache):
        R.forward(xj, yj, model=model)

    L = len(model.layers)
    h = [np.asarray(v.get('h')) for v in model.vodes]
    W = [np.asarray(l.nn.weight.get()) for l in model.layers]

    def one(x):
        c = [x]
        for layer in model.layers[:-1]:
            c.append(jax.nn.tanh(layer(c[-1])))
        c.append(model.layers[-1](c[-1]))
        return c

    c = [np.asarray(v) for v in jax.vmap(one)(xj)]
    d = [None] + [h[l] - c[l + 1] for l in range(L)]
    J = float(np.asarray(R.meta_j(xj, model=model)).mean())
    print()
    print('pcx    J/sample = %.10e' % J)
    for l in range(1, L + 1):
        print('  pcx   l=%d  ||d||=%.6e' % (l, np.linalg.norm(d[l])))
    fp = [None] * (L + 1)
    for l in range(1, L):
        fp[l] = 1.0 - c[l] ** 2
    fp[L] = np.ones_like(c[L])
    for l in range(1, L):
        r = d[l] - np.einsum('ij,jk->ik', d[l + 1] * fp[l + 1], W[l])
        print('  pcx   l=%d  ||r||=%.6e  (W%d %s)'
              % (l, np.linalg.norm(r), l + 1, W[l].shape))


if __name__ == '__main__':
    torch_dump()
    pcx_dump()
    print('finish marker: DONE')
