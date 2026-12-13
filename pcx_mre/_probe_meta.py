"""Check that pcx's meta-PE settle step matches pc5l's torch update.

One fixed batch, one fixed weight set (the torch initialisation), one settle
step on each side.  torch does `z_l <- z_l - ILR * g_l`; pcx does a plain SGD
step on J, so with lr = ILR the two deltas should be identical up to float
noise.  Comparing the *delta* avoids having to reach into pcx's gradient
pytree.

    .\\.venv\\Scripts\\python.exe pcx_mre\\_probe_meta.py
"""

from __future__ import annotations

import sys
from pathlib import Path

import jax.numpy as jnp
import numpy as np
import optax
import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent / 'pc5l'))

import pcx as px
import pcx.predictive_coding as pxc
import pcx.utils as pxu

import net5
import repro_five_layer as R

BATCH = 128


def torch_first_step(seed=0):
    """pc5l.net5.infer(..., meta=True) for exactly one step."""
    torch.manual_seed(seed)
    net = net5.Net5(seed)
    split = R.build_split(seed)
    x = split['xtr'][:BATCH]
    y = split['ytr'][:BATCH]
    with torch.no_grad():
        L = net.L
        c, a_c, fp_c = net.feedforward(x)
        z = [x] + [c[l].clone() for l in range(1, L)] + [y.clone()]
        before = [z[l].clone() for l in range(1, L)]
        d, r, _ = net.meta_parts(z, c, fp_c)
        g = [None] * (L + 1)
        for l in range(1, L):
            gl = r[l]
            if l > 1:
                gl = gl - (r[l - 1] @ net.W[l - 1].T) * fp_c[l]
            g[l] = gl
        after = [z[l] - net5.ILR * g[l] for l in range(1, L)]
        return ([b.numpy() for b in before], [a.numpy() for a in after])


def pcx_first_step(seed=0):
    """One settle step on the meta-PE objective with lr = ILR."""
    split = R.build_split(seed)
    xt, yt = split['xtr'][:BATCH], split['ytr'][:BATCH]
    W0, b0 = R.torch_initial_weights(seed)
    px.RKG.seed(seed)
    model = R.Model()
    for l, layer in enumerate(model.layers):
        layer.nn.weight.set(jnp.asarray(W0[l]))
        layer.nn.bias.set(jnp.asarray(b0[l]))

    xj = jnp.asarray(xt)
    with pxu.step(model, pxc.STATUS.INIT, clear_params=pxc.VodeParam.Cache):
        R.forward(xj, jnp.asarray(yt), model=model)
    before = [np.asarray(v.get('h')) for v in model.vodes[:-1]]

    optim_h = pxu.Optim(lambda: optax.sgd(net5.ILR))
    optim_h.init(pxu.M_hasnot(pxc.VodeParam, frozen=True)(model))
    settle = R.make_settle(1, meta=True)
    settle(xj, model=model, optim_h=optim_h)
    after = [np.asarray(v.get('h')) for v in model.vodes[:-1]]
    return before, after


def main():
    tb, ta = torch_first_step()
    pb, pa = pcx_first_step()

    print('state check: max |h_pcx_before - h_torch_before| per layer')
    for l in range(4):
        print('  layer %d  %.3e' % (l + 1, np.abs(pb[l] - tb[l]).max()))
    print()
    print('layer   torch ||delta||   pcx ||delta||   ratio    cosine(delta)')
    for l in range(4):
        dt = (ta[l] - tb[l]).reshape(-1).astype(np.float64)
        dp = (pa[l] - pb[l]).reshape(-1).astype(np.float64)
        nt, nq = np.linalg.norm(dt), np.linalg.norm(dp)
        cos = float(dt @ dp / (nt * nq)) if nt > 0 and nq > 0 else float('nan')
        print('  %d     %13.4e   %13.4e   %7.4f   %+9.6f'
              % (l + 1, nt, nq, nq / nt if nt else float('nan'), cos))
    print('finish marker: DONE')


if __name__ == '__main__':
    main()
