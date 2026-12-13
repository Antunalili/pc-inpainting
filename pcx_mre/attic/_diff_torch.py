"""Layer-by-layer diff of the pcx reproduction against the torch reference.

Builds the same weights, feeds the same batch, settles for T steps in both
implementations and compares (a) the hidden states, (b) the PC energy, and
(c) the weight gradient.  Any mismatch shows up with a layer index.
"""
import sys
from pathlib import Path

import jax.numpy as jnp
import numpy as np
import optax
import torch

import pcx as px
import pcx.functional as pxf
import pcx.nn as pxnn
import pcx.predictive_coding as pxc
import pcx.utils as pxu

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent / 'pc5l'))

import net5 as T5  # noqa: E402
import repro_five_layer as R  # noqa: E402

T = 400
SEED = 0


class Model(R.Model):
    pass


def main():
    W0, b0 = R.torch_initial_weights(SEED)
    split = R.build_split(SEED)
    idx = R.torch_batches(SEED, 1)[0]
    xb = split['xtr'][idx]
    yb = split['ytr'][idx]

    # ---- torch reference --------------------------------------------------
    net = T5.Net5(SEED)
    for l in range(net.L):
        net.W[l] = torch.from_numpy(W0[l]).clone()
        net.b[l] = torch.from_numpy(b0[l]).clone()
    with torch.no_grad():
        s = net.infer(xb, yb, T, False)
        e_t = net.errors(s['z'])
        g_t = net.grads(xb, yb, T, False)
    z_t = [s['z'][l].numpy() for l in range(1, net.L + 1)]
    e_t_np = [float((e_t[l] ** 2).sum(1).mean()) for l in range(1, net.L + 1)]

    # ---- pcx -------------------------------------------------------------
    px.RKG.seed(SEED)
    model = R.Model()
    for l, layer in enumerate(model.layers):
        layer.nn.weight.set(jnp.asarray(W0[l]))
        layer.nn.bias.set(jnp.asarray(b0[l]))
    optim_h = pxu.Optim(lambda: optax.sgd(2.0 * R.ILR))
    settle = R.make_settle(T)

    xbj = jnp.asarray(xb.numpy())
    ybj = jnp.asarray(yb.numpy())
    R.init_step(xbj, ybj, model=model)
    optim_h.init(pxu.M_hasnot(pxc.VodeParam, frozen=True)(model))
    settle(xbj, model=model, optim_h=optim_h)

    h_p = [np.asarray(v.get('h')) for v in model.vodes]
    e_p = R.per_layer_errors(model, xbj)

    print('per-layer state diff (torch z vs pcx h)')
    for l in range(len(z_t)):
        d = np.max(np.abs(z_t[l] - h_p[l]))
        print('  layer %d  max|dz| %.3e   torch |z| %.3f  pcx |h| %.3f'
              % (l + 1, d, np.abs(z_t[l]).mean(), np.abs(h_p[l]).mean()))

    print('per-layer energy (mean over batch of sum e^2)')
    for l in range(len(e_t_np)):
        print('  layer %d  torch %.6e   pcx %.6e   ratio %.4f'
              % (l + 1, e_t_np[l], e_p[l], e_p[l] / e_t_np[l]))

    # ---- gradient --------------------------------------------------------
    with pxu.step(model, clear_params=pxc.VodeParam.Cache):
        (en, _), g = pxf.value_and_grad(
            pxu.M(pxnn.LayerParam).to([False, True]), has_aux=True
        )(R.energy)(xbj, model=model)

    print('weight gradient comparison (pcx grad vs torch grad)')
    for l, layer in enumerate(model.layers):
        gp = np.asarray(g['model'].layers[l].nn.weight.get()) / len(xb)
        gt = g_t['W%d' % (l + 1)].numpy()
        cos = float((gp * gt).sum() / (np.linalg.norm(gp) * np.linalg.norm(gt)
                                       + 1e-12))
        print('  W%d  |pcx| %.4e  |torch| %.4e  ratio %.4f  cos %.6f'
              % (l + 1, np.linalg.norm(gp), np.linalg.norm(gt),
                 np.linalg.norm(gp) / (np.linalg.norm(gt) + 1e-12), cos))
    print('energy pcx %.6e  torch %.6e'
          % (float(en), sum(e_t_np) * len(xb) * 0.5))


if __name__ == '__main__':
    main()
