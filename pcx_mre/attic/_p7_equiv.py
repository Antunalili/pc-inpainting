"""Numerical equivalence check: pc_deriv_freeze (cond A) vs pc_alpha_sweep (alpha=0).

Same params, same batch, same T / eta -> compare settling output and the
three weight-gradient norms element by element.  Writes to _p7_equiv.txt
because this shell drops stdout.
"""
import numpy as np

import pc_deriv_freeze as P7
from pc_init_prev import init_params as base_init, settle as base_settle
from pc_two_layer_T import generate, pairs, N_TRAIN_TRAJ

LOG = open('_p7_equiv.txt', 'w')


def log(s):
      LOG.write(s + '\n')
      LOG.flush()


A, C, trajs = generate()
tr = trajs[:N_TRAIN_TRAJ]
xt, xne = pairs(tr)
ym = xne.mean(0)

T, eta = 5, 1e-2
seed = 0

# --- baseline objects -------------------------------------------------------
rb = np.random.default_rng(seed)
pb = base_init(rb)                     # W1,b1,W2,b2,V,bv  (normal init)
W1, b1, W2, b2, V, bv = pb

# --- p7 objects, same weights in list-of-[W,b] form --------------------------
pp = [[W1.copy(), b1.copy()], [W2.copy(), b2.copy()], [V.copy(), bv.copy()]]

idx = rb.integers(0, len(xt), 32)
X, Y = xt[idx], xne[idx] - ym

log('==== same batch, same params, T=%d eta=%.3f ====' % (T, eta))
h1b, h2b, u1b, u2b, yb = base_settle(W1, b1, W2, b2, V, bv, X, Y, T)
zb, ub, eb, _ = P7.settle(pp, X, Y, T, eta, 'A')

log('h1  max|diff| %.3e  rel %.3e'
      % (np.abs(zb[0] - h1b).max(), np.abs(zb[0] - h1b).max() / np.abs(h1b).max()))
log('h2  max|diff| %.3e  rel %.3e'
      % (np.abs(zb[1] - h2b).max(), np.abs(zb[1] - h2b).max() / np.abs(h2b).max()))
log('y   max|diff| %.3e' % np.abs(ub[2] - yb).max())

e1b, e2b, e3b = h1b - u1b, h2b - u2b, Y - yb
gbW1 = -((e1b * (1 - u1b ** 2)).T @ X) / 32
gbW2 = -((e2b * (1 - u2b ** 2)).T @ h1b) / 32
gbV = -(e3b.T @ h2b) / 32

gW, gb = P7.weight_grads(pp, zb, ub, eb, X, 'A', None)
for name, a, b in (('gW1', gbW1, gW[0]), ('gW2', gbW2, gW[1]), ('gV', gbV, gW[2])):
      log('%s  max|diff| %.3e   norm base %.6f  p7 %.6f'
            % (name, np.abs(a - b).max(), np.linalg.norm(a), np.linalg.norm(b)))

log('ratio base %.6f   p7 %.6f'
      % (np.linalg.norm(gbW1) / np.linalg.norm(gbW2),
         np.linalg.norm(gW[0]) / np.linalg.norm(gW[1])))

# ---- long-run ratio under each implementation's own RNG stream -------------
log('')
log('==== 500-step smoke, each impl with its own Adam loop ====')


def run_ratio_steps(dims, steps, lr, eta, T, mode):
      rng = np.random.default_rng(0)
      if mode == 'p7':
            pars = P7.init_params(rng, dims)
            m = [[np.zeros_like(W), np.zeros_like(b)] for W, b in pars]
            v = [[np.zeros_like(W), np.zeros_like(b)] for W, b in pars]
            n = len(xt)
            acc = []
            for it in range(1, steps + 1):
                  ii = rng.integers(0, n, 32)
                  Xa, Ya = xt[ii], xne[ii] - ym
                  z, u, e, _ = P7.settle(pars, Xa, Ya, T, eta, 'A')
                  gW, gb = P7.weight_grads(pars, z, u, e, Xa, 'A', None)
                  if it > steps // 2:
                        acc.append([float(np.linalg.norm(g)) for g in gW])
                  for l in range(len(pars)):
                        for k, g in enumerate((gW[l], gb[l])):
                              m[l][k] = 0.9 * m[l][k] + 0.1 * g
                              v[l][k] = 0.999 * v[l][k] + 0.001 * g ** 2
                              pars[l][k] = pars[l][k] - lr * (m[l][k] / (1 - 0.9 ** it)) / (
                                    np.sqrt(v[l][k] / (1 - 0.999 ** it)) + 1e-8)
            return np.array(acc).mean(0)
      pars = base_init(rng)
      m = [np.zeros_like(p) for p in pars]
      v = [np.zeros_like(p) for p in pars]
      n = len(xt)
      acc = []
      W1, b1, W2, b2, V, bv = pars
      for it in range(1, steps + 1):
            ii = rng.integers(0, n, 32)
            Xa, Ya = xt[ii], xne[ii] - ym
            h1, h2, u1, u2, y = base_settle(W1, b1, W2, b2, V, bv, Xa, Ya, T)
            e1 = h1 - u1
            e2 = h2 - u2
            e3 = Ya - y
            g = [-((e1 * (1 - u1 ** 2)).T @ Xa) / 32, -(e1 * (1 - u1 ** 2)).mean(0),
                   -((e2 * (1 - u2 ** 2)).T @ h1) / 32, -(e2 * (1 - u2 ** 2)).mean(0),
                   -(e3.T @ h2) / 32, -e3.mean(0)]
            if it > steps // 2:
                  acc.append([float(np.linalg.norm(g[0])), float(np.linalg.norm(g[2])),
                                    float(np.linalg.norm(g[4]))])
            for i in range(6):
                  m[i] = 0.9 * m[i] + 0.1 * g[i]
                  v[i] = 0.999 * v[i] + 0.001 * g[i] ** 2
                  pars[i] = pars[i] - lr * (m[i] / (1 - 0.9 ** it)) / (
                        np.sqrt(v[i] / (1 - 0.999 ** it)) + 1e-8)
            W1, b1, W2, b2, V, bv = pars
      return np.array(acc).mean(0)


dims = [20, 16, 16, 20]
for label, mode in (('baseline', 'base'), ('p7 A glorot', 'p7')):
      gn = run_ratio_steps(dims, 600, 3e-3, 1e-2, 5, mode)
      log('%s  gW1 %.3e  gW2 %.3e  gV %.3e  ratio %.4f'
            % (label, gn[0], gn[1], gn[2], gn[0] / gn[1]))

LOG.close()
