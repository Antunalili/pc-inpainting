"""Second review probe: what the instruction's own numbers imply.

  1. The exact Bayes-optimal-linear predictor and its R^2.  The system is
     linear-Gaussian, so the conditional mean E[x_{t+1}|x_t] is linear and
     this is the true ceiling of the task, not just of a linear model.
  2. What happens if the hand-written gW/gV are passed to optax.adam
     verbatim, versus with the sign flipped.  The instruction calls them
     gradients; the previous probe showed they are minus the gradient.

No autograd and no jax.grad are used anywhere in this file: gradients are the
instruction's own formulas, and the only framework call is optax.adam.
"""

from __future__ import annotations

import time

import numpy as np
import optax

from _probe_seq import DECAY, LEN, N_TRAIN, SEED, generate, r2


def bayes_ceiling(A, C, x):
    """Exact E[x_{t+1}|x_t] for the linear-Gaussian system.

    s_{t+1} = A s_t + q,  q ~ N(0, 0.05^2 I)
    x_t     = C s_t + r,  r ~ N(0, 0.1^2 I)
    """
    Q = 0.05 ** 2 * np.eye(4)
    R = 0.1 ** 2 * np.eye(20)
    # stationary covariance of s
    Sig = np.eye(4)
    for _ in range(2000):
        Sig = A @ Sig @ A.T + Q
    # E[s_t | x_t] = Sig C^T (C Sig C^T + R)^-1 x_t
    K = Sig @ C.T @ np.linalg.inv(C @ Sig @ C.T + R)
    M = C @ A @ K
    xe, xne = x[N_TRAIN:LEN], x[N_TRAIN + 1:LEN + 1]
    return r2(xe @ M.T, xne), M


def train(grad_sign, epochs=2, lr=3e-3, seed=0):
    """Exactly the instruction's loop, one layer, hand-written gradients."""
    _, C, _, x = generate()
    rng = np.random.default_rng(seed)
    W = rng.normal(0, 1 / np.sqrt(20), (16, 20))
    V = rng.normal(0, 1 / np.sqrt(16), (20, 16))
    b_h = np.zeros(16)
    b_v = np.zeros(20)

    params = [W, V, b_h, b_v]
    opt = optax.adam(lr)
    state = opt.init(params)

    def hand_grads(t):
        xt, xn = x[t], x[t + 1]
        h = np.tanh(W @ xt + b_h)
        xh = V @ h + b_v
        e = xn - xh
        d = (V.T @ e) * (1 - h ** 2)
        gW = np.outer(d, xt)
        gV = np.outer(e, h)
        gb_h = d
        gb_v = e
        return (gW, gV, gb_h, gb_v), float(0.5 * (e @ e))

    losses = []
    t0 = time.perf_counter()
    for _ in range(epochs):
        for t in range(1, 4000):
            g, L = hand_grads(t)
            g = [grad_sign * gg for gg in g]
            updates, state = opt.update(g, state, params)
            params = [p + u for p, u in zip(params, updates)]
            W, V, b_h, b_v = params
            losses.append(L)
    dt = time.perf_counter() - t0

    def predict(xs):
        return np.tanh(xs @ W.T + b_h) @ V.T + b_v

    xe, xne = x[N_TRAIN:LEN], x[N_TRAIN + 1:LEN + 1]
    r2_test = r2(predict(xe), xne)
    h_te = np.tanh(xe @ W.T + b_h)
    e_te = xne - predict(xe)

    # per-dimension R^2, averaged, as the instruction asks
    pd = []
    for j in range(20):
        p, q = predict(xe)[:, j], xne[:, j]
        pd.append(1 - ((p - q) ** 2).sum() / ((q - q.mean()) ** 2).sum())

    return dict(r2=r2_test, r2_perdim=float(np.mean(pd)),
                h_std=float(h_te.std()), e_rms=float(np.sqrt((e_te ** 2).mean())),
                smaxW=float(np.linalg.norm(W, 2)), smaxV=float(np.linalg.norm(V, 2)),
                loss_first=float(np.mean(losses[:50])),
                loss_last=float(np.mean(losses[-50:])),
                elapsed=dt)


def main():
    A, C, _, x = generate()
    ceil, M = bayes_ceiling(A, C, x)
    print('Bayes-optimal linear R^2 (true ceiling) = %.4f' % ceil)
    print('rank of the true map C A C^+          = %d'
          % np.linalg.matrix_rank(C @ A @ np.linalg.pinv(C)))
    print('ratio of between-dim signal to noise   = %.3f'
          % (np.linalg.norm(C @ A @ np.linalg.pinv(C))
             / (0.1 * np.sqrt(20))))

    for name, sign in (('g as written (+e h^T)', +1.0),
                       ('g negated', -1.0)):
        r = train(sign)
        print('\n%s' % name)
        print('  loss  first50 %.4e -> last50 %.4e' %
              (r['loss_first'], r['loss_last']))
        print('  test R^2 pooled %.4f | per-dim mean %.4f'
              % (r['r2'], r['r2_perdim']))
        print('  h std %.4f | e RMS %.4f | smax W %.4f V %.4f'
              % (r['h_std'], r['e_rms'], r['smaxW'], r['smaxV']))
        print('  elapsed %.1f s' % r['elapsed'])


if __name__ == '__main__':
    main()
