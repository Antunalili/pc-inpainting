"""Review probe for the revised (nonlinear) sequence-prediction task.

Answers the questions that decide whether the instruction can distinguish
anything at all:

  1. data stats (x dim, per-dim std, ||x|| of the first 3 steps),
  2. pooled R^2 of the closed-form linear AR(1) reference,
  3. an oracle ceiling: linear readout from the *true* latent s_t, i.e. what
     is achievable if the 4-d state were known exactly,
  4. the specified 16-unit tanh net trained with the instruction's own
     hand-written gradients (no autograd anywhere),
  5. whether extra capacity changes anything, which is the only way to tell
     if the tanh nonlinearity is actually being used.

Run:
    .\\.venv\\Scripts\\python.exe pcx_mre\\_probe_seq3.py
"""

from __future__ import annotations

import time

import numpy as np
import optax

T1, T2 = 0.3, 0.7
DECAY = 0.98
LEN = 6000
N_TRAIN = 4000
SEED = 0
S0_STD = 0.5
Q_STD = 0.05
R_STD = 0.1


def rot(th):
    c, s = np.cos(th), np.sin(th)
    return np.array([[c, -s], [s, c]])


def generate(seed=SEED):
    rng = np.random.default_rng(seed)
    A = DECAY * np.block([[rot(T1), np.zeros((2, 2))],
                          [np.zeros((2, 2)), rot(T2)]])
    C = rng.normal(0.0, 1.0, size=(20, 4))
    s = np.zeros((LEN + 1, 4))
    s[0] = rng.normal(0.0, S0_STD, 4)
    for t in range(1, LEN + 1):
        s[t] = DECAY * np.tanh(A @ s[t - 1]) + Q_STD * rng.normal(0.0, 1.0, 4)
    x = s @ C.T + R_STD * rng.normal(0.0, 1.0, (LEN + 1, 20))
    return A, C, s, x


def pooled_r2(pred, tgt, mean):
    pred = np.asarray(pred, np.float64)
    tgt = np.asarray(tgt, np.float64)
    ss_res = ((pred - tgt) ** 2).sum()
    ss_tot = ((tgt - mean) ** 2).sum()
    return 1.0 - ss_res / ss_tot


def split(x):
    xt, xn = x[1:N_TRAIN], x[2:N_TRAIN + 1]      # t = 1..3998 -> x_{t+1}
    xe, xne = x[N_TRAIN:LEN], x[N_TRAIN + 1:LEN + 1]
    return xt, xn, xe, xne


def train_net(x, units=16, epochs=2, lr=3e-3, seed=0, report=False):
    """The instruction's loop: hand-written gradients, optax.adam, one layer."""
    xt, xn, xe, xne = split(x)
    mean = xt.mean(0)
    rng = np.random.default_rng(seed)
    W = rng.normal(0, 1 / np.sqrt(20), (units, 20))
    V = rng.normal(0, 1 / np.sqrt(units), (20, units))
    b_h = np.zeros(units)
    b_v = np.zeros(20)

    params = (W, V, b_h, b_v)
    opt = optax.adam(lr)
    state = opt.init(params)
    t0 = time.perf_counter()
    hist = []
    for _ in range(epochs):
        for t in range(1, N_TRAIN - 1):
            xi, xo = x[t], x[t + 1]
            h = np.tanh(W @ xi + b_h)
            e = xo - (V @ h + b_v)
            d = (V.T @ e) * (1.0 - h ** 2)
            g = (-np.outer(d, xi),      # gW
                 -np.outer(e, h),       # gV
                 -d,                    # gb_h
                 -e)                    # gb_v
            updates, state = opt.update(g, state, params)
            params = tuple(p + u for p, u in zip(params, updates))
            W, V, b_h, b_v = params
            hist.append(float(0.5 * (e @ e)))
    dt = time.perf_counter() - t0

    h_te = np.tanh(xe @ W.T + b_h)
    pred = h_te @ V.T + b_v
    e_te = xne - pred
    out = dict(
        r2=pooled_r2(pred, xne, mean),
        h_std=float(h_te.std()),
        e_rms=float(np.sqrt((e_te ** 2).mean())),
        smaxW=float(np.linalg.norm(W, 2)),
        smaxV=float(np.linalg.norm(V, 2)),
        loss_first=float(np.mean(hist[:200])),
        loss_last=float(np.mean(hist[-200:])),
        elapsed=dt,
        units=units,
        n_params=int(W.size + V.size + b_h.size + b_v.size),
    )
    if report:
        print('  net %2d units: R2 %.4f | h std %.4f | e RMS %.4f | '
              'smax %.3f/%.3f | loss %.3f -> %.4f | %.1f s'
              % (units, out['r2'], out['h_std'], out['e_rms'],
                 out['smaxW'], out['smaxV'], out['loss_first'],
                 out['loss_last'], dt))
    return out


def main():
    A, C, s, x = generate()
    xt, xn, xe, xne = split(x)
    mean = xt.mean(0)

    print('A eigenvalues |.| =', np.abs(np.linalg.eigvals(A)).round(6))
    print('s std per dim      =', s.std(0).round(3))
    print('saturation |tanh(A s)| mean =',
          float(np.abs(np.tanh(s @ A.T)).mean()).__round__(3))
    print('x shape', x.shape)
    print('x per-dim std, mean over 20 = %.4f (min %.4f max %.4f)'
          % (x.std(0).mean(), x.std(0).min(), x.std(0).max()))
    print('||x|| first 3 =', np.linalg.norm(x[1:4], axis=1).round(4))

    # --- linear AR(1), closed form, the instruction's reference line ------
    # B solves min ||X B - Y||, so the prediction is X @ B (no transpose).
    B = np.linalg.solve(xt.T @ xt, xt.T @ xn)
    r2_lin = pooled_r2(xe @ B, xne, mean)
    print('\nlinear AR(1) closed form   : pooled test R2 = %.4f' % r2_lin)

    # --- oracle: read out from the true latent state ----------------------
    # E[x_{t+1} | s_t] = C @ 0.98 * tanh(A s_t): the exact conditional mean,
    # since the state noise enters s_{t+1} and the observation noise is
    # independent of it.  This is the Bayes ceiling of the task.
    s_now = s[N_TRAIN:LEN]
    s_pred = DECAY * np.tanh(s_now @ A.T)
    r2_or = pooled_r2(s_pred @ C.T, xne, mean)
    print('oracle E[x_{t+1}|s_t]      : pooled test R2 = %.4f' % r2_or)

    # --- nonlinearity probe: is x_{t+1} nonlinear in x_t at all? ----------
    # augment x_t with all pairwise products, fit linearly; if this helps,
    # second-order structure exists and a tanh layer can in principle use it.
    def quad(f):
        n = f.shape[1]
        cols = [f]
        for i in range(n):
            for j in range(i, n):
                cols.append((f[:, i] * f[:, j])[:, None])
        return np.hstack(cols)

    Qt, Qe = quad(xt), quad(xe)
    reg = 1e-2 * np.eye(Qt.shape[1])
    Mq = np.linalg.solve(Qt.T @ Qt + reg, Qt.T @ xn)
    print('quadratic feature reg.     : pooled test R2 = %.4f'
          % pooled_r2(Qe @ Mq, xne, mean))

    print('\nthe instruction\'s network, hand-written gradients:')
    for seed in (0, 1, 2):
        train_net(x, units=16, seed=seed, report=True)

    print('\ncapacity probe (review only, not part of the instruction):')
    for units in (4, 64, 128):
        train_net(x, units=units, seed=0, report=True)


if __name__ == '__main__':
    main()
