"""Single-layer next-step predictor on a nonlinear synthetic sequence.

Follows the instruction literally:

    A = block_diag(R(0.3), R(0.7))          no 0.98 in front of A
    s_{t+1} = 0.98 * tanh(A @ s_t) + 0.05 * noise
    x_t     = C @ s_t + 0.1 * noise

    h(t)    = tanh(W @ x_t + b_h)           W: 16x20
    x_hat   = V @ h(t) + b_v                V: 20x16
    e(t)    = x_{t+1} - x_hat

Hand-written gradients only (no autograd, no jax.grad, no framework
backprop).  optax.adam is used for the update rule, which is an optimizer,
not a gradient engine:

    gW = -outer((V.T @ e) * (1 - h**2), x_t)
    gV = -outer(e, h)

Training loop per the instruction: t = 1 does a forward pass only,
t = 2..3999 update, i.e. 3998 updates per epoch, 2 epochs.

Run from the repository root:

    .\\.venv\\Scripts\\python.exe pcx_mre\\seq_single_layer.py
"""

from __future__ import annotations

import time

import numpy as np
import optax

TH1, TH2 = 0.3, 0.7
DECAY = 0.98
Q_STD = 0.05
R_STD = 0.1
LEN = 6000
N_TRAIN = 4000
SEED = 0
S0_STD = 0.5
LR = 3e-3
EPOCHS = 2
UNITS = 16


def rot(th):
    c, s = np.cos(th), np.sin(th)
    return np.array([[c, -s], [s, c]])


def generate(seed=SEED):
    rng = np.random.default_rng(seed)
    A = np.block([[rot(TH1), np.zeros((2, 2))],
                  [np.zeros((2, 2)), rot(TH2)]])
    C = rng.normal(0.0, 1.0, size=(20, 4))
    s = np.zeros((LEN + 1, 4))
    x = np.zeros((LEN + 1, 20))
    s[0] = rng.normal(0.0, S0_STD, 4)
    x[0] = C @ s[0] + R_STD * rng.normal(0.0, 1.0, 20)
    for t in range(1, LEN + 1):
        s[t] = DECAY * np.tanh(A @ s[t - 1]) + Q_STD * rng.normal(0.0, 1.0, 4)
        x[t] = C @ s[t] + R_STD * rng.normal(0.0, 1.0, 20)
    return A, C, s, x


def pooled_r2(pred, tgt, mean):
    ss_res = float(((pred - tgt) ** 2).sum())
    ss_tot = float(((tgt - mean) ** 2).sum())
    return 1.0 - ss_res / ss_tot


def quad_features(f):
    n = f.shape[1]
    cols = [f]
    for i in range(n):
        for j in range(i, n):
            cols.append((f[:, i] * f[:, j])[:, None])
    return np.hstack(cols)


def main():
    A, C, s, x = generate()

    # ---- data check -----------------------------------------------------
    print('x_dim                 %d' % x.shape[1])
    print('x_per_dim_std_mean    %.6f' % x.std(0).mean())
    print('x_norm_first3         %s'
          % ' '.join('%.6f' % v for v in np.linalg.norm(x[1:4], axis=1)))
    print('mean_abs_A_s          %.6f' % np.abs(s @ A.T).mean())

    # ---- training pairs, per the instruction's loop boundary ------------
    xt = x[1:N_TRAIN]          # t = 1 .. 3999  (x_t)
    xn = x[2:N_TRAIN + 1]      # x_{t+1}
    xe = x[N_TRAIN:LEN]        # test inputs
    xne = x[N_TRAIN + 1:LEN + 1]
    train_mean = xt.mean(0)

    rng = np.random.default_rng(SEED)
    W = rng.normal(0.0, 1.0 / np.sqrt(20), (UNITS, 20))
    V = rng.normal(0.0, 1.0 / np.sqrt(UNITS), (20, UNITS))
    b_h = np.zeros(UNITS)
    b_v = np.zeros(20)
    n_params = int(W.size + V.size + b_h.size + b_v.size)
    print('n_params              %d' % n_params)

    params = (W, V, b_h, b_v)
    opt = optax.adam(LR)
    state = opt.init(params)

    crash = 'no'
    t0 = time.perf_counter()
    steps = 0
    for _ in range(EPOCHS):
        for t in range(1, N_TRAIN):
            xi, xo = x[t], x[t + 1]
            h = np.tanh(W @ xi + b_h)
            e = xo - (V @ h + b_v)
            if t == 1:
                continue                      # forward only, no update
            d = (V.T @ e) * (1.0 - h ** 2)
            g = (-np.outer(d, xi),            # gW
                 -np.outer(e, h),             # gV
                 -d,                          # gb_h
                 -e)                          # gb_v
            updates, state = opt.update(g, state, params)
            params = tuple(p + u for p, u in zip(params, updates))
            W, V, b_h, b_v = params
            steps += 1
            if not np.all(np.isfinite(W)) or not np.all(np.isfinite(V)):
                crash = 'non-finite weights'
                break
        if crash != 'no':
            break
    elapsed = time.perf_counter() - t0

    # ---- test evaluation ------------------------------------------------
    h_te = np.tanh(xe @ W.T + b_h)
    pred = h_te @ V.T + b_v
    e_te = xne - pred

    B = np.linalg.solve(xt.T @ xt, xt.T @ xn)
    r2_lin = pooled_r2(xe @ B, xne, train_mean)

    Qt, Qe = quad_features(xt), quad_features(xe)
    Mq = np.linalg.lstsq(Qt, xn, rcond=None)[0]
    r2_quad = pooled_r2(Qe @ Mq, xne, train_mean)

    print('test_pooled_R2        %.6f' % pooled_r2(pred, xne, train_mean))
    print('linear_AR1_R2         %.6f' % r2_lin)
    print('quadratic_R2          %.6f' % r2_quad)
    print('h_std                 %.6f' % h_te.std())
    print('e_rms                 %.6f' % np.sqrt((e_te ** 2).mean()))
    print('crash                 %s' % crash)
    print('updates_run           %d' % steps)
    print('elapsed_s             %.2f' % elapsed)
    print('sigma_max_W           %.6f' % np.linalg.norm(W, 2))
    print('sigma_max_V           %.6f' % np.linalg.norm(V, 2))


if __name__ == '__main__':
    main()
