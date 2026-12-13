"""Sanity check of the proposed one-layer sequence-prediction task.

Only answers three questions, no training:
  1. the data statistics the instruction asks to report (x dim, per-dim std,
     ||x|| of the first 3 steps),
  2. what R^2 a plain linear predictor x_{t+1} = M x_t can reach, i.e. the
     ceiling the 16-unit tanh net is being compared against,
  3. whether the hand-written gW/gV are gradients or their negatives.

Run:
    .\\.venv\\Scripts\\python.exe pcx_mre\\_probe_seq.py
"""

from __future__ import annotations

import numpy as np

T1, T2 = 0.3, 0.7
DECAY = 0.98
LEN = 6000
N_TRAIN = 4000
SEED = 0


def rot(th):
    c, s = np.cos(th), np.sin(th)
    return np.array([[c, -s], [s, c]])


def generate(seed=SEED):
    rng = np.random.default_rng(seed)
    A = DECAY * np.block([[rot(T1), np.zeros((2, 2))],
                          [np.zeros((2, 2)), rot(T2)]])
    C = rng.normal(0.0, 1.0, size=(20, 4))
    s = rng.normal(0.0, 0.5, size=(LEN + 1, 4))
    x = np.zeros((LEN + 1, 20))
    for t in range(LEN + 1):
        if t > 0:
            s[t] = A @ s[t - 1] + 0.05 * rng.normal(0.0, 1.0, 4)
        x[t] = C @ s[t] + 0.1 * rng.normal(0.0, 1.0, 20)
    return A, C, s, x


def r2(pred, tgt):
    pred = np.asarray(pred, np.float64).reshape(len(pred), -1)
    tgt = np.asarray(tgt, np.float64).reshape(len(tgt), -1)
    ss_res = ((pred - tgt) ** 2).sum()
    ss_tot = ((tgt - tgt.mean(0)) ** 2).sum()
    return 1.0 - ss_res / ss_tot


def main():
    A, C, s, x = generate()
    print('A eigenvalues |.| =', np.abs(np.linalg.eigvals(A)).round(6))
    print('x shape', x.shape, 'C shape', C.shape)
    print('per-dim std, mean over 20 dims = %.4f' % x.std(0).mean())
    print('per-dim std, min/max           = %.4f / %.4f'
          % (x.std(0).min(), x.std(0).max()))
    print('||x|| first 3 = %s'
          % np.linalg.norm(x[:3], axis=1).round(4))

    # lag-1 autocorrelation of x: how much of x_{t+1} is already in x_t
    xt, xn = x[:N_TRAIN], x[1:N_TRAIN + 1]
    print('linear AR(1) R^2 on train = %.4f'
          % r2(xt @ np.linalg.lstsq(xt, xn, rcond=None)[0], xn))
    xe, xne = x[N_TRAIN:LEN], x[N_TRAIN + 1:LEN + 1]
    print('linear AR(1) R^2 on test  = %.4f'
          % r2(xe @ np.linalg.lstsq(xt, xn, rcond=None)[0], xne))

    # MAC of the state: the true next x is C A C^+ x_t plus state noise
    Cp = np.linalg.pinv(C)
    M = C @ A @ Cp
    print('state-space AR(1) C A C^+ R^2 = %.4f'
          % r2(xe @ M.T, xne))

    # gradient sign check on a random point
    rng = np.random.default_rng(1)
    W = rng.normal(0, 0.33, (16, 20))
    V = rng.normal(0, 0.33, (20, 16))
    xtb, xnb = x[100], x[101]
    h = np.tanh(W @ xtb)
    xh = V @ h
    e = xnb - xh
    gW = np.outer((V.T @ e) * (1 - h ** 2), xtb)
    gV = np.outer(e, h)

    # numerical gradient of 0.5*||e||^2 with respect to V and W
    def loss(W_, V_):
        return 0.5 * np.sum((xnb - V_ @ np.tanh(W_ @ xtb)) ** 2)

    eps = 1e-6
    num_gV = np.zeros_like(V)
    for i in range(V.shape[0]):
        for j in range(V.shape[1]):
            Vp, Vm = V.copy(), V.copy()
            Vp[i, j] += eps
            Vm[i, j] -= eps
            num_gV[i, j] = (loss(W, Vp) - loss(W, Vm)) / (2 * eps)
    num_gW = np.zeros_like(W)
    for i in range(W.shape[0]):
        for j in range(W.shape[1]):
            Wp, Wm = W.copy(), W.copy()
            Wp[i, j] += eps
            Wm[i, j] -= eps
            num_gW[i, j] = (loss(Wp, V) - loss(Wm, V)) / (2 * eps)

    def cos(a, b):
        a, b = a.ravel(), b.ravel()
        return float(a @ b / (np.linalg.norm(a) * np.linalg.norm(b)))

    print('cos(hand gV, -dL/dV) = %+.4f' % cos(gV, -num_gV))
    print('cos(hand gW, -dL/dW) = %+.4f' % cos(gW, -num_gW))
    print('cos(hand gV, dL/dV)  = %+.4f' % cos(gV, num_gV))
    print('cos(hand gW, dL/dW)  = %+.4f' % cos(gW, num_gW))


if __name__ == '__main__':
    main()
