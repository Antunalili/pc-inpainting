"""Sweep decay x noise and report the two nonlinearity diagnostics.

Data rule is the instruction's, unchanged apart from the two swept constants:

    A = block_diag(R(0.3), R(0.7))            pure rotation, no 0.98 in front
    s_{t+1} = decay * tanh(A @ s_t) + noise * N(0, 1)
    x_t     = C @ s_t + 0.1 * N(0, 1)

Everything else is held fixed at the established values (seed 0, 6000 steps,
s_0 ~ N(0, 0.5^2), C drawn first from the seeded generator).

For each (decay, noise) it reports, with no training:

    mean(|A s_t|)                              nonlinearity activation
    compression = mean(|tanh(A s_t)|) / mean(|A s_t|)

Selection rule from the instruction: keep mean(|A s|) in [0.8, 1.5], then take
the lowest compression.

Run:
    .\\.venv\\Scripts\\python.exe pcx_mre\\_sweep_decay_noise.py
"""

from __future__ import annotations

import numpy as np

TH1, TH2 = 0.3, 0.7
R_STD = 0.1
LEN = 6000
SEED = 0
S0_STD = 0.5

DECAYS = (0.98, 0.99, 0.995, 0.998)
NOISES = (0.05, 0.10, 0.15, 0.20)


def rot(th):
    c, s = np.cos(th), np.sin(th)
    return np.array([[c, -s], [s, c]])


def generate(decay, q_std, seed=SEED):
    rng = np.random.default_rng(seed)
    A = np.block([[rot(TH1), np.zeros((2, 2))],
                  [np.zeros((2, 2)), rot(TH2)]])
    C = rng.normal(0.0, 1.0, size=(20, 4))
    s = np.zeros((LEN + 1, 4))
    s[0] = rng.normal(0.0, S0_STD, 4)
    for t in range(1, LEN + 1):
        s[t] = decay * np.tanh(A @ s[t - 1]) + q_std * rng.normal(0.0, 1.0, 4)
    return A, C, s


def main():
    rows = []
    print('%6s %6s  %10s %12s  %10s %12s'
          % ('decay', 'noise', 'mean|As|', 'compression',
             'stat|As|', 'stat comp'))
    for decay in DECAYS:
        for q in NOISES:
            A, C, s = generate(decay, q)
            a = s @ A.T                              # A s_t, per component
            aa = np.abs(a)
            mean_a = float(aa.mean())
            comp = float(np.abs(np.tanh(a)).mean() / mean_a)
            # stationary half, to show how much the mean is burn-in contaminated
            aa2 = aa[LEN // 2:]
            comp2 = float(np.abs(np.tanh(a[LEN // 2:])).mean() / aa2.mean())
            ok = 0.8 <= mean_a <= 1.5
            rows.append(dict(decay=decay, noise=q, mean_a=mean_a, comp=comp,
                             stat_a=float(aa2.mean()), stat_comp=comp2,
                             ok=ok))
            print('%6.3f %6.2f  %10.4f %12.4f  %10.4f %12.4f%s'
                  % (decay, q, mean_a, comp, aa2.mean(), comp2,
                     '   <= in range' if ok else ''))

    cand = [r for r in rows if r['ok']]
    print('\ncandidates with mean|A s| in [0.8, 1.5]: %d' % len(cand))
    if cand:
        best = min(cand, key=lambda r: r['comp'])
        print('lowest compression -> decay %s  noise %s  '
              '(mean|As| %.4f, compression %.4f)'
              % (best['decay'], best['noise'], best['mean_a'], best['comp']))
        for r in sorted(cand, key=lambda r: r['comp']):
            print('   decay %.3f noise %.2f  mean %.4f  comp %.4f'
                  % (r['decay'], r['noise'], r['mean_a'], r['comp']))
    else:
        # closest to the window, so the next move is a bounded change
        best = min(rows, key=lambda r: min(abs(r['mean_a'] - 0.8),
                                           abs(r['mean_a'] - 1.5)))
        print('none in range. closest: decay %s noise %s  mean|As| %.4f'
              % (best['decay'], best['noise'], best['mean_a']))


if __name__ == '__main__':
    main()
