"""Why no (decay, noise) reaches mean|A s| >= 0.8, and what gain would.

The recursion s_{t+1} = decay * tanh(A s_t) + noise is *contractive* once the
state is large: for a 2-d block of magnitude R at angle phi, the rotated
components are R cos phi and R sin phi, and componentwise tanh maps them to at
most (+-1, +-1), so ||tanh(A s)|| <= sqrt(2) while ||s|| = R.  Combined with
the noise floor this pins the state to |A s| ~ 0.3 for every (decay, noise) in
the sweep.

This file (a) traces ||s|| to show the fixed point, (b) measures the sweep
window as a function of an input gain k in A = k * block_diag(R), which is the
smallest change that moves the operating point without touching the data rule.
"""

import numpy as np

from _sweep_decay_noise import DECAYS, LEN, NOISES, S0_STD, SEED, generate, rot

TH1, TH2 = 0.3, 0.7


def trace(decay, q, k=1.0):
    rng = np.random.default_rng(SEED)
    A = k * np.block([[rot(TH1), np.zeros((2, 2))],
                      [np.zeros((2, 2)), rot(TH2)]])
    rng.normal(0.0, 1.0, size=(20, 4))          # C, same draw order
    s = np.zeros((LEN + 1, 4))
    s[0] = rng.normal(0.0, S0_STD, 4)
    for t in range(1, LEN + 1):
        s[t] = decay * np.tanh(A @ s[t - 1]) + q * rng.normal(0.0, 1.0, 4)
    a = s @ A.T
    return (np.linalg.norm(s, axis=1), np.abs(a).mean(),
            np.abs(np.tanh(a)).mean() / np.abs(a).mean())


def main():
    print('trace of ||s||, decay 0.998 noise 0.20:')
    r, ma, comp = trace(0.998, 0.20)
    for t in (0, 10, 50, 100, 200, 500, 1000, 2000, 4000, 6000):
        print('  t=%5d  ||s||=%.4f' % (t, r[t]))
    print('  mean|A s|=%.4f  compression=%.4f' % (ma, comp))

    print('\ngain k on A, decay 0.998 noise 0.20:')
    for k in (1.0, 1.5, 2.0, 2.5, 3.0, 4.0):
        r, ma, comp = trace(0.998, 0.20, k=k)
        flag = '  <= in [0.8,1.5]' if 0.8 <= ma <= 1.5 else ''
        print('  k=%.1f  mean|A s|=%.4f  compression=%.4f  ||s||end=%.3f%s'
              % (k, ma, comp, r[-1], flag))

    print('\nfull k x (decay, noise) window check at k=2.5:')
    for d in DECAYS:
        for q in NOISES:
            r, ma, comp = trace(d, q, k=2.5)
            if 0.8 <= ma <= 1.5:
                print('  decay %.3f noise %.2f  mean %.4f  comp %.4f'
                      % (d, q, ma, comp))


if __name__ == '__main__':
    main()
