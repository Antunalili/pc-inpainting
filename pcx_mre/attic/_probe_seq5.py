"""Why the nonlinearity gate fails on the instruction's data rule.

Reports:
  - mean |A s_t| per component and the vector norm, over the whole series and
    by segment, to show whether the state decays into the linear regime,
  - the stationary scale implied by s_{t+1} = 0.98 tanh(A s_t) + q,
  - the values at the fixed point.
"""

import numpy as np

from seq_single_layer import DECAY, Q_STD, generate


def main():
    A, C, s, x = generate()
    a = s @ A.T
    print('mean|A s| per-component, whole series   %.6f' % np.abs(a).mean())
    print('mean||A s||_2,          whole series   %.6f'
          % np.linalg.norm(a, axis=1).mean())
    for lo, hi in ((0, 100), (100, 500), (500, 2000), (2000, 4000),
                   (4000, 6000)):
        print('  steps %4d-%4d  std(s)=%.4f  mean||A s||=%.4f  '
              'mean|A s|=%.4f  mean|tanh(A s)|=%.4f'
              % (lo, hi, s[lo:hi].std(),
                 np.linalg.norm(a[lo:hi], axis=1).mean(),
                 np.abs(a[lo:hi]).mean(),
                 np.abs(np.tanh(a[lo:hi])).mean()))
    print('s std per dim, whole series    %s' % s.std(0).round(4))
    print('s std per dim, first 200 steps %s' % s[:200].std(0).round(4))
    print('s std per dim, last  200 steps %s' % s[-200:].std(0).round(4))
    # linearised stationary covariance: Sig = d^2 A Sig A^T + q^2 I
    d, q = DECAY, Q_STD
    print('linearised stationary std per dim  %.4f'
          % np.sqrt(q ** 2 / (1 - d ** 2)))
    print('tanh at that scale: |tanh(x)|/|x|  %.4f'
          % (np.tanh(0.5) / 0.5))


if __name__ == '__main__':
    main()
