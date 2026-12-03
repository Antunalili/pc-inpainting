"""Bayes-optimal test R^2 vs observation noise sigma.

Shows whether the required gate (test R^2 >= 0.90) is attainable at all.
The data is y=f(z[0:5]); x only gives noisy views of z, so even the optimal
predictor E[y|x] has irreducible error. This prints that ceiling per sigma.
"""

import reg_pc_sweep as R


def main():
    R.log('=== Bayes-optimal test R^2 vs sigma ===')
    for s in [0.5, 0.4, 0.35, 0.3, 0.25, 0.2, 0.15, 0.1, 0.05]:
        R.SIGMA = s
        data = R.build_data()
        b = data['bayes_test_r2']
        R.log(f'  sigma={s:4.2f}  Bayes test R^2 = {b:.4f}  '
              f'{"gate 0.90 attainable" if b >= 0.90 else "gate 0.90 IMPOSSIBLE"}')
    R.log('[done]')


if __name__ == '__main__':
    main()
