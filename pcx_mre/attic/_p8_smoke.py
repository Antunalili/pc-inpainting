"""Short smoke test for group B: does the meta-PE loss move the forward R2?"""
import numpy as np

import pc_meta_pcn as m


def main():
    adm, xt, xne, xe, xne_test, ym = m.load_data()
    print('P0 %.6f %.6f %.6f %.6f' % (adm['p0_1'], adm['p0_2'],
                                      adm['ar1'], adm['oracle']))
    for depth in ('shallow16',):
        for eta in (0.2, 0.01):
            for T in (20,):
                ev = m.train_B(depth, eta, T, 0, xt, xne, xe, xne_test, ym,
                               steps=4000)
                print('SMOKE %s eta=%.2f T=%d  R2 %.4f  min %.4f  '
                      'e%% %s  wn %s  eL %.4f  dz %s  J %.4g  %.1fs'
                      % (depth, eta, T, ev['r2_forward'], ev['r2_min'],
                         ' '.join('%.1f' % (100 * v) for v in ev['e_shares']),
                         ' '.join('%.2f' % v for v in ev['wnorms']),
                         ev['eL_rms'],
                         ' '.join('%.3f' % v for v in ev['dz_ratios']),
                         ev['J'], ev['elapsed']), flush=True)


if __name__ == '__main__':
    main()
