"""Compare gW1/gW2 between baseline (pc_alpha_sweep) and pc_deriv_freeze."""
import json
import numpy as np
import pc_deriv_freeze as P
from pc_two_layer_T import N_TRAIN_TRAJ, generate, pairs

d = json.load(open('_pc_alpha_sweep.json'))
runs = d['results']['0.0']['5']['runs']
print('baseline alpha=0 T=5 gW1/gW2 per seed:')
for r in runs:
    print('  seed %d gW1=%.6f gW2=%.6f ratio=%.6f'
          % (r['seed'], r['gW1'], r['gW2'], r['gW1'] / r['gW2']))
print('  median gW1=%.6f gW2=%.6f ratio_of_med=%.6f'
      % (np.median([r['gW1'] for r in runs]),
         np.median([r['gW2'] for r in runs]),
         np.median([r['gW1'] for r in runs]) /
         np.median([r['gW2'] for r in runs])))

A, C, trajs = generate()
tr, te = trajs[:N_TRAIN_TRAJ], trajs[N_TRAIN_TRAJ:]
xt, xne = pairs(tr)
xe, xne_test = pairs(te)
ym = xne.mean(0)

print()
print('pc_deriv_freeze, shallow A eta=0.01 T=5, 3 seeds:')
for sd in (0, 1, 2):
    ev = P.train_one('shallow', 'A', 0.01, 5, sd, xt, xne, xe, xne_test, ym,
                     log=lambda *a: None)
    print('  seed %d R2=%.6f gW1=%.6f gW2=%.6f ratio=%.6f e_shares=%s'
          % (sd, ev['r2_forward'], ev['gnorms'][0], ev['gnorms'][1],
             ev['ratios'][0],
             '/'.join('%.4f' % v for v in ev['e_shares'])))
