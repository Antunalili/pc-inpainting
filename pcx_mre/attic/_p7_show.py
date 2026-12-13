"""Print a compact table from a p7 json (terminal output is unreliable)."""
import json
import sys

path = sys.argv[1] if len(sys.argv) > 1 else '_p7_ctrl.json'
out = sys.argv[2] if len(sys.argv) > 2 else '_p7_show.txt'
d = json.load(open(path))
lines = []
lines.append('init=%s etas=%s steps=%s' % (
    d['config']['init'], d['config']['etas'], d['config']['steps']))
a = d['admission']
lines.append('ADMIT p0_1=%.4f p0_2=%.4f ar1=%.4f oracle=%.4f'
             % (a['p0_1'], a['p0_2'], a['ar1'], a['oracle']))
for depth in d['results']:
    for cond in d['results'][depth]:
        for eta in d['results'][depth][cond]:
            for T in d['results'][depth][cond][eta]:
                m = d['results'][depth][cond][eta][T]['median']
                lines.append(
                    '%-7s %s eta=%-4s T=%-2s R2=%.4f ratio=%s e=%s gap=%.4f '
                    'eL=%.4f dz=%s crash=%d/3 worst=%.4f worstTr=%.4f'
                    % (depth, cond, eta, T, m['r2_forward'],
                       '/'.join('%.3f' % r for r in m['ratios']),
                       '/'.join('%.3f' % v for v in m['e_shares']),
                       m['gap'], m['eL_rms'],
                       '/'.join('%.4f' % v for v in m['dz_ratios']),
                       m['n_crash'], m['worst_r2'], m['worst_trace']))
open(out, 'w', encoding='utf-8').write('\n'.join(lines) + '\n')
print('wrote', out)
