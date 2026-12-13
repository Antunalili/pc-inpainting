"""Print the 15-cell alpha x T table from _pc_alpha_sweep.json."""
import json

d = json.load(open('_pc_alpha_sweep.json'))
lines = ['alpha | T | R2 | gW1/gW2 | e1% | gap | e_out | crash | worstR2']
for a in d['results']:
    for T in d['results'][a]:
        m = d['results'][a][T]['median']
        lines.append('%-5s | %-3s | %.4f | %.4f | %.4f | %.4f | %.4f | %d/3 | %.4f'
                     % (a, T, m['r2_forward'], m['gW1'] / m['gW2'],
                        100 * m['e1_share'], m['gap_h2'], m['e_out_rms'],
                        m['n_crash'], m['worst_r2']))
lines.append('')
lines.append('C1 = %.4f (T4 0.8265, diff %+.4f)'
             % (d['controls']['C1'], d['controls']['C1'] - 0.8265))
lines.append('C2 = %.4f (T4 0.6796, diff %+.4f)'
             % (d['controls']['C2'], d['controls']['C2'] - 0.6796))
open('_alpha_table.txt', 'w').write('\n'.join(lines) + '\n')
print('\n'.join(lines))
