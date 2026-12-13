import json
import sys

lines = []
d = json.load(open('_p8_controls.json', encoding='utf-8'))
lines.append('admission %s' % json.dumps(d['admission'], ensure_ascii=False))
for depth in d['results']:
    for cond in d['results'][depth]:
        for eta in d['results'][depth][cond]:
            for T, cell in d['results'][depth][cond][eta].items():
                m = cell['median']
                lines.append('%-10s %s eta=%-5s T=%-3s R2 %.4f  min %.4f  '
                             'e%% %s  crashed %d/3  %.0fs'
                             % (depth, cond, eta, T, m['r2_forward'],
                                m['worst_trace'],
                                ' / '.join('%.1f' % (100 * v)
                                           for v in m['e_shares']),
                                m['n_crash'], m['elapsed']))
with open('_p8_ctrl_view.txt', 'w', encoding='utf-8') as f:
    f.write('\n'.join(lines) + '\n')
print('\n'.join(lines))
