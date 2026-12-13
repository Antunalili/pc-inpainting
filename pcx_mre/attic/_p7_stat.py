import json
import os
import time

out = ['now=%.0f' % time.time()]
for n in ('_p7_grid.json', '_p7_grid.log', '_p7_grid.err', '_prog.txt'):
    if os.path.exists(n):
        out.append('%s size=%d age=%.0fs'
                   % (n, os.path.getsize(n), time.time() - os.path.getmtime(n)))

p = '_p7_grid.json'
if os.path.exists(p):
    d = json.load(open(p))
    rows = []
    for dep in d['results']:
        for c in d['results'][dep]:
            for e in d['results'][dep][c]:
                for t in d['results'][dep][c][e]:
                    m = d['results'][dep][c][e][t]['median']
                    rows.append('%s %s eta=%s T=%s R2=%.4f ratio=%.3f/%.3f '
                                'crash=%d el=%.0fs'
                                % (dep, c, e, t, m['r2_forward'],
                                   m['ratios'][0],
                                   m['ratios'][1] if len(m['ratios']) > 1 else 0,
                                   m['n_crash'], m['elapsed']))
    out.append('cells=%d/16' % len(rows))
    out.extend(rows)

out.append(os.popen('tasklist /FI "IMAGENAME eq python.exe"').read().strip())
with open('_stat.txt', 'w', encoding='utf-8') as f:
    f.write('\n'.join(out) + '\n')
