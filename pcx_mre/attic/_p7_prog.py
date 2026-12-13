import json
import os

p = '_p7_grid2.json'
rows = []
if os.path.exists(p):
    d = json.load(open(p))
    for dep in d['results']:
        for c in d['results'][dep]:
            for e in d['results'][dep][c]:
                for t in d['results'][dep][c][e]:
                    m = d['results'][dep][c][e][t]['median']
                    rows.append('%s %s eta=%s T=%s R2=%.4f ratio=%.3f crash=%d'
                                % (dep, c, e, t, m['r2_forward'],
                                   m['ratios'][0], m['n_crash']))
    head = 'cells=%d/16  mtime=%s' % (len(rows), os.path.getmtime(p))
else:
    head = 'no json yet'
with open('_prog.txt', 'w', encoding='utf-8') as f:
    f.write(head + '\n' + '\n'.join(rows) + '\n')
