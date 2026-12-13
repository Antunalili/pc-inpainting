import os
import json

lines_out = []
p = '_p7_grid.log'
if os.path.exists(p):
    with open(p, 'r', errors='replace') as f:
        all_lines = f.read().splitlines()
    lines_out.append('log lines=%d' % len(all_lines))
    lines_out.extend(all_lines[-14:])

p = '_p7_grid.json'
if os.path.exists(p):
    try:
        d = json.load(open(p))
        rows = []
        for dep in d['results']:
            for c in d['results'][dep]:
                for e in d['results'][dep][c]:
                    for t in d['results'][dep][c][e]:
                        m = d['results'][dep][c][e][t]['median']
                        rows.append('%s %s eta=%s T=%s R2=%.4f el=%.0fs'
                                    % (dep, c, e, t, m['r2_forward'],
                                       m['elapsed']))
        lines_out.append('cells=%d/16' % len(rows))
        lines_out.extend(rows)
    except Exception as exc:
        lines_out.append('json error %r' % (exc,))

with open('_tail.txt', 'w', encoding='utf-8') as f:
    f.write('\n'.join(lines_out) + '\n')
