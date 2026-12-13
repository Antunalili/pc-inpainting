"""Merge the P8 shard jsons and emit the report tables (P8-1 .. P8-7)."""
import glob
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
ORDER = ('shallow16', 'deep16', 'shallow64', 'deep64')
ETAS = ('0.01', '0.20')


def load(pattern):
    cells = {}
    for p in sorted(glob.glob(os.path.join(HERE, pattern))):
        with open(p, encoding='utf-8') as f:
            d = json.load(f)
        for depth, byc in d.get('results', {}).items():
            for cond, bye in byc.items():
                for eta, byt in bye.items():
                    for T, cell in byt.items():
                        cells[(depth, cond, eta, T)] = cell
    return cells


def fmt_shares(v):
    return ' / '.join('%.1f' % (100 * x) for x in v)


def table(cells, title):
    out = []
    out.append('### ' + title)
    out.append('')
    out.append('| depth | cond | eta | R2 | min trace | e% (e2..eL) | '
               'eL fwd rms | |dz|/|z| | J | wnorms | crash |')
    out.append('|---|---|---|---|---|---|---|---|---|---|---|')
    for depth in ORDER:
        for cond in ('A', 'B'):
            for eta in ETAS:
                cell = cells.get((depth, cond, eta, '20'))
                if cell is None:
                    out.append('| %s | %s | %s | - | - | - | - | - | - | '
                               '- | - |' % (depth, cond, eta))
                    continue
                m = cell['median']
                wn = m.get('wnorms', [])
                out.append('| %s | %s | %s | %.4f | %.4f | %s | %.4f | %s '
                           '| %s | %s | %d/%d |'
                           % (depth, cond, eta, m['r2_forward'],
                              m.get('worst_trace', float('nan')),
                              fmt_shares(m['e_shares']),
                              m.get('eL_fwd_rms', float('nan')),
                              ' / '.join('%.4f' % v
                                         for v in m.get('dz_ratios', [])),
                              ('%.3g' % m['J']) if 'J' in m else '-',
                              ' / '.join('%.2f' % v for v in wn),
                              m.get('n_crash', 0), len(cell['runs'])))
    out.append('')
    return out


def per_seed(cells, title):
    out = ['### ' + title, '']
    out.append('| depth | cond | eta | seed | R2 | min | eL fwd rms |')
    out.append('|---|---|---|---|---|---|---|')
    for depth in ORDER:
        for cond in ('A', 'B'):
            for eta in ETAS:
                cell = cells.get((depth, cond, eta, '20'))
                if cell is None:
                    continue
                for r in cell['runs']:
                    out.append('| %s | %s | %s | %d | %.4f | %.4f | %.4f |'
                               % (depth, cond, eta, r['seed'],
                                  r['r2_forward'], r['r2_min'],
                                  r.get('eL_fwd_rms', float('nan'))))
    out.append('')
    return out


def main():
    pats = sys.argv[1:] or ['_p8_grid_fix_*.json']
    cells = {}
    for p in pats:
        cells.update(load(p))
    print('cells %d' % len(cells))
    lines = []
    lines += table(cells, 'P8-1/2/3/4/5/6/7  median of 3 seeds, T=20')
    lines += per_seed(cells, 'per seed')
    txt = '\n'.join(lines)
    with open(os.path.join(HERE, '_p8_tables.md'), 'w', encoding='utf-8') as f:
        f.write(txt + '\n')
    print(txt)


if __name__ == '__main__':
    main()
