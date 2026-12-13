"""Render the P7 report tables from _p7_grid.json.  Numbers only."""
import json
import sys
import traceback


def build(d):
    cfg = d['config']
    ad = d['admission']
    out = []
    w = out.append

    w('# P7 - frozen activation derivative')
    w('')
    w('## 0 - admission')
    w('')
    w('| item | value | window | verdict |')
    w('|---|---|---|---|')
    w('| mean abs(A s_t) | %.6f | [0.8, 1.5] | %s |'
      % (ad['p0_1'], 'PASS' if 0.8 <= ad['p0_1'] <= 1.5 else 'FAIL'))
    w('| compression | %.6f | < 0.70 | %s |'
      % (ad['p0_2'], 'PASS' if ad['p0_2'] < 0.70 else 'FAIL'))
    w('| AR(1) test R2 | %.6f | - | - |' % ad['ar1'])
    w('| oracle test R2 | %.6f | - | - |' % ad['oracle'])
    w('')
    w('## 1 - config')
    w('')
    w('    steps %d   lr %g   eta_scale %g   init %s   batch %d'
      % (cfg['steps'], cfg['lr'], cfg['eta_scale'], cfg['init'],
         cfg['batch']))
    w('    dims shallow %s   deep %s'
      % (cfg['dims']['shallow'], cfg['dims']['deep']))
    w('    grad window %s   seeds %s' % (cfg['grad_window'], cfg['seeds']))
    w('')

    head = ('| cond | eta | T | R2 | grad ratio | e% | gap | eL rms | '
            '|dz|/|z| | crash |')

    def pct(v):
        return ' '.join('%.1f' % (100 * x) for x in v)

    for depth in ('shallow', 'deep'):
        if depth not in d['results']:
            continue
        n_lay = 2 if depth == 'shallow' else 4
        sec = 2 if depth == 'shallow' else 3
        w('## %d - %s %s' % (sec, depth, cfg['dims'][depth]))
        w('')
        w(head)
        w('|---|---|---|---|---|---|---|---|---|---|')
        for cond in ('A', 'B'):
            if cond not in d['results'][depth]:
                continue
            for eta in sorted(d['results'][depth][cond], key=float):
                for T in sorted(d['results'][depth][cond][eta], key=int):
                    m = d['results'][depth][cond][eta][T]['median']
                    ratio = ' / '.join('%.3f' % m['ratios'][i]
                                       for i in range(n_lay - 1))
                    dz = ' / '.join('%.4f' % x for x in m['dz_ratios'])
                    w('| %s | %s | %s | %.4f | %s | %s | %.4f | %.4f | %s '
                      '| %d/3 |'
                      % (cond, eta, T, m['r2_forward'], ratio, pct(m['e_shares']),
                         m['gap'], m['eL_rms'], dz, m['n_crash']))
        w('')
        w('per-seed R2 / first ratio:')
        w('')
        for cond in ('A', 'B'):
            if cond not in d['results'][depth]:
                continue
            for eta in sorted(d['results'][depth][cond], key=float):
                for T in sorted(d['results'][depth][cond][eta], key=int):
                    cell = d['results'][depth][cond][eta][T]
                    s = ', '.join(
                        's%d %.4f / %.3f' % (r['seed'], r['r2_forward'],
                                             r['ratios'][0])
                        for r in cell['runs'])
                    w('- %s eta=%s T=%s : %s | worst trace %.4f'
                      % (cond, eta, T, s, cell['median']['worst_trace']))
        w('')

    w('## 4 - controls')
    w('')
    w('| control | measured | expected | delta | verdict |')
    w('|---|---|---|---|---|')
    ctrl = d['results'].get('shallow', {}).get('A', {}).get('0.01', {})
    if '5' in ctrl:
        m = ctrl['5']['median']
        w('| C1 shallow A eta=0.01 T=5 R2 | %.4f | 0.8265 | %+.4f | %s |'
          % (m['r2_forward'], m['r2_forward'] - 0.8265,
             'PASS' if abs(m['r2_forward'] - 0.8265) < 0.02 else 'FAIL'))
        w('| C3 shallow A eta=0.01 T=5 ratio | %.4f | 0.136 | %+.4f | %s |'
          % (m['ratios'][0], m['ratios'][0] - 0.136,
             'PASS' if abs(m['ratios'][0] - 0.136) <= 0.136 * 0.05 else 'FAIL'))
    if '20' in ctrl:
        m = ctrl['20']['median']
        w('| C2 shallow A eta=0.01 T=20 R2 | %.4f | 0.7009 | %+.4f | %s |'
          % (m['r2_forward'], m['r2_forward'] - 0.7009,
             'PASS' if abs(m['r2_forward'] - 0.7009) < 0.03 else 'FAIL'))
    w('')
    return '\n'.join(out) + '\n'


def main():
    path = sys.argv[1] if len(sys.argv) > 1 else '_p7_grid.json'
    try:
        with open(path) as f:
            d = json.load(f)
        txt = build(d)
        with open('REPORT_p7_deriv_freeze.md', 'w', encoding='utf-8') as f:
            f.write(txt)
        with open('_p7_table_ok.txt', 'w', encoding='utf-8') as f:
            f.write('ok bytes=%d\n' % len(txt))
    except Exception:
        with open('_p7_table_err.txt', 'w', encoding='utf-8') as f:
            f.write(traceback.format_exc())


if __name__ == '__main__':
    main()
