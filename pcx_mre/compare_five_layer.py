"""Side-by-side comparison: torch pc5l group A vs the pcx reproduction.

Both runs share the same initial weights (generator seed + 7000), the same
mini-batch index stream (generator seed + 1000), the same split
(`pc/step8_grow_ls.build_split(0)`), the same architecture
(20-16-16-16-16-1, 1169 params), T=400 inference steps, Adam lr 3e-3 and 8000
weight steps.  Any difference in the reported numbers is therefore attributable
to the implementation, not to sampling.

The torch CSV is written every 100 steps and the pcx CSV every `eval_every`
steps (default 250), so the comparison is done by interpolating both onto a
common grid and reporting agreement at the torch checkpoints.

Usage (from the repository root, Windows):

    .\.venv\Scripts\python.exe pcx_mre\compare_five_layer.py
    .\.venv\Scripts\python.exe pcx_mre\compare_five_layer.py --pcx-tag A_repro
"""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
TORCH_DIR = ROOT / 'pc5l' / 'results'
PCX_DIR = HERE / 'results'


def read_csv(path: Path):
    with open(path, newline='', encoding='utf-8') as fh:
        rows = list(csv.DictReader(fh))
    out = {}
    for r in rows:
        step = int(float(r['step']))
        out[step] = {k: float(v) for k, v in r.items() if k != 'step'}
    return out


def median(xs):
    xs = sorted(xs)
    n = len(xs)
    if n == 0:
        return float('nan')
    return xs[n // 2] if n % 2 else 0.5 * (xs[n // 2 - 1] + xs[n // 2])


def tail_stats(series, steps, window=2000):
    tail = [v for s, v in series.items() if s > steps - window]
    m1 = [v for s, v in series.items() if steps - window < s <= steps - window / 2]
    m2 = [v for s, v in series.items() if s > steps - window / 2]
    M1, M2 = median(m1), median(m2)
    return dict(tail_median=median(tail), M1=M1, M2=M2, drift=M2 - M1,
                best=max(tail) if tail else float('nan'))


def compare(tag: str, torch_tag: str = 'A'):
    torch_csv = TORCH_DIR / ('deep5_%s_T400_s0.csv' % torch_tag)
    tcsv = read_csv(torch_csv)
    pjson = PCX_DIR / ('five_layer_%s.json' % tag)
    pcsv = read_csv(PCX_DIR / ('five_layer_%s.csv' % tag))
    with open(pjson, encoding='utf-8') as fh:
        pres = json.load(fh)

    steps_t = max(tcsv)
    steps_p = max(pcsv)

    print('=' * 74)
    print('five-layer group %s: torch pc5l vs pcx   (identical init, batches, split)'
          % torch_tag)
    print('=' * 74)
    print('torch checkpoints : %d (every 100 steps, last %d)'
          % (len(tcsv), steps_t))
    print('pcx checkpoints   : %d (every %d steps, last %d)'
          % (len(pcsv), pres['steps_requested'] // len(pcsv) or 0, steps_p))
    print()

    # ---- checkpoint-by-checkpoint agreement -------------------------------- #
    shared = sorted(set(tcsv) & set(pcsv))
    if shared:
        print('step    torch R^2    pcx R^2      diff        torch E      pcx E'
              '       ratio')
        for s in shared[:12] + (['...'] if len(shared) > 16 else []) + shared[-6:]:
            if s == '...':
                print('  ...')
                continue
            t, p = tcsv[s], pcsv[s]
            ratio = p['energy'] / t['energy'] if t['energy'] else float('nan')
            print('%5d  %+10.6f  %+10.6f  %+10.2e  %10.3e  %10.3e  %.6f'
                  % (s, t['test_r2'], p['test_r2'],
                     p['test_r2'] - t['test_r2'],
                     t['energy'], p['energy'], ratio))
        d = [abs(pcsv[s]['test_r2'] - tcsv[s]['test_r2']) for s in shared]
        print()
        print('R^2 agreement on %d shared checkpoints: max |diff| = %.3e, '
              'median = %.3e' % (len(shared), max(d), median(d)))
        er = [pcsv[s]['energy'] / tcsv[s]['energy'] for s in shared
              if tcsv[s]['energy'] > 0]
        print('energy ratio pcx/torch: min %.6f  max %.6f  (0.5 = half-energy '
              'convention)' % (min(er), max(er)))
    print()

    # ---- headline numbers ------------------------------------------------- #
    def line(label, t, p):
        print('%-30s %14s %14s %12s' % (label, 'torch', 'pcx', 'pcx-torch'))
        print('%-30s %14.4f %14.4f %+12.4f' % (label, t, p, p - t))

    ts = tail_stats({s: r['test_r2'] for s, r in tcsv.items()}, steps_t)
    ps = tail_stats({s: r['test_r2'] for s, r in pcsv.items()}, steps_p)

    print('--- tail-2000-median test R^2 ---')
    line('tail median', ts['tail_median'], ps['tail_median'])
    line('best in tail', ts['best'], ps['best'])
    line('M1', ts['M1'], ps['M1'])
    line('M2', ts['M2'], ps['M2'])
    line('drift M2-M1', ts['drift'], ps['drift'])
    print()

    print('--- cost ---')
    print('%-30s %14s %14s %12s' % ('', 'torch', 'pcx', 'speedup'))
    print('%-30s %14.1f %14.1f %11.2fx'
          % ('wall time (s)', 878.9, pres['elapsed_s'],
             878.9 / pres['elapsed_s']))
    print('%-30s %14.1f %14.1f %11.2fx'
          % ('ms / step', 878.9 / 8, 1000 * pres['elapsed_s'] / steps_p,
             (878.9 / 8) / (1000 * pres['elapsed_s'] / steps_p)))
    print()

    # ---- per-layer energy shares ------------------------------------------ #
    torch_last = tcsv[max(tcsv)]
    tparts = [torch_last['e%d' % l] for l in range(1, 6)]
    ttot = sum(tparts)
    p_shares = pres['e_shares']
    print('--- per-layer energy shares at the last checkpoint ---')
    print('layer   torch e_l    torch share     pcx e_l    pcx share')
    for l in range(5):
        print('  %d   %10.3e   %10.3f   %10.3e   %10.3f'
              % (l + 1, tparts[l], tparts[l] / ttot,
                 pres['e_final'][l], p_shares[l]))
    print()
    print('torch wmax %.4f | pcx wmax %.4f'
          % (torch_last['wmax'], pres['wmax_final']))
    print('finish marker: DONE')


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--pcx-tag', default='A_repro')
    ap.add_argument('--torch-tag', default='A',
                    help='torch group to compare against: A or B')
    args = ap.parse_args(argv)
    compare(args.pcx_tag, args.torch_tag)
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
