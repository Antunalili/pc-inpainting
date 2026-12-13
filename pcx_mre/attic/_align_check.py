"""Quantify how well a pcx run tracks its torch reference, at shared steps.

Used to produce the tables in REPORT_pcx_vs_torch.md. It reads the torch CSV
(every 100 steps) and the pcx CSV (every --eval-every steps, default 250) and
reports agreement only at steps both runs actually logged.

    .\\.venv\\Scripts\\python.exe pcx_mre\\_align_check.py --group A
    .\\.venv\\Scripts\\python.exe pcx_mre\\_align_check.py --group B

For group B the torch CSV is written every 100 steps as well, so the pcx
checkpoints at 500/1000/... are shared and 250/750/... are not; the script
prints both the shared-step agreement and, separately, the M1/M2 check
evaluated on the torch grid nearest to each pcx checkpoint, which is the
comparison that matters for the convergence claim.
"""

from __future__ import annotations

import argparse
import csv
import random
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
TORCH = ROOT / 'pc5l' / 'results'
PCX = HERE / 'results'


def read_csv(path: Path) -> dict[int, dict[str, float]]:
    with open(path, newline='', encoding='utf-8') as fh:
        out = {}
        for r in csv.DictReader(fh):
            out[int(float(r['step']))] = {
                k: float(v) for k, v in r.items() if k != 'step'
            }
    return out


def median(xs):
    xs = sorted(xs)
    n = len(xs)
    if n == 0:
        return float('nan')
    return xs[n // 2] if n % 2 else 0.5 * (xs[n // 2 - 1] + xs[n // 2])


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--group', default='A', choices=['A', 'B'])
    ap.add_argument('--pcx-tag', default=None,
                    help='defaults to <group>_repro')
    ap.add_argument('--steps', type=int, default=8000)
    args = ap.parse_args(argv)

    tag = args.pcx_tag or ('%s_repro' % args.group)
    tcsv = read_csv(TORCH / ('deep5_%s_T400_s0.csv' % args.group))
    pcsv = read_csv(PCX / ('five_layer_%s.csv' % tag))

    print('group %s: torch deep5_%s_T400_s0 vs pcx five_layer_%s'
          % (args.group, args.group, tag))
    print('torch checkpoints %d | pcx checkpoints %d'
          % (len(tcsv), len(pcsv)))
    print()

    shared = sorted(set(tcsv) & set(pcsv))
    print('--- agreement at shared checkpoints (%d) ---' % len(shared))
    print('step    torch R^2    pcx R^2       diff       energy ratio')
    for s in shared:
        ratio = (pcsv[s]['energy'] / tcsv[s]['energy']
                 if tcsv[s]['energy'] else float('nan'))
        print('%5d  %+11.6f  %+11.6f  %+10.2e  %9.6f'
              % (s, tcsv[s]['test_r2'], pcsv[s]['test_r2'],
                 pcsv[s]['test_r2'] - tcsv[s]['test_r2'], ratio))
    if shared:
        d = [abs(pcsv[s]['test_r2'] - tcsv[s]['test_r2']) for s in shared]
        print('max |diff| %.3e   median %.3e' % (max(d), median(d)))
    print()

    lo, hi = args.steps - 2000, args.steps
    mid = args.steps - 1000
    tv = {s: r['test_r2'] for s, r in tcsv.items()}
    pv = {s: r['test_r2'] for s, r in pcsv.items()}
    print('--- M1/M2 (each window %d points) ---' % (len(pcsv) // 8))
    for name, series in (('torch', tv), ('pcx', pv)):
        m1 = [v for s, v in series.items() if mid - 1000 < s <= mid]
        m2 = [v for s, v in series.items() if mid < s <= hi]
        print('%-6s M1 %+.4f  M2 %+.4f  drift %+.4f  (n=%d/%d)'
              % (name, median(m1), median(m2),
                 median(m2) - median(m1), len(m1), len(m2)))
    print()

    avail = sorted(tv)
    if avail:
        def nearest(s):
            return min(avail, key=lambda a: abs(a - s))

        pcx_steps = [s for s in sorted(pv) if s > mid - 1000]
        m1 = [tv[nearest(s)] for s in pcx_steps if s <= mid]
        m2 = [tv[nearest(s)] for s in pcx_steps if s > mid]
        print('--- torch evaluated on the pcx checkpoint grid ---')
        print('torch   M1 %+.4f  M2 %+.4f  drift %+.4f  (n=%d/%d)'
              % (median(m1), median(m2), median(m2) - median(m1),
                 len(m1), len(m2)))
        vals = [v for s, v in tv.items() if s > lo]
        if len(vals) >= 8:
            random.seed(0)
            drifts = []
            for _ in range(4000):
                w = random.sample(vals, 8)
                drifts.append(median(w[4:]) - median(w[:4]))
            drifts.sort()
            print('window-pair sampling noise on the torch tail '
                  '(n=%d, range %.3f..%.3f):' % (len(vals), min(vals), max(vals)))
            print('  median %+.3f   p5 %+.3f   p95 %+.3f'
                  % (median(drifts), drifts[200], drifts[3800]))
    print('finish marker: DONE')
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
