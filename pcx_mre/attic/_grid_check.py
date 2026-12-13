"""Check whether the group-A tail-median gap is real or a sampling-grid artifact.

`compare_five_layer.py` reports a tail-2000 median for torch (20 checkpoints,
every 100 steps) and for pcx (8 checkpoints, every 250 steps).  The test R^2
curve oscillates between ~0.36 and ~0.73 every few hundred steps, so the median
is very sensitive to which checkpoints land in the window.  This script
recomputes both series on the checkpoints the two runs actually share
(multiples of 500) to separate "implementation difference" from "different
sampling".
"""

from __future__ import annotations

import csv
from pathlib import Path


HERE = Path(__file__).resolve().parent
ROOT = HERE.parent


def read_csv(path):
    with open(path, newline='', encoding='utf-8') as fh:
        rows = list(csv.DictReader(fh))
    return {int(float(r['step'])): {k: float(v) for k, v in r.items()
                                    if k != 'step'} for r in rows}


def median(xs):
    xs = sorted(xs)
    n = len(xs)
    if n == 0:
        return float('nan')
    return xs[n // 2] if n % 2 else 0.5 * (xs[n // 2 - 1] + xs[n // 2])


def stats(series, steps, window=2000):
    tail = [v for s, v in series.items() if s > steps - window]
    m1 = [v for s, v in series.items() if steps - window < s <= steps - window / 2]
    m2 = [v for s, v in series.items() if s > steps - window / 2]
    return dict(n=len(tail), tail=median(tail), M1=median(m1), M2=median(m2),
                drift=median(m2) - median(m1))


def main():
    torch = read_csv(ROOT / 'pc5l' / 'results' / 'deep5_A_T400_s0.csv')
    pcx = read_csv(HERE / 'results' / 'five_layer_A_repro.csv')
    ts = {s: r['test_r2'] for s, r in torch.items()}
    ps = {s: r['test_r2'] for s, r in pcx.items()}

    shared = sorted(set(ts) & set(ps))
    ts_shared = {s: ts[s] for s in shared}
    ps_shared = {s: ps[s] for s in shared}

    print('tail-2000 test R^2, identical series vs identical checkpoint grid')
    print('%-44s %5s %10s %10s %10s' % ('series / checkpoints', 'n',
                                        'tail med', 'M1', 'M2'))
    for label, series in (
            ('torch, its native 100-step checkpoints', ts),
            ('pcx,   its native 250-step checkpoints', ps),
            ('torch, shared checkpoints only', ts_shared),
            ('pcx,   shared checkpoints only', ps_shared)):
        s = stats(series, 8000)
        print('%-44s %5d %10.4f %10.4f %10.4f'
              % (label, s['n'], s['tail'], s['M1'], s['M2']))
    print()
    print('shared checkpoints: %s' % shared)
    print()
    print('-> the last two rows use the same steps, so any difference there is')
    print('   real; a gap only between the first two rows is sampling.')


if __name__ == '__main__':
    main()
