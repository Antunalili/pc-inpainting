'''Post-process recovery.csv: robust fixed-bin histograms + outlier counts.

recovery can exceed 1 because the trained output layer is not the train-LS
optimum, so a full refit already lowers test MSE (delta_full < 0).  A few
units also have a tiny dL_frozen, giving large ratios.  The auto-ranged
histogram in recovery_analysis.py collapses in that case, so redraw with a
fixed [-0.2, 1.6] range and count the overflow explicitly.
'''

import csv
from collections import OrderedDict

import numpy as np
from PIL import Image, ImageDraw

import reg_pc_sweep as R

CSV = R.OUT / 'recovery.csv'
LOG = R.OUT / 'recovery.log'
PNG = R.OUT / 'recovery_hist.png'

LO, HI, NB = -0.2, 1.6, 18


def load():
    groups = OrderedDict()
    with open(CSV, newline='', encoding='utf-8') as f:
        for r in csv.DictReader(f):
            key = (r['net'], int(r['seed']))
            groups.setdefault(key, []).append(r)
    return groups


def draw(groups, path):
    pw, ph = 380, 300
    W, H = pw * 3, ph * 2
    img = Image.new('RGB', (W, H), 'white')
    d = ImageDraw.Draw(img)
    edges = np.linspace(LO, HI, NB + 1)
    stats = []
    for idx, (key, rows) in enumerate(groups.items()):
        net, seed = key
        r, c = divmod(idx, 3)
        x0, y0 = c * pw, r * ph
        vals = np.array([float(x['recovery']) for x in rows
                         if x['recovery'] not in ('', 'nan')])
        fin = vals[np.isfinite(vals)]
        below = int((fin < LO).sum())
        above = int((fin > HI).sum())
        n1 = int((fin > 1.0).sum())
        inner = fin[(fin >= LO) & (fin <= HI)]
        cnt, _ = np.histogram(inner, bins=edges)
        mx = max(int(cnt.max()), 1)
        bx0, by0 = x0 + 40, y0 + 40
        bw, bh = pw - 60, ph - 96
        barw = bw / NB
        for i in range(NB):
            hgt = bh * cnt[i] / mx
            xa = bx0 + i * barw
            d.rectangle([xa + 1, by0 + bh - hgt, xa + barw - 1, by0 + bh],
                        fill=(55, 105, 175))
        d.line([bx0, by0 + bh, bx0 + bw, by0 + bh], fill='black')
        d.text((x0 + 8, y0 + 6), '%s seed=%d' % (net, seed), fill='black')
        d.text((x0 + 8, y0 + 22),
               'n=%d  med=%.2f  >1: %d  >1.6: %d  <0: %d'
               % (len(fin), float(np.median(fin)) if len(fin) else float('nan'),
                  n1, above, below), fill='black')
        for i in range(0, NB + 1, 3):
            d.text((bx0 + i * barw - 6, by0 + bh + 4),
                   '%+.1f' % edges[i], fill='black')
        stats.append({'net': net, 'seed': seed, 'n': len(fin),
                      'median': float(np.median(fin)) if len(fin) else float('nan'),
                      'q25': float(np.percentile(fin, 25)) if len(fin) else float('nan'),
                      'q75': float(np.percentile(fin, 75)) if len(fin) else float('nan'),
                      'gt1': n1, 'above': above, 'below': below})
    img.save(path)
    return stats


def main():
    groups = load()
    stats = draw(groups, PNG)
    lines = ['', '=== robust histograms (fixed bins %+.1f..%+.1f) ===' % (LO, HI)]
    lines.append('recovery>1 means the refit beats the frozen baseline; '
                 'it is inflated by delta_full<0.')
    for s in stats:
        lines.append('  %-8s seed=%d  n=%d  median=%.3f  q25=%.3f  q75=%.3f  '
                     '>1: %d  >1.6: %d  <0: %d'
                     % (s['net'], s['seed'], s['n'], s['median'], s['q25'],
                        s['q75'], s['gt1'], s['above'], s['below']))
    with open(LOG, 'a', encoding='utf-8') as f:
        f.write(chr(10).join(lines) + chr(10))
    print(chr(10).join(lines))
    print('rewrote -> %s' % PNG)


if __name__ == '__main__':
    main()
