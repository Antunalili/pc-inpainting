"""Text report + dependency-free SVG loss curve for the crashed run."""
import csv
import math
import os

HERE = os.path.dirname(os.path.abspath(__file__))
RES = os.path.join(HERE, 'results')
rows = list(csv.DictReader(open(os.path.join(RES, 'two_layer_T400_s0.csv'),
                                newline='', encoding='utf-8')))
for r in rows:
    for k in r:
        r[k] = int(r[k]) if k == 'step' else float(r[k])


def med(xs):
    xs = sorted(xs)
    n = len(xs)
    return xs[n // 2] if n % 2 else 0.5 * (xs[n // 2 - 1] + xs[n // 2])


pre = rows[:-1]
last20 = rows[-20:]
m1 = [r['test_r2'] for r in rows if 6001 <= r['step'] <= 7000]
m2 = [r['test_r2'] for r in rows if r['step'] >= 7001]
best = max(rows, key=lambda r: r['test_r2'])

L = []
L.append('two-layer PC 20->16->16->1   seed 0   lr 3e-3   T 400')
L.append('params 625 (592 weights + 33 biases)   Bayes ceiling 0.9573')
L.append('stopped at step %d of 8000: CRASH (test R^2 < -1)'
         % rows[-1]['step'])
L.append('')
L.append(' 1  settling steps T           = 400')
L.append(' 2  test  R^2 median last 20   = %.4f   (%.4f without crash point)'
         % (med([r['test_r2'] for r in last20]),
            med([r['test_r2'] for r in pre[-20:]])))
L.append(' 3  train R^2 median last 20   = %.4f   (%.4f without crash point)'
         % (med([r['train_r2'] for r in last20]),
            med([r['train_r2'] for r in pre[-20:]])))
L.append(' 4  convergence  M1 -> M2      = %.4f -> %.4f   diff %+.4f   NOT converged'
         % (med(m1), med(m2), med(m2) - med(m1)))
L.append('    M2 holds a single point (7100): the run stopped at the crash')
L.append(' 5  max|w| per layer           = %.3f / %.3f / %.3f'
         % (rows[-1]['w1'], rows[-1]['w2'], rows[-1]['w3']))
L.append('    peak over the run          = %.3f / %.3f / %.3f'
         % (max(r['w1'] for r in rows), max(r['w2'] for r in rows),
            max(r['w3'] for r in rows)))
L.append(' 6  wall time                  = 289.4 s (7100 steps, stopped early)')
L.append('')
L.append('best test R^2 = %.4f at step %d' % (best['test_r2'], best['step']))
L.append('crash point   : train %+.4f  test %+.4f  E %.3e  e1 %.3e  e2 %.3e  e3 %.3e'
         % (rows[-1]['train_r2'], rows[-1]['test_r2'], rows[-1]['energy'],
            rows[-1]['e1'], rows[-1]['e2'], rows[-1]['e3']))
L.append('')
L.append('loss curve (every 500 steps, plus the tail)')
L.append('%6s %8s %8s %10s %10s %10s %10s %7s %7s %7s'
         % ('step', 'train', 'test', 'energy', 'e1', 'e2', 'e3',
            '|w1|', '|w2|', '|w3|'))
for r in rows:
    if r['step'] % 500 == 0 or r['step'] >= 6900:
        L.append('%6d %8.4f %8.4f %10.2e %10.2e %10.2e %10.2e %7.3f %7.3f %7.3f'
                 % (r['step'], r['train_r2'], r['test_r2'], r['energy'],
                    r['e1'], r['e2'], r['e3'], r['w1'], r['w2'], r['w3']))
txt = '\n'.join(L)
print(txt)
open(os.path.join(RES, 'two_layer_T400_s0_report.txt'), 'w',
     encoding='utf-8').write(txt + '\n')

# ---------------- SVG ----------------
W, H = 980, 780
ml, mr, mt = 80, 40, 46
ph = 280
p1_top = mt + 20
p2_top = p1_top + ph + 96
x0, x1 = rows[0]['step'], rows[-1]['step']


def sx(s):
    return ml + (s - x0) / float(x1 - x0) * (W - ml - mr)


def sy(v, lo, hi, top):
    return top + (hi - v) / float(hi - lo) * ph


def poly(key, lo, hi, top):
    pts = ' '.join('%.1f,%.1f' % (sx(r['step']), sy(r[key], lo, hi, top))
                   for r in rows)
    return pts


def axis(top, lo, hi, ticks, fmt):
    out = []
    for t in ticks:
        y = sy(t, lo, hi, top)
        out.append('<line x1="%d" y1="%.1f" x2="%d" y2="%.1f" '
                   'stroke="#e6e6e6"/>' % (ml, y, W - mr, y))
        out.append('<text x="%d" y="%.1f" font-size="12" fill="#666" '
                   'text-anchor="end">%s</text>'
                   % (ml - 10, y + 4, fmt % t))
    out.append('<line x1="%d" y1="%.1f" x2="%d" y2="%.1f" stroke="#999"/>'
               % (ml, top + ph, W - mr, top + ph))
    out.append('<line x1="%d" y1="%.1f" x2="%d" y2="%.1f" stroke="#999"/>'
               % (ml, top, ml, top + ph))
    for t in range(1000, 7001, 1000):
        x = sx(t)
        out.append('<line x1="%.1f" y1="%.1f" x2="%.1f" y2="%.1f" '
                   'stroke="#f0f0f0"/>' % (x, top, x, top + ph))
        out.append('<text x="%.1f" y="%.1f" font-size="12" fill="#666" '
                   'text-anchor="middle">%d</text>' % (x, top + ph + 18, t))
    return out


s = []
s.append('<svg xmlns="http://www.w3.org/2000/svg" width="%d" height="%d" '
         'viewBox="0 0 %d %d" font-family="Helvetica,Arial,sans-serif">'
         % (W, H, W, H))
s.append('<rect width="%d" height="%d" fill="white"/>' % (W, H))
s.append('<text x="%d" y="28" font-size="17" font-weight="bold">'
         'two-layer PC 20-16-16-1, lr 3e-3, T=400 (crash at step 7100)</text>'
         % ml)
s.extend(axis(p1_top, -2.2, 1.0, [-2, -1, 0, 0.5, 1.0], '%.1f'))
s.append('<text x="%d" y="%.1f" font-size="13" fill="#333" '
         'transform="rotate(-90 %d %.1f)" text-anchor="middle">R^2</text>'
         % (18, p1_top + ph / 2, 18, p1_top + ph / 2))
for t, c, lab in ((0.88, '#9467bd', '0.88 gate'), (0.85, '#8c564b', '0.85')):
    y = sy(t, -2.2, 1.0, p1_top)
    s.append('<line x1="%d" y1="%.1f" x2="%d" y2="%.1f" stroke="%s" '
             'stroke-dasharray="4 3"/>' % (ml, y, W - mr, y, c))
    s.append('<text x="%d" y="%.1f" font-size="11" fill="%s">%s</text>'
             % (W - mr - 4, y - 4, c, lab))
s.append('<polyline fill="none" stroke="#1f77b4" stroke-width="1.8" '
         'points="%s"/>' % poly('train_r2', -2.2, 1.0, p1_top))
s.append('<polyline fill="none" stroke="#d62728" stroke-width="1.8" '
         'points="%s"/>' % poly('test_r2', -2.2, 1.0, p1_top))
xc = sx(7100)
s.append('<line x1="%.1f" y1="%d" x2="%.1f" y2="%d" stroke="crimson" '
         'stroke-width="1.4" stroke-dasharray="5 4"/>' % (xc, p1_top, xc, p1_top + ph))
s.append('<text x="%.1f" y="%d" font-size="12" fill="crimson" '
         'text-anchor="end">crash 7100</text>' % (xc - 6, p1_top + 16))
s.append('<rect x="%d" y="%d" width="210" height="46" fill="white" '
         'stroke="#ddd"/>' % (ml + 12, p1_top + 12))
s.append('<line x1="%d" y1="%d" x2="%d" y2="%d" stroke="#1f77b4" stroke-width="2"/>'
         % (ml + 22, p1_top + 30, ml + 46, p1_top + 30))
s.append('<text x="%d" y="%d" font-size="12">train R^2</text>' % (ml + 52, p1_top + 34))
s.append('<line x1="%d" y1="%d" x2="%d" y2="%d" stroke="#d62728" stroke-width="2"/>'
         % (ml + 22, p1_top + 46, ml + 46, p1_top + 46))
s.append('<text x="%d" y="%d" font-size="12">test R^2</text>' % (ml + 52, p1_top + 50))

lo2, hi2 = -4.0, -1.0
s.extend(axis(p2_top, lo2, hi2, [-4, -3, -2, -1], '10^%.0f'))
s.append('<text x="%d" y="%.1f" font-size="13" fill="#333" '
         'transform="rotate(-90 %d %.1f)" text-anchor="middle">'
         'settled energy / sample (log)</text>'
         % (18, p2_top + ph / 2, 18, p2_top + ph / 2))


def poly_log(key, top):
    pts = ' '.join('%.1f,%.1f' % (sx(r['step']),
                                  sy(math.log10(max(r[key], 1e-12)), lo2, hi2, top))
                   for r in rows)
    return pts


s.append('<polyline fill="none" stroke="#2ca02c" stroke-width="1.8" '
         'points="%s"/>' % poly_log('energy', p2_top))
s.append('<polyline fill="none" stroke="#ff7f0e" stroke-width="1.2" '
         'points="%s"/>' % poly_log('e1', p2_top))
s.append('<line x1="%.1f" y1="%d" x2="%.1f" y2="%d" stroke="crimson" '
         'stroke-width="1.4" stroke-dasharray="5 4"/>' % (xc, p2_top, xc, p2_top + ph))
s.append('<rect x="%d" y="%d" width="180" height="46" fill="white" '
         'stroke="#ddd"/>' % (ml + 12, p2_top + 12))
s.append('<line x1="%d" y1="%d" x2="%d" y2="%d" stroke="#2ca02c" stroke-width="2"/>'
         % (ml + 22, p2_top + 30, ml + 46, p2_top + 30))
s.append('<text x="%d" y="%d" font-size="12">total energy</text>' % (ml + 52, p2_top + 34))
s.append('<line x1="%d" y1="%d" x2="%d" y2="%d" stroke="#ff7f0e" stroke-width="2"/>'
         % (ml + 22, p2_top + 46, ml + 46, p2_top + 46))
s.append('<text x="%d" y="%d" font-size="12">e1 (layer-1 residual)</text>'
         % (ml + 52, p2_top + 50))
s.append('<text x="%d" y="%d" font-size="13" fill="#333" '
         'text-anchor="middle">step</text>' % ((ml + W - mr) / 2, p2_top + ph + 44))
s.append('</svg>')
open(os.path.join(RES, 'two_layer_T400_s0.svg'), 'w',
     encoding='utf-8').write('\n'.join(s))
print('svg ->', os.path.join(RES, 'two_layer_T400_s0.svg'))
