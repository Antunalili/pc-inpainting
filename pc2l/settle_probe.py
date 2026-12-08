'''One fixed batch, four settling horizons, per-step energy trace.

Checkpoint : replayed step-7000 network (end of training).
Batch      : validation samples 0..127, fixed for all four runs, y clamped.
Settling   : exactly the update used during training, 2*ILR with ILR=0.02.
Recorded   : after each update t -> energy, e1, e2, e3, all per-sample mean
             squared residuals of the three PC error terms (energy = sum).
Run        : T = 100 / 400 / 1000 / 2000, each starting from h1=relu(u1),
             h2=relu(W2 h1 + b2). No weights change; this is inference only.
'''
import csv
import json
from pathlib import Path

import torch
import torch.nn.functional as F

import two_layer_pc as M

TS = (100, 400, 1000, 2000)
NB = 128
OUT = Path(__file__).resolve().parent / 'results'
CKPT = OUT / 'two_layer_T400_s0_step7000.pt'
FIELDS = ['step', 'energy', 'e1', 'e2', 'e3']


def load_net():
    ck = torch.load(CKPT, map_location='cpu')
    net = M.Net2(ck['seed'])
    with torch.no_grad():
        for k, v in ck['params'].items():
            getattr(net, k).copy_(v)
    return net, ck


def trace(net, x, y, T):
    u1 = x @ net.W1.T + net.b1
    h1t = F.relu(u1)
    h1 = h1t.clone()
    h2 = F.relu(h1 @ net.W2.T + net.b2)
    two_ilr = 2.0 * M.ILR

    def parts():
        e1 = h1 - h1t
        e2 = h2 - F.relu(h1 @ net.W2.T + net.b2)
        e3 = y - (h2 @ net.W3.T + net.b3)
        v1 = float((e1 ** 2).sum(1).mean())
        v2 = float((e2 ** 2).sum(1).mean())
        v3 = float((e3 ** 2).sum(1).mean())
        return v1 + v2 + v3, v1, v2, v3

    rows = [(0,) + parts()]
    for t in range(1, T + 1):
        u2 = h1 @ net.W2.T + net.b2
        m2 = (u2 > 0).to(h1.dtype)
        e2 = h2 - F.relu(u2)
        e3 = y - (h2 @ net.W3.T + net.b3)
        h2 = h2 - two_ilr * (e2 - e3 @ net.W3)
        e1 = h1 - h1t
        h1 = h1 - two_ilr * (e1 - (e2 * m2) @ net.W2)
        rows.append((t,) + parts())
    return rows


def write_csv(path, rows):
    with open(path, 'w', newline='', encoding='utf-8') as f:
        w = csv.writer(f)
        w.writerow(FIELDS)
        for r in rows:
            w.writerow([r[0]] + ['%.10g' % v for v in r[1:]])


def main():
    torch.set_num_threads(8)
    net, ck = load_net()
    split = M.S8.build_split(0)
    x = split['xva'][:NB]
    y = split['yva'][:NB].view(-1, 1)

    runs = {}
    for T in TS:
        rows = trace(net, x, y, T)
        runs[T] = rows
        write_csv(OUT / ('settle_T%d.csv' % T), rows)

    # the four runs start identically, so the shorter ones must be prefixes
    prefix = {}
    for T in TS[:-1]:
        n = len(runs[T])
        prefix[T] = max(abs(a - b)
                        for ra, rb in zip(runs[T], runs[TS[-1]][:n])
                        for a, b in zip(ra, rb))

    def at(T, t):
        r = runs[T][t]
        return dict(step=r[0], energy=r[1], e1=r[2], e2=r[3], e3=r[4])

    summary = {'checkpoint': str(CKPT), 'params_step': ck['step'],
               'batch': 'validation[0:%d], y clamped' % NB,
               'ilr': M.ILR, 'prefix_max_abs_diff': prefix,
               'replay_verified': ck.get('verified'),
               'replay_worst_diff': ck.get('worst_diff'),
               'horizons': {}}
    for T in TS:
        rows = runs[T]
        v = [r[1] for r in rows]
        last50 = rows[-50:]
        d50 = last50[-1][1] - last50[0][1]
        imin = min(range(len(v)), key=lambda i: v[i])
        rises = sum(1 for i in range(1, len(v)) if v[i] > v[i - 1] * 1.0000001)
        summary['horizons']['T%d' % T] = {
            'final': at(T, T), 'min_energy': v[imin], 'min_at_step': imin,
            'last50_delta': d50, 'n_steps_energy_rose': rises,
            'e1_share_final': rows[-1][2] / rows[-1][1] if rows[-1][1] else 0.0}

    with open(OUT / 'settle_summary.json', 'w', encoding='utf-8') as f:
        json.dump(summary, f, indent=2)

    print('checkpoint step %d   batch %s   ilr %.3g'
          % (ck['step'], summary['batch'], M.ILR))
    print('prefix identity vs T=2000 (max |diff|): ' + json.dumps(prefix))
    print('')
    print('%6s %13s %13s %13s %13s %9s' % ('t', 'energy', 'e1', 'e2', 'e3',
                                            'e1 share'))
    show = [0, 1, 2, 5, 10, 25, 50, 100, 200, 400, 600, 800, 1000,
            1500, 2000]
    for t in show:
        r = runs[TS[-1]][t]
        share = r[2] / r[1] if r[1] else 0.0
        print('%6d %13.4e %13.4e %13.4e %13.4e %9.4f'
              % (t, r[1], r[2], r[3], r[4], share))
    print('')
    print('%5s %13s %10s %13s %8s' % ('T', 'E(final)', 'min E', '@t',
                                      'dE(last50)'))
    for T in TS:
        s = summary['horizons']['T%d' % T]
        print('%5d %13.4e %10.4e %13d %8.2e'
              % (T, s['final']['energy'], s['min_energy'],
                 s['min_at_step'], s['last50_delta']))


if __name__ == '__main__':
    main()
