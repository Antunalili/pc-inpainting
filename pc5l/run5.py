'''Instruction 14 runner: 5-layer PC, group A (plain) vs group B (meta-PE +
variance normalisation).

Protocol: 20-16-16-16-16-1, T=400, Adam lr 3e-3, seed 0, 8000 steps, the split
from pc/step8_grow_ls.build_split(0).  test R^2 is only recorded.
'''
import argparse
import csv
import json
import math
import time
from pathlib import Path

import torch

import net5
from net5 import (Adam, BS, ILR, N_PARAMS, Net5, evaluate, median, pick_split,
                  smax)

HERE = Path(__file__).resolve().parent
OUT = HERE / 'results'
OUT.mkdir(parents=True, exist_ok=True)
N_TRAIN, N_TEST = 16000, 5000

_log = None


def log(msg=''):
    print(msg, flush=True)
    if _log is not None:
        print(msg, file=_log, flush=True)


FIELDS = (['step', 'train_r2', 'test_r2', 'energy', 'jmeta']
          + ['e%d' % l for l in range(1, 6)]
          + ['spre%d' % l for l in range(1, 6)]
          + ['spost%d' % l for l in range(1, 6)]
          + ['wmax'])


def train(group, seed, steps, T, lr, tag):
    meta = group == 'B'
    norm = group == 'B'
    xt, yt, xv, yv, xe, ye, bayes = pick_split()
    px, py = xv[:128], yv[:128].view(-1, 1)

    torch.manual_seed(seed)
    net = Net5(seed)
    opt = Adam(lr)
    gen = torch.Generator().manual_seed(seed + 1000)

    rows = []
    t0 = time.time()
    stop_reason = 'steps'
    crash = ''

    log('=== 5-layer PC 20-16-16-16-16-1  group %s  seed=%d steps=%d lr=%g '
        'T=%d ===' % (group, seed, steps, lr, T))
    log('meta-PE %s   normalisation %s   params %d'
        % ('on' if meta else 'off', 'on' if norm else 'off', N_PARAMS))

    step = 0
    while step < steps:
        idx = torch.randint(0, xt.shape[0], (BS,), generator=gen)
        opt.step(net.params(),
                 net.grads(xt[idx], yt[idx].view(-1, 1), T, meta))
        step += 1

        if step % 100 == 0:
            if norm:
                pre, post = net.normalise()
            else:
                pre = [smax(W) for W in net.W]
                post = list(pre)
            r = evaluate(net, xt, yt, xe, ye, px, py, T, meta)
            r['step'] = step
            r['spre'] = pre
            r['spost'] = post
            r['wmax'] = max(float(W.abs().max()) for W in net.W)
            rows.append(r)

            if step % 1000 == 0:
                log('step %4d  train %+.4f  test %+.4f  E %.3e  J %.3e  '
                    'spre %.2f/%.2f/%.2f/%.2f/%.2f  %.0fs'
                    % (step, r['train_r2'], r['test_r2'], r['energy'],
                       r['jmeta'], pre[0], pre[1], pre[2], pre[3], pre[4],
                       time.time() - t0))

            vals = ([r['train_r2'], r['test_r2'], r['energy'], r['jmeta'],
                     r['wmax']] + r['e'] + pre + post)
            if not all(math.isfinite(v) for v in vals):
                crash = 'non-finite value'
            elif r['test_r2'] < -1.0 or r['train_r2'] < -1.0:
                crash = 'R^2 < -1'
            elif r['wmax'] > 1e3:
                crash = '|w| > 1e3'
            if crash:
                log('CRASH at step %d: %s' % (step, crash))
                stop_reason = 'crash'
                break
        elif norm:
            net.normalise()

    elapsed = time.time() - t0
    last = rows[-1]
        # Windows are relative to the requested budget, so --steps other than 8000
        # still produces a meaningful M1/M2 convergence check.
    tail = [r for r in rows if r['step'] > steps - 2000]
        m1 = [r['test_r2'] for r in rows
            if steps - 1999 <= r['step'] <= steps - 1000]
        m2 = [r['test_r2'] for r in rows if r['step'] > steps - 1000]

    trace = []
    trace_t = 2000
    with torch.no_grad():
        net.infer(px, py, trace_t, meta, trace=trace)
    with open(OUT / ('deep5_%s_settle.csv' % tag), 'w', newline='',
              encoding='utf-8') as fh:
        w = csv.writer(fh)
        w.writerow(['t', 'energy', 'jmeta', 'rel_r_over_delta']
                   + ['e%d' % l for l in range(1, 6)])
        for row in trace:
            w.writerow([row[0]] + ['%.10g' % v for v in row[1:]])

    # Common yardstick: settle the SAME weights under plain-E inference, so the
    # per-layer error shares of A and B are not confounded by the objective.
    with torch.no_grad():
        s_std = net.infer(px, py, T, False)
        e_std = net.errors(s_std['z'])
    parts_std = [float((e_std[l] ** 2).sum(1).mean()) for l in range(1, net.L + 1)]
    tot_std = sum(parts_std)

    def mono(idx, rel_tol=1e-12):
        v = [row[idx] for row in trace]
        rises = sum(1 for i in range(1, len(v))
                    if v[i] > v[i - 1] * (1.0 + rel_tol))
        worst = max([v[i] / v[i - 1] - 1.0 for i in range(1, len(v))
                     if v[i - 1] > 0] + [0.0])
        return dict(n_rises=rises, worst_rel_rise=worst,
                    start=v[0], end=v[-1])

    res = dict(tag=tag, group=group, seed=seed, steps_run=step,
               steps_requested=steps, T=T, lr=lr, meta_pe=meta,
               normalise=norm, stop_reason=stop_reason, crash=crash,
               elapsed_s=elapsed, bayes=bayes, n_params=N_PARAMS,
               samples_per_param=dict(train=N_TRAIN / N_PARAMS,
                                      test=N_TEST / N_PARAMS),
               test_r2_tail_med=median([r['test_r2'] for r in tail]),
               train_r2_tail_med=median([r['train_r2'] for r in tail]),
               test_r2_final=last['test_r2'],
               train_r2_final=last['train_r2'],
               best_test_r2=max(r['test_r2'] for r in rows),
               best_test_step=max(rows, key=lambda r: r['test_r2'])['step'],
               e_final=last['e'],
               e_shares=[v / last['energy'] for v in last['e']],
               energy_final=last['energy'], jmeta_final=last['jmeta'],
               sigma_pre_final=last['spre'],
               sigma_post_final=last['spost'],
               sigma_pre_product=math.prod(last['spre']),
               sigma_pre_first=rows[0]['spre'],
               sigma_pre_mean_last20=[sum(r['spre'][i] for r in rows[-20:])
                                      / 20.0 for i in range(5)],
               wmax_final=last['wmax'],
               wmax_peak=max(r['wmax'] for r in rows),
               M1=median(m1) if m1 else None,
               M2=median(m2) if m2 else None,
               trace_T=trace_t,
               trace_jmono=mono(2), trace_emono=mono(1),
               trace_ratio_final=trace[-1][3],
               e_std_final=parts_std,
               e_std_shares=[v / tot_std for v in parts_std],
               norms2_final=[smax(W) for W in net.W])
    res['M2_minus_M1'] = (res['M2'] - res['M1']) if m1 and m2 else None
    res['converged'] = (abs(res['M2_minus_M1']) < 0.005
                        if res['M2_minus_M1'] is not None else None)

    with open(OUT / ('deep5_%s.csv' % tag), 'w', newline='',
              encoding='utf-8') as fh:
        w = csv.DictWriter(fh, fieldnames=FIELDS)
        w.writeheader()
        for r in rows:
            row = dict(step=r['step'], train_r2=r['train_r2'],
                       test_r2=r['test_r2'], energy=r['energy'],
                       jmeta=r['jmeta'], wmax=r['wmax'])
            for l in range(1, 6):
                row['e%d' % l] = r['e'][l - 1]
                row['spre%d' % l] = r['spre'][l - 1]
                row['spost%d' % l] = r['spost'][l - 1]
            w.writerow({k: ('%.10g' % v if isinstance(v, float) else v)
                        for k, v in row.items()})
    with open(OUT / ('deep5_%s.json' % tag), 'w', encoding='utf-8') as fh:
        json.dump(res, fh, indent=2)

    log('')
    log('--- numbers (%s, group %s) ---' % (tag, group))
    log('1) test  R^2, median of the tail 2000 steps = %.4f  (final %.4f, '
        'best %.4f @ %d)' % (res['test_r2_tail_med'], res['test_r2_final'],
                             res['best_test_r2'], res['best_test_step']))
    log('   train R^2, same window                  = %.4f'
        % res['train_r2_tail_med'])
    log('2) e shares at the last eval              = '
        + ' : '.join('%.3f' % v for v in res['e_shares']))
    log('   raw e                                 = '
        + ' / '.join('%.3e' % v for v in res['e_final']))
    log('3) sigma_max before the last normalisation = '
        + ' / '.join('%.3f' % v for v in res['sigma_pre_final']))
    log('   product                                = %.3f'
        % res['sigma_pre_product'])
    log('   sigma_max at step 100 / last-20 mean   = %s  /  %s'
        % (' '.join('%.2f' % v for v in res['sigma_pre_first']),
           ' '.join('%.2f' % v for v in res['sigma_pre_mean_last20'])))
    log('   sigma_max after normalisation (final)  = '
        + ' / '.join('%.4f' % v for v in res['sigma_post_final']))
    log('4) crash                                  = %s'
        % (('%s at step %d' % (crash, step)) if crash
           else 'no (ran %d steps)' % step))
    log('5) M1 %.4f -> M2 %.4f  diff %+.4f  %s'
        % (res['M1'] or float('nan'), res['M2'] or float('nan'),
           res['M2_minus_M1'] or 0.0,
           'CONVERGED' if res['converged'] else 'NOT converged'))
    log('6) J monotone in settling (T=%d): rises %d, worst rel rise %.1e, '
        'J %.3e -> %.3e, ||r||/||delta|| %.2e'
        % (trace_t, res['trace_jmono']['n_rises'],
           res['trace_jmono']['worst_rel_rise'], res['trace_jmono']['start'],
           res['trace_jmono']['end'], res['trace_ratio_final']))
    log('   E monotone in settling: rises %d, worst rel rise %.1e'
        % (res['trace_emono']['n_rises'],
           res['trace_emono']['worst_rel_rise']))
    log('7) wall time                              = %.1f s (%d steps, '
        '%.1f ms/step)' % (elapsed, step, 1000.0 * elapsed / max(step, 1)))
    log('8) samples / param                        = train %.1f, test %.1f'
        % (res['samples_per_param']['train'],
           res['samples_per_param']['test']))
    log('   ||W||_2 final                          = '
        + ' / '.join('%.4f' % v for v in res['norms2_final']))
    log('finish marker: DONE')
    if _log is not None:
        _log.close()
    return res


def selfcheck():
    torch.set_num_threads(8)
    log('=== selfcheck: 2-layer net (2 matrices), J descent, no training ===')
    net = Net5(0, dims=(20, 16, 1))
    s = net5.S8.build_split(0)
    x = s['xva'][:128]
    y = s['yva'][:128].view(-1, 1)
    trace = []
    with torch.no_grad():
        net.infer(x, y, 2000, True, trace=trace)
    v = [row[2] for row in trace]
    rises = sum(1 for i in range(1, len(v)) if v[i] > v[i - 1])
    worst = max(v[i] / v[i - 1] - 1.0 for i in range(1, len(v))
                if v[i - 1] > 0)
    log('J(0) %.4e   J(2000) %.4e   decreases at %d/%d steps, worst rel rise '
        '%.1e' % (v[0], v[-1], len(v) - 1 - rises, len(v) - 1, worst))
    log('||r||/||delta|| at t=2000 = %.3e   (gate < 1e-2: %s)'
        % (trace[-1][3], 'PASS' if trace[-1][3] < 1e-2 else 'FAIL'))
    log('ratio at t = 0 / 10 / 100 / 400 / 1000 / 2000: '
        + ' / '.join('%.2e' % trace[t][3] for t in (0, 10, 100, 400, 1000,
                                                    2000)))
    net5l = Net5(0)
    tr5 = []
    with torch.no_grad():
        net5l.infer(x, y, 2000, True, trace=tr5)
    v5 = [row[2] for row in tr5]
    rises5 = sum(1 for i in range(1, len(v5)) if v5[i] > v5[i - 1])
    log('5-layer at init: J %.3e -> %.3e, rises %d, ||r||/||delta|| %.2e, '
        'E %.3e -> %.3e'
        % (v5[0], v5[-1], rises5, tr5[-1][3], tr5[0][1], tr5[-1][1]))
    log('finish marker: DONE')


def main():
    global _log
    ap = argparse.ArgumentParser()
    ap.add_argument('--mode', default='train', choices=['train', 'selfcheck'])
    ap.add_argument('--group', default='B', choices=['A', 'B'])
    ap.add_argument('--seed', type=int, default=0)
    ap.add_argument('--steps', type=int, default=8000)
    ap.add_argument('--T', type=int, default=400)
    ap.add_argument('--lr', type=float, default=3e-3)
    ap.add_argument('--tag', default='')
    args = ap.parse_args()
    torch.set_num_threads(8)

    if args.mode == 'selfcheck':
        _log = open(OUT / 'deep5_selfcheck.log', 'w', encoding='utf-8')
        selfcheck()
        _log.close()
        _log = None
        return

    tag = args.tag or ('%s_T%d_s%d' % (args.group, args.T, args.seed))
    _log = open(OUT / ('deep5_%s.log' % tag), 'w', encoding='utf-8')
    train(args.group, args.seed, args.steps, args.T, args.lr, tag)
    _log = None


if __name__ == '__main__':
    main()
