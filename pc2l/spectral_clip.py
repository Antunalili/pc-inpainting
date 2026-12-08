'''Cycle 2 / step 11c: baseline two-layer PC with a per-layer spectral cap.

The ONLY change vs the baseline run (results/two_layer_T400_s0.*):
every 100 optimizer steps, for each weight matrix independently,
    s = sigma_max(W);  if s > 2.0:  W <- W * (2.0 / s)
Everything else is the baseline: 20 -> 16 -> 16 -> 1, T=400, Adam lr 3e-3,
seed 0, 8000 steps, same split, same batch stream, same settling update.

Reported: test R^2 (median over the last 2000 steps), e1:e2:e3 shares at the
last eval point, per-layer sigma_max and their product, whether it crashes,
per-layer max|w|, wall time.
'''
import csv
import json
import math
import time
from pathlib import Path

import torch

import two_layer_pc as M

CAP = 2.0
EVERY = 100
SEED, STEPS, T, LR = 0, 8000, 400, 3e-3
TAG = 'spectral_s0'
OUT = Path(__file__).resolve().parent / 'results'

FIELDS = ['step', 'train_r2', 'test_r2', 'energy', 'e1', 'e2', 'e3',
          'w1', 'w2', 'w3', 's1', 's2', 's3', 'c1', 'c2', 'c3']

_log = open(OUT / ('%s.log' % TAG), 'w', encoding='utf-8')


def log(msg=''):
    print(msg, flush=True)
    _log.write(str(msg) + '\n')
    _log.flush()


def sigma(v):
    return float(torch.linalg.svdvals(v)[0])


def clip_layers(net):
    '''Per-layer spectral cap. Returns pre-clip sigma and a clipped flag.'''
    s, hit = {}, {}
    with torch.no_grad():
        for name in ('W1', 'W2', 'W3'):
            w = getattr(net, name)
            v = sigma(w)
            s[name] = v
            hit[name] = v > CAP
            if hit[name]:
                w.mul_(CAP / v)
    return s, hit


def median(xs):
    xs = sorted(xs)
    n = len(xs)
    return xs[n // 2] if n % 2 else 0.5 * (xs[n // 2 - 1] + xs[n // 2])


def main():
    torch.set_num_threads(8)
    xt, yt, xv, yv, xe, ye, bayes = M.pick_split()
    px, py = xv[:256], yv[:256].view(-1, 1)

    torch.manual_seed(SEED)
    net = M.Net2(SEED)
    opt = M.Adam(LR)
    gen = torch.Generator().manual_seed(SEED + 1000)

    rows = []
    clips = {'W1': 0, 'W2': 0, 'W3': 0}
    peak_s = {'W1': 0.0, 'W2': 0.0, 'W3': 0.0}
    t0 = time.time()
    stop_reason = 'steps'
    crash = ''

    log('=== spectral cap %.1f every %d steps, per layer ===' % (CAP, EVERY))
    log('baseline config: 20->16->16->1  T=%d  lr=%g  seed=%d  steps=%d'
        % (T, LR, SEED, STEPS))

    step = 0
    while step < STEPS:
        idx = torch.randint(0, xt.shape[0], (M.BS,), generator=gen)
        opt.step(net.params(), net.grads(xt[idx], yt[idx].view(-1, 1), T))
        step += 1

        if step % EVERY == 0:
            s, hit = clip_layers(net)
            for name in clips:
                peak_s[name] = max(peak_s[name], s[name])
                if hit[name]:
                    clips[name] += 1

            r = M.evaluate(net, xt, yt, xe, ye, px, py, T)
            r['step'] = step
            r['s1'], r['s2'], r['s3'] = s['W1'], s['W2'], s['W3']
            r['c1'], r['c2'], r['c3'] = (int(hit['W1']), int(hit['W2']),
                                         int(hit['W3']))
            rows.append(r)

            if step % 1000 == 0:
                log('step %4d  train %+.4f  test %+.4f  E %.3e  '
                    'sigma %.2f/%.2f/%.2f  |w| %.2f/%.2f/%.2f  %.0fs'
                    % (step, r['train_r2'], r['test_r2'], r['energy'],
                       r['s1'], r['s2'], r['s3'],
                       r['w1'], r['w2'], r['w3'], time.time() - t0))

            if not all(math.isfinite(v) for v in r.values()):
                crash = 'non-finite value'
            elif r['test_r2'] < -1.0 or r['train_r2'] < -1.0:
                crash = 'R^2 < -1'
            elif max(r['w1'], r['w2'], r['w3']) > 1e3:
                crash = '|w| > 1e3'
            if crash:
                log('CRASH at step %d: %s' % (step, crash))
                log(json.dumps(r))
                stop_reason = 'crash'
                break

    elapsed = time.time() - t0
    last = rows[-1]
    tail = [r for r in rows if r['step'] > STEPS - 2000] or rows[-20:]
    m1 = [r['test_r2'] for r in rows if 6001 <= r['step'] <= 7000]
    m2 = [r['test_r2'] for r in rows if 7001 <= r['step'] <= 8000]

    e_tot = last['energy']
    shares = dict(e1=last['e1'] / e_tot, e2=last['e2'] / e_tot,
                  e3=last['e3'] / e_tot)

    res = dict(tag=TAG, seed=SEED, steps_run=step, steps_requested=STEPS,
               T=T, lr=LR, cap=CAP, clip_every=EVERY,
               stop_reason=stop_reason, crash=crash, elapsed_s=elapsed,
               bayes=bayes, n_params=625,
               test_r2_tail_med=median([r['test_r2'] for r in tail]),
               train_r2_tail_med=median([r['train_r2'] for r in tail]),
               test_r2_tail_n=len(tail),
               test_r2_final=last['test_r2'],
               train_r2_final=last['train_r2'],
               best_test_r2=max(r['test_r2'] for r in rows),
               best_test_step=max(rows, key=lambda r: r['test_r2'])['step'],
               shares_final=shares,
               sigma_final=dict(W1=last['s1'], W2=last['s2'], W3=last['s3']),
               sigma_product=last['s1'] * last['s2'] * last['s3'],
               maxabs_final=dict(W1=last['w1'], W2=last['w2'],
                                 W3=last['w3']),
               maxabs_peak=dict(W1=max(r['w1'] for r in rows),
                                W2=max(r['w2'] for r in rows),
                                W3=max(r['w3'] for r in rows)),
               sigma_peak_preclip=peak_s, clips=clips,
               M1=median(m1) if m1 else None,
               M2=median(m2) if m2 else None,
               M2_minus_M1=(median(m2) - median(m1)) if m1 and m2 else None)
    res['converged'] = (abs(res['M2_minus_M1']) < 0.005
                        if res['M2_minus_M1'] is not None else None)

    with open(OUT / ('%s.csv' % TAG), 'w', newline='', encoding='utf-8') as f:
        w = csv.DictWriter(f, fieldnames=FIELDS)
        w.writeheader()
        for r in rows:
            w.writerow({k: ('%.10g' % r[k] if isinstance(r[k], float)
                            else r[k]) for k in FIELDS})
    with open(OUT / ('%s.json' % TAG), 'w', encoding='utf-8') as f:
        json.dump(res, f, indent=2)

    log('')
    log('--- six numbers (%s) ---' % TAG)
    log('1) test  R^2, median of tail %d evals = %.4f  (final %.4f, '
        'best %.4f @ %d)'
        % (len(tail), res['test_r2_tail_med'], last['test_r2'],
           res['best_test_r2'], res['best_test_step']))
    log('   train R^2, same window               = %.4f'
        % res['train_r2_tail_med'])
    log('2) e1:e2:e3 at the last eval           = %.3f : %.3f : %.3f'
        % (shares['e1'], shares['e2'], shares['e3']))
    log('   raw e1/e2/e3                        = %.4e / %.4e / %.4e'
        % (last['e1'], last['e2'], last['e3']))
    log('3) sigma_max per layer (after clip)     = %.3f / %.3f / %.3f  '
        'product %.2f'
        % (min(last['s1'], CAP), min(last['s2'], CAP), min(last['s3'], CAP),
           min(last['s1'], CAP) * min(last['s2'], CAP) * min(last['s3'], CAP)))
    log('   sigma_max before the last clip        = %.3f / %.3f / %.3f'
        % (last['s1'], last['s2'], last['s3']))
    log('   sigma_max before clip, peak over run  = %.3f / %.3f / %.3f'
        % (peak_s['W1'], peak_s['W2'], peak_s['W3']))
    log('   layers actually clipped               = %d / %d / %d times'
        % (clips['W1'], clips['W2'], clips['W3']))
    log('4) crash                                = %s'
        % (('%s at step %d' % (crash, step)) if crash
           else 'no (ran all %d steps)' % step))
    log('5) max|w| per layer, last / peak        = %.3f / %.3f / %.3f  |  '
        '%.3f / %.3f / %.3f'
        % (last['w1'], last['w2'], last['w3'],
           res['maxabs_peak']['W1'], res['maxabs_peak']['W2'],
           res['maxabs_peak']['W3']))
    log('6) wall time                            = %.1f s  (%d steps)'
        % (elapsed, step))
    log('')
    log('convergence M1(6001-7000) %.4f -> M2(7001-8000) %.4f  '
        'diff %+.4f  %s'
        % (res['M1'] or float('nan'), res['M2'] or float('nan'),
           res['M2_minus_M1'] or 0.0,
           'CONVERGED' if res['converged'] else 'NOT converged'))
    log('finish marker: DONE')
    _log.close()


if __name__ == '__main__':
    main()
