'''Cycle 2 / step 11: two-hidden-layer PC regression.

Architecture 20 -> 16 -> 16 -> 1 (ReLU on both hidden layers).
Weights 20*16 + 16*16 + 16*1 = 592, biases 16+16+1 = 33, total 625.

Data: the same split as step8 K=20/K=30 (sigma=0.2, seed 0;
train 16000 / val 4000 / test 5000, standardized by train stats).

Protocol (pre-registered):
  optimizer   Adam lr=3e-3, batch 128, 8000 steps, seed 0
  inference   gradient descent on the PC energy, ilr=0.02, T reported
  eval        every 100 steps: full-train R^2 and full-test R^2
  report      median of the last 20 eval points (steps 6100..8000)
  converge    median(6100..7000) vs median(7100..8000), |diff| < 0.005
  crash       NaN / |w| > 1e3 / R^2 < -1 -> stop and report, no rescue

Modes:
  arch   architecture check + finite-difference check of inference
  probe  train 1000 steps, then measure energy vs T and pick T
  train  full run and the six reported numbers
'''

import argparse
import csv
import json
import math
import sys
import time
from pathlib import Path

import torch
import torch.nn.functional as F

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / 'pc'))
import step8_grow_ls as S8  # build_split(seed): the K=20/K=30 split

DIN, H1, H2 = 20, 16, 16
ILR = 0.02
BS = 128
OUT = HERE / 'results'
OUT.mkdir(parents=True, exist_ok=True)

_logf = None


def log(msg=''):
    print(msg, flush=True)
    if _logf is not None:
        _logf.write(str(msg) + '\n')
        _logf.flush()


class Net2:
    def __init__(self, seed):
        g = torch.Generator().manual_seed(seed + 7000)
        self.W1 = torch.randn(H1, DIN, generator=g) * math.sqrt(2.0 / DIN)
        self.b1 = torch.zeros(H1)
        self.W2 = torch.randn(H2, H1, generator=g) * math.sqrt(2.0 / H1)
        self.b2 = torch.zeros(H2)
        self.W3 = torch.randn(1, H2, generator=g) * math.sqrt(2.0 / H2)
        self.b3 = torch.zeros(1)

    def params(self):
        return dict(W1=self.W1, b1=self.b1, W2=self.W2, b2=self.b2,
                    W3=self.W3, b3=self.b3)

    def forward(self, x):
        h1 = F.relu(x @ self.W1.T + self.b1)
        h2 = F.relu(h1 @ self.W2.T + self.b2)
        return h2 @ self.W3.T + self.b3

    def infer(self, x, y, T):
        u1 = x @ self.W1.T + self.b1
        h1t = F.relu(u1)
        h1 = h1t.clone()
        h2 = F.relu(h1 @ self.W2.T + self.b2)
        two_ilr = 2.0 * ILR
        for _ in range(T):
            u2 = h1 @ self.W2.T + self.b2
            m2 = (u2 > 0).to(h1.dtype)
            e2 = h2 - F.relu(u2)
            e3 = y - (h2 @ self.W3.T + self.b3)
            h2 = h2 - two_ilr * (e2 - e3 @ self.W3)
            e1 = h1 - h1t
            h1 = h1 - two_ilr * (e1 - (e2 * m2) @ self.W2)
        u2 = h1 @ self.W2.T + self.b2
        m2 = (u2 > 0).to(h1.dtype)
        e1 = h1 - h1t
        e2 = h2 - F.relu(u2)
        e3 = y - (h2 @ self.W3.T + self.b3)
        m1 = (u1 > 0).to(h1.dtype)
        return dict(h1=h1, h2=h2, u1=u1, u2=u2, m1=m1, m2=m2,
                    e1=e1, e2=e2, e3=e3)

    def grads(self, x, y, T):
        s = self.infer(x, y, T)
        n = x.shape[0]
        d1 = s['e1'] * s['m1']
        d2 = s['e2'] * s['m2']
        return dict(
            W1=2.0 * (d1.T @ x) / n,
            b1=2.0 * d1.mean(0),
            W2=2.0 * (d2.T @ s['h1']) / n,
            b2=2.0 * d2.mean(0),
            W3=2.0 * (s['e3'].T @ s['h2']) / n,
            b3=2.0 * s['e3'].mean(0),
        )


class Adam:
    def __init__(self, lr):
        self.lr = lr
        self.m = {}
        self.v = {}
        self.t = 0

    def step(self, params, grads):
        self.t += 1
        b1, b2, eps = 0.9, 0.999, 1e-8
        for name, p in params.items():
            g = grads[name]
            if name not in self.m:
                self.m[name] = torch.zeros_like(p)
                self.v[name] = torch.zeros_like(p)
            m, v = self.m[name], self.v[name]
            m.mul_(b1).add_(g, alpha=1.0 - b1)
            v.mul_(b2).addcmul_(g, g, value=1.0 - b2)
            upd = (m / (1.0 - b1 ** self.t)) / (
                (v / (1.0 - b2 ** self.t)).sqrt() + eps)
            p.add_(upd, alpha=self.lr)


def energy_parts(net, x, y, h1, h2):
    u1 = x @ net.W1.T + net.b1
    u2 = h1 @ net.W2.T + net.b2
    z3 = h2 @ net.W3.T + net.b3
    e1 = h1 - F.relu(u1)
    e2 = h2 - F.relu(u2)
    e3 = y - z3
    e = (e1 ** 2).sum(1) + (e2 ** 2).sum(1) + (e3 ** 2).sum(1)
    return e, e1, e2, e3


def grad_check(net, x, y):
    '''Analytic inference gradient vs central finite differences.'''
    with torch.no_grad():
        s = net.infer(x, y, T=60)
        h1, h2 = s['h1'].clone(), s['h2'].clone()
        u1 = x @ net.W1.T + net.b1
        u2 = h1 @ net.W2.T + net.b2
        e1 = h1 - F.relu(u1)
        e2 = h2 - F.relu(u2)
        e3 = y - (h2 @ net.W3.T + net.b3)
        m2 = (u2 > 0).to(h1.dtype)
        g1 = 2.0 * e1 - 2.0 * ((e2 * m2) @ net.W2)
        g2 = 2.0 * e2 - 2.0 * (e3 @ net.W3)
        eps = 1e-3
        worst = 0.0
        for which, g in (('h1', g1), ('h2', g2)):
            base = h1 if which == 'h1' else h2
            for idx in [(0, 0), (0, 5), (1, 3), (2, 15)]:
                p = base.clone()
                p[idx] = p[idx] + eps
                ep = energy_parts(net, x, y, p if which == 'h1' else h1,
                                  p if which == 'h2' else h2)[0]
                m = base.clone()
                m[idx] = m[idx] - eps
                em = energy_parts(net, x, y, m if which == 'h1' else h1,
                                  m if which == 'h2' else h2)[0]
                fd = float((ep.sum() - em.sum()) / (2.0 * eps))
                an = float(g[idx])
                rel = abs(fd - an) / max(1.0, abs(an))
                worst = max(worst, rel)
        return worst


def arch_report():
    net = Net2(0)
    p = net.params()
    rows = [('W1', tuple(net.W1.shape), net.W1.numel()),
            ('b1', tuple(net.b1.shape), net.b1.numel()),
            ('W2', tuple(net.W2.shape), net.W2.numel()),
            ('b2', tuple(net.b2.shape), net.b2.numel()),
            ('W3', tuple(net.W3.shape), net.W3.numel()),
            ('b3', tuple(net.b3.shape), net.b3.numel())]
    log('layer            shape        count')
    for name, shape, count in rows:
        log('%-6s %-14s %6d' % (name, str(shape), count))
    nw = net.W1.numel() + net.W2.numel() + net.W3.numel()
    nb = net.b1.numel() + net.b2.numel() + net.b3.numel()
    log('weights %d + biases %d = %d' % (nw, nb, nw + nb))
    log('dims 20 -> 16 -> 16 -> 1')

    split = S8.build_split(0)
    x = split['xva'][:8]
    y = split['yva'][:8].view(-1, 1)
    # energy must decrease under the settling update
    with torch.no_grad():
        s0 = net.infer(x, y, T=0)
        e0 = energy_parts(net, x, y, s0['h1'], s0['h2'])[0].sum()
        s1 = net.infer(x, y, T=100)
        e1 = energy_parts(net, x, y, s1['h1'], s1['h2'])[0].sum()
    log('energy T=0 %.6g  T=100 %.6g  (must decrease)' % (e0, e1))
    log('inference grad max rel err vs finite diff: %.2e'
        % grad_check(net, x, y))


def pick_split():
    split = S8.build_split(0)
    return (split['xtr'], split['ytr'], split['xva'], split['yva'],
            split['xte'], split['yte'], split['bayes'])


def evaluate(net, xt, yt, xte, yte, px, py, T):
    tr = S8.vr2(net, xt, yt)
    te = S8.vr2(net, xte, yte)
    with torch.no_grad():
        s = net.infer(px, py, T)
        e = energy_parts(net, px, py, s['h1'], s['h2'])[0]
    return dict(train_r2=tr, test_r2=te,
                energy=float(e.mean()),
                e1=float(((s['e1'] ** 2).sum(1)).mean()),
                e2=float(((s['e2'] ** 2).sum(1)).mean()),
                e3=float(((s['e3'] ** 2).sum(1)).mean()),
                w1=float(net.W1.abs().max()),
                w2=float(net.W2.abs().max()),
                w3=float(net.W3.abs().max()))


def train_net(seed, steps, T, lr, tag, eval_every=100, log_every=200,
              watch_every=1000):
    xt, yt, xv, yv, xe, ye, bayes = pick_split()
    px, py = xv[:256], yv[:256].view(-1, 1)

    torch.manual_seed(seed)
    net = Net2(seed)
    opt = Adam(lr)
    gen = torch.Generator().manual_seed(seed + 1000)

    rows = []
    t0 = time.time()
    stop_reason = 'steps'
    crash = ''

    log('=== two-layer PC 20->16->16->1  seed=%d steps=%d lr=%g T=%d  '
        'params=%d ===' % (seed, steps, lr, T, net.W1.numel()
                           + net.W2.numel() + net.W3.numel()
                           + net.b1.numel() + net.b2.numel()
                           + net.b3.numel()))

    def eval_row():
        r = evaluate(net, xt, yt, xe, ye, px, py, T)
        r['step'] = step
        rows.append(r)
        return r

    step = 0
    while step < steps:
        idx = torch.randint(0, xt.shape[0], (BS,), generator=gen)
        opt.step(net.params(), net.grads(xt[idx], yt[idx].view(-1, 1), T))
        step += 1

        if step % eval_every == 0:
            r = eval_row()
            if step % log_every == 0:
                log('step %4d  train %+.4f  test %+.4f  E %.4g  '
                    '|w| %.2f/%.2f/%.2f  %.0fs'
                    % (step, r['train_r2'], r['test_r2'], r['energy'],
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
    res = dict(seed=seed, steps_run=step, steps_requested=steps, T=T, lr=lr,
               tag=tag, stop_reason=stop_reason, crash=crash,
               elapsed_s=elapsed, bayes=bayes,
               n_params=625)
    if rows:
        last20 = rows[-20:]
        res['test_r2_med'] = sorted(r['test_r2'] for r in last20)[len(last20) // 2]
        res['train_r2_med'] = sorted(r['train_r2'] for r in last20)[len(last20) // 2]
        res['test_r2_final'] = rows[-1]['test_r2']
        res['train_r2_final'] = rows[-1]['train_r2']
        m1 = [r['test_r2'] for r in rows if 6001 <= r['step'] <= 7000]
        m2 = [r['test_r2'] for r in rows if 7001 <= r['step'] <= 8000]
        if m1 and m2:
            res['M1'] = sorted(m1)[len(m1) // 2]
            res['M2'] = sorted(m2)[len(m2) // 2]
            res['M2_minus_M1'] = res['M2'] - res['M1']
            res['converged'] = abs(res['M2_minus_M1']) < 0.005
        res['max_w1'] = rows[-1]['w1']
        res['max_w2'] = rows[-1]['w2']
        res['max_w3'] = rows[-1]['w3']
        res['energy_final'] = rows[-1]['energy']

    with open(OUT / ('two_layer_%s.csv' % tag), 'w', newline='',
              encoding='utf-8') as f:
        fields = ['step', 'train_r2', 'test_r2', 'energy', 'e1', 'e2', 'e3',
                  'w1', 'w2', 'w3']
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        for r in rows:
            w.writerow({k: ('%.10g' % v if isinstance(v, float) else v)
                        for k, v in r.items()})
    with open(OUT / ('two_layer_%s.json' % tag), 'w', encoding='utf-8') as f:
        json.dump(res, f, indent=2)

    log('')
    log('--- six numbers (%s) ---' % tag)
    log('T               = %d' % T)
    log('test R^2        = %s'
        % ('%.4f' % res['test_r2_med'] if 'test_r2_med' in res else 'NA'))
    log('train R^2       = %s'
        % ('%.4f' % res['train_r2_med'] if 'train_r2_med' in res else 'NA'))
    if 'converged' in res:
        log('convergence     = M1 %.4f -> M2 %.4f  diff %+.4f  %s'
            % (res['M1'], res['M2'], res['M2_minus_M1'],
               'CONVERGED' if res['converged'] else 'NOT converged'))
    log('max|w| layer    = %.3f / %.3f / %.3f' % (res['max_w1'],
                                                  res['max_w2'],
                                                  res['max_w3']))
    log('wall time       = %.1f s' % elapsed)
    log('bayes ceiling   = %.4f' % bayes)
    log('RESULT ' + json.dumps(res))
    return res, rows


def probe(seed, steps=1000, lr=3e-3):
    xt, yt, xv, yv, xe, ye, bayes = pick_split()
    px, py = xv[:128], yv[:128].view(-1, 1)

    torch.manual_seed(seed)
    net = Net2(seed)
    opt = Adam(lr)
    gen = torch.Generator().manual_seed(seed + 1000)
    log('=== probe: %d steps at T=200, then energy vs T ===' % steps)
    T0 = 200
    for step in range(1, steps + 1):
        idx = torch.randint(0, xt.shape[0], (BS,), generator=gen)
        opt.step(net.params(), net.grads(xt[idx], yt[idx].view(-1, 1), T0))

    grid = (0, 50, 100, 200, 400, 800, 1600, 3200)
    es = []
    with torch.no_grad():
        for T in grid:
            s = net.infer(px, py, T)
            e = energy_parts(net, px, py, s['h1'], s['h2'])[0]
            es.append(float(e.mean()))
    log('%6s %14s %14s' % ('T', 'mean energy', 'drop vs 2T'))
    for i, T in enumerate(grid):
        drop = (es[i] - es[i + 1]) if i + 1 < len(es) else float('nan')
        log('%6d %14.6g %14.6g' % (T, es[i], drop))
    base = es[0]
    chosen = grid[-1]
    for i in range(len(grid) - 1):
        if (es[i] - es[i + 1]) <= 2e-3 * base:
            chosen = grid[i]
            break
    log('E(T=0) = %.6g; smallest T with drop <= 0.2%% of E(0): %d'
        % (base, chosen))
    log('test/train R^2 at probe end (forward): %.4f / %.4f'
        % (S8.vr2(net, xe, ye), S8.vr2(net, xt, yt)))
    with open(OUT / 'probe_T.json', 'w', encoding='utf-8') as f:
        json.dump(dict(seed=seed, steps=steps, lr=lr, grid=list(grid),
                       energy=es, chosen_T=chosen), f, indent=2)
    return chosen


def main():
    global _logf
    ap = argparse.ArgumentParser()
    ap.add_argument('--mode', default='arch',
                    choices=['arch', 'probe', 'train'])
    ap.add_argument('--seed', type=int, default=0)
    ap.add_argument('--steps', type=int, default=8000)
    ap.add_argument('--T', type=int, default=400)
    ap.add_argument('--lr', type=float, default=3e-3)
    ap.add_argument('--tag', default='')
    args = ap.parse_args()
    torch.set_num_threads(8)

    if args.mode == 'arch':
        arch_report()
        return
    if args.mode == 'probe':
        _logf = open(OUT / 'probe_T.log', 'w', encoding='utf-8')
        probe(args.seed, steps=1000, lr=args.lr)
        _logf.close()
        _logf = None
        return

    tag = args.tag or ('T%d_s%d' % (args.T, args.seed))
    _logf = open(OUT / ('two_layer_%s.log' % tag), 'w', encoding='utf-8')
    train_net(args.seed, args.steps, args.T, args.lr, tag)
    _logf.close()
    _logf = None


if __name__ == '__main__':
    main()
