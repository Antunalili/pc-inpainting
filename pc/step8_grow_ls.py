'''Cycle 2 / step 8: grow from K=5, align the new unit to the residual by LS.

Pre-registered before running (nothing tuned after the fact):
  net      20 -> K -> 1 ReLU; PC inference T=200 ilr=0.02; Adam lr=1e-2
  split    train 16000 / val 4000 / test 5000, sigma=0.2, seed 0
  stall    relative val-MSE improvement over the last 200 steps < 0.2%
  grow     add 1 unit; incoming weights = best of 8 random candidates,
           outgoing weight = least squares on the current residual (4096 samples)
  useful   counterfactual A/B on val MSE:
           A = grow + 200 steps, B = restore + 200 steps without the unit
           delta = loss_B - loss_A; keep the unit iff delta > 2e-3
  stop     two consecutive useless growths, or K >= 20, or 8000 steps
  controls fixed K = 5 / 10 / 20, same 8000 steps, same split
  test R^2 is recorded only, never used for a decision.
'''

import argparse
import csv
import json
import math
import time

import torch
import torch.nn.functional as F

import reg_pc_sweep as R

SIGMA = 0.2
DIN = 20
K_START = 5
K_MAX = 20
MAX_STEPS = 8000
T_INFER = 200
ILR = 0.02
LR = 1e-2
BS = 128
STALL_WIN = 200
STALL_REL = 2e-3
CHECK_EVERY = 50
GROW_EVAL = 200
GROW_MIN_GAIN = 2e-3
LS_N = 4096
LS_CAND = 8
N_TRAIN, N_VAL, N_TEST = 16000, 4000, 5000

OUT = R.OUT
OUT.mkdir(parents=True, exist_ok=True)

_logf = None


def log(msg=''):
    print(msg, flush=True)
    if _logf is not None:
        print(msg, file=_logf, flush=True)


def build_split(seed):
    R.SIGMA = SIGMA
    xtr_raw, ytr_raw = R.make_data(N_TRAIN, seed)
    xva_raw, yva_raw = R.make_data(N_VAL, seed + 1)
    xte_raw, yte_raw = R.make_data(N_TEST, seed + 2)
    mu = xtr_raw.mean(0, keepdims=True)
    sd = xtr_raw.std(0, keepdims=True)
    sd[sd < 1e-8] = 1.0
    ym, ys = float(ytr_raw.mean()), float(ytr_raw.std()) or 1.0

    def tfx(a):
        return ((a - mu) / sd).astype('float32')

    def tfy(a):
        return ((a - ym) / ys).astype('float32')

    yte = tfy(yte_raw)
    return dict(
        xtr=torch.from_numpy(tfx(xtr_raw)),
        ytr=torch.from_numpy(tfy(ytr_raw)),
        xva=torch.from_numpy(tfx(xva_raw)),
        yva=torch.from_numpy(tfy(yva_raw)),
        xte=torch.from_numpy(tfx(xte_raw)),
        yte=torch.from_numpy(yte),
        bayes=R.bayes_r2(xte_raw, yte.astype('float64'), ym, ys),
    )


class Net:
    def __init__(self, k, seed):
        g = torch.Generator().manual_seed(seed + 7000)
        self.W1 = torch.randn(k, DIN, generator=g) * math.sqrt(2.0 / DIN)
        self.b1 = torch.zeros(k)
        self.W2 = torch.randn(1, k, generator=g) * math.sqrt(2.0 / k)
        self.b2 = torch.zeros(1)
        self.k = k

    def params(self):
        return dict(W1=self.W1, b1=self.b1, W2=self.W2, b2=self.b2)

    def forward(self, x):
        return F.relu(x @ self.W1.T + self.b1) @ self.W2.T + self.b2

    def infer(self, x, y):
        z1 = x @ self.W1.T + self.b1
        h = F.relu(z1)
        for _ in range(T_INFER):
            z1 = x @ self.W1.T + self.b1
            z2 = h @ self.W2.T + self.b2
            e1 = h - F.relu(z1)
            e2 = y - z2
            h = h - 2.0 * ILR * (e1 - e2 @ self.W2)
        z1 = x @ self.W1.T + self.b1
        z2 = h @ self.W2.T + self.b2
        e1 = h - F.relu(z1)
        e2 = y - z2
        return h, z1, e1, e2

    def grads(self, x, y):
        h, z1, e1, e2 = self.infer(x, y)
        d1 = e1 * (z1 > 0).float()
        n = x.shape[0]
        return dict(
            W1=2.0 * (d1.T @ x) / n,
            b1=2.0 * d1.mean(0),
            W2=2.0 * (e2.T @ h) / n,
            b2=2.0 * e2.mean(0),
        )

    def grow(self, w_in, w_out):
        self.W1 = torch.cat([self.W1, w_in.view(1, DIN).clone()], 0)
        self.b1 = torch.cat([self.b1, torch.zeros(1)], 0)
        self.W2 = torch.cat([self.W2, torch.tensor([[w_out]])], 1)
        self.k += 1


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
            m = self.m.get(name)
            v = self.v.get(name)
            if m is None or m.shape != p.shape:
                nm = torch.zeros_like(p)
                nv = torch.zeros_like(p)
                if m is not None:
                    sl = tuple(slice(0, s) for s in m.shape)
                    nm[sl] = m
                    nv[sl] = v
                m, v = nm, nv
            m.mul_(b1).add_(g, alpha=1.0 - b1)
            v.mul_(b2).addcmul_(g, g, value=1.0 - b2)
            upd = (m / (1.0 - b1 ** self.t)) / (
                (v / (1.0 - b2 ** self.t)).sqrt() + eps)
            p.add_(upd, alpha=self.lr)
            self.m[name] = m
            self.v[name] = v


@torch.no_grad()
def vloss(net, x, y):
    return float(F.mse_loss(net.forward(x), y.view(-1, 1)))


@torch.no_grad()
def vr2(net, x, y):
    return float(R.r2_torch(net.forward(x), y.view(-1)))


def run(mode, seed, steps, fixed_k=K_START, tag=''):
    split = build_split(seed)
    xt, yt = split['xtr'], split['ytr']
    xv, yv = split['xva'], split['yva']
    xe, ye = split['xte'], split['yte']

    torch.manual_seed(seed)
    net = Net(K_START if mode != 'control' else fixed_k, seed)
    opt = Adam(LR)
    gen = torch.Generator().manual_seed(seed + 1000)
    grow_gen = torch.Generator().manual_seed(seed + 2000)

    step = 0
    val_hist = [vloss(net, xv, yv)]
    rows = []
    actions = []
    consec_fail = 0
    growth_stopped = False
    next_check = STALL_WIN
    last_action = ''
    stop_reason = 'steps'
    t0 = time.time()

    def log_row():
        rows.append(dict(
            step=step, k=net.k,
            train_loss=vloss(net, xt, yt),
            val_loss=val_hist[-1],
            val_r2=vr2(net, xv, yv),
            test_r2=vr2(net, xe, ye),
            action=last_action,
        ))
        log('step %4d  train %.5f  val %.5f  valR2 %+.4f  testR2 %+.4f  '
            'K %2d  %s'
            % (step, rows[-1]['train_loss'], rows[-1]['val_loss'],
               rows[-1]['val_r2'], rows[-1]['test_r2'], net.k, last_action))

    def train_one():
        idx = torch.randint(0, xt.shape[0], (BS,), generator=gen)
        opt.step(net.params(), net.grads(xt[idx], yt[idx].view(-1, 1)))

    def advance(n, do_log=True):
        nonlocal step
        for _ in range(n):
            train_one()
            step += 1
            val_hist.append(vloss(net, xv, yv))
            if do_log and step % 200 == 0:
                log_row()

    def snapshot():
        return dict(
            W1=net.W1.clone(), b1=net.b1.clone(),
            W2=net.W2.clone(), b2=net.b2.clone(), k=net.k,
            m={a: b.clone() for a, b in opt.m.items()},
            v={a: b.clone() for a, b in opt.v.items()}, t=opt.t,
            gen=gen.get_state(), hist=list(val_hist), step=step,
        )

    def restore(s):
        nonlocal step
        net.W1, net.b1 = s['W1'].clone(), s['b1'].clone()
        net.W2, net.b2 = s['W2'].clone(), s['b2'].clone()
        net.k = s['k']
        opt.m = {a: b.clone() for a, b in s['m'].items()}
        opt.v = {a: b.clone() for a, b in s['v'].items()}
        opt.t = s['t']
        gen.set_state(s['gen'])
        val_hist[:] = s['hist']
        step = s['step']

    def ls_grow():
        with torch.no_grad():
            e = (yt[:LS_N].view(-1, 1) - net.forward(xt[:LS_N])).squeeze(1)
            best = None
            for _ in range(LS_CAND):
                w_in = torch.randn(DIN, generator=grow_gen) * math.sqrt(2.0 / DIN)
                h = F.relu(xt[:LS_N] @ w_in)
                hh = float((h * h).sum())
                if hh < 1e-8:
                    continue
                w_out = float((h * e).sum()) / hh
                score = w_out * w_out * hh
                if best is None or score > best[0]:
                    best = (score, w_in, w_out)
        net.grow(best[1], best[2])
        return dict(w_out=best[2], expl=float(best[0]),
                    loss_after_grow=vloss(net, xv, yv))

    def do_growth():
        nonlocal consec_fail, growth_stopped, next_check, last_action
        s = snapshot()
        info = ls_grow()
        advance(GROW_EVAL, do_log=False)
        la = val_hist[-1]
        sa = snapshot()
        restore(s)
        advance(GROW_EVAL, do_log=False)
        lb = val_hist[-1]
        sb = snapshot()
        delta = lb - la
        kept = delta > GROW_MIN_GAIN
        if kept:
            restore(sa)
            consec_fail = 0
            last_action = 'grow keep'
        else:
            restore(sb)
            consec_fail += 1
            last_action = 'grow undo'
        actions.append(dict(
            kind='grow', step=step, k=net.k, loss_a=la, loss_b=lb,
            delta=delta, kept=kept, w_out=info['w_out'], expl=info['expl'],
            loss_after_grow=info['loss_after_grow']))
        log('  >> grow %s  K=%d  L0=%.5f  A=%.5f  B=%.5f  delta=%+.5f  '
            'w_out=%+.3f'
            % ('keep' if kept else 'undo', net.k, info['loss_after_grow'],
               la, lb, delta, info['w_out']))
        if consec_fail >= 2:
            growth_stopped = True
            log('  >> two consecutive useless growths: growth stopped')
        next_check = step + STALL_WIN
        log_row()

    while step < steps:
        if mode == 'control':
            advance(1)
            continue
        if net.k >= K_MAX and not growth_stopped:
            growth_stopped = True
            stop_reason = 'K_max'
            log('  >> K reached K_MAX=%d: growth stopped' % K_MAX)
        if growth_stopped:
            if consec_fail >= 2:
                stop_reason = '2 useless growths'
            advance(1)
            continue
        if step >= next_check and step >= STALL_WIN:
            base = val_hist[step - STALL_WIN]
            rel = (base - val_hist[step]) / max(base, 1e-12)
            if rel < STALL_REL:
                do_growth()
                continue
            next_check = step + CHECK_EVERY
        advance(1)

    if not rows or rows[-1]['step'] != step:
        log_row()
    res = dict(
        mode=mode, seed=seed, steps_run=step, stop_reason=stop_reason,
        fixed_k=fixed_k if mode == 'control' else None,
        final_k=net.k, final_val_r2=vr2(net, xv, yv),
        final_test_r2=vr2(net, xe, ye), bayes=split['bayes'],
        elapsed_s=time.time() - t0,
        n_grow=sum(1 for a in actions if a['kind'] == 'grow'),
        n_grow_kept=sum(1 for a in actions
                        if a['kind'] == 'grow' and a['kept']),
        actions=actions, tag=tag,
    )
    return res, rows


def main():
    global _logf
    ap = argparse.ArgumentParser()
    ap.add_argument('--mode', default='adaptive',
                    choices=['adaptive', 'pilot', 'control'])
    ap.add_argument('--k', type=int, default=K_START)
    ap.add_argument('--seed', type=int, default=0)
    ap.add_argument('--steps', type=int, default=MAX_STEPS)
    ap.add_argument('--tag', default='')
    args = ap.parse_args()
    torch.set_num_threads(8)

    steps = min(args.steps, 1000) if args.mode == 'pilot' else args.steps
    tag = args.tag or ('%s_s%d' % (args.mode if args.mode != 'control'
                                   else 'k%d' % args.k, args.seed))
    _logf = open(OUT / ('step8_%s.log' % tag), 'w', encoding='utf-8')
    log('=== step8 %s seed=%d steps=%d sigma=%.2f ==='
        % (args.mode, args.seed, steps, SIGMA))

    res, rows = run(args.mode, args.seed, steps, fixed_k=args.k, tag=tag)
    log('Bayes test R^2 = %.4f' % res['bayes'])
    log('RESULT ' + json.dumps({a: b for a, b in res.items()
                                if a != 'actions'}))

    with open(OUT / ('step8_%s.csv' % tag), 'w', encoding='utf-8',
              newline='') as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        for r in rows:
            w.writerow({a: ('%.10g' % b if isinstance(b, float) else b)
                        for a, b in r.items()})
    with open(OUT / ('step8_%s.json' % tag), 'w', encoding='utf-8') as f:
        json.dump(res, f, indent=2)

    if args.mode == 'pilot':
        log('')
        log('PILOT CHECK growth triggered >= 1: %s (n_grow=%d)'
            % (res['n_grow'] >= 1, res['n_grow']))
        for a in res['actions']:
            log('  step %d  K=%d  L0=%.5f  A=%.5f  B=%.5f  delta=%+.5f  '
                'kept=%s  w_out=%+.3f'
                % (a['step'], a['k'], a['loss_after_grow'], a['loss_a'],
                   a['loss_b'], a['delta'], a['kept'], a['w_out']))
        log('  wall time: %.1f s' % res['elapsed_s'])

    _logf.close()
    _logf = None


if __name__ == '__main__':
    main()
