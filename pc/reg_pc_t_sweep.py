"""Refined regression-PC T_train sweep.

Two fixes over the first regression sweep (results/reg/sweep_summary.csv):
1) Ceiling: with SIGMA=0.5 the Bayes-optimal test R^2 is 0.776, so the 0.90
   gate is unreachable by ANY model. SIGMA=0.2 raises the Bayes ceiling to
   about 0.958, so the gate is attainable in principle.
2) T sensitivity: with INF_LR=0.1 the hidden dynamics already reach the fixed
   point by T=25, so T looked flat. INF_LR=0.02 makes T in {25,50,100,200}
   span under-settled -> settled, which is the variable we want to study.

Fixed per the spec: K=20, plain-SGD weight-lr=0.3 (best of the lr probe),
3000 steps, batch 128. Only T_train varies.

Every MON steps one row is appended to results/reg/sweep_summary.csv with
T, step, train_r2, test_r2, mean_abs_h, min_act_rate, elapsed_s. Each T also
appends a FINAL row with test_r2 and gate_passed.

Run:
    .venv/Scripts/python.exe -u pc/reg_pc_t_sweep.py
"""

import csv
import time

import torch
import torch.nn.functional as F

import reg_pc_sweep as R

SIGMA = 0.2
ILR = 0.02
LR_W = 0.3
T_LIST = (25, 50, 100, 200)
STEPS = 3000
MON = 250

CSV = R.OUT / 'sweep_summary.csv'
FIELDS = ['kind', 'T', 'step', 'train_r2', 'test_r2', 'mean_abs_h',
          'min_act_rate', 'med_act_rate', 'elapsed_s', 'norm_e1', 'norm_e2',
          'gate_passed']


def row(**kw):
    r = {k: '' for k in FIELDS}
    r.update(kw)
    return r


def append(r):
    with open(CSV, 'a', newline='', encoding='utf-8') as f:
        w = csv.DictWriter(f, fieldnames=FIELDS)
        w.writerow({k: ('{:.10g}'.format(v) if isinstance(v, float) else v)
                    for k, v in r.items()})


def bp_ref(xt, yt, xe, ye, steps=STEPS, lr=3e-3):
    torch.manual_seed(0)
    m = torch.nn.Sequential(torch.nn.Linear(R.DIN, R.K), torch.nn.ReLU(),
                            torch.nn.Linear(R.K, 1))
    opt = torch.optim.Adam(m.parameters(), lr=lr)
    g = torch.Generator().manual_seed(1000)
    yc = yt.view(-1, 1)
    for _ in range(steps):
        i = torch.randint(0, len(xt), (R.BS,), generator=g)
        opt.zero_grad()
        F.mse_loss(m(xt[i]), yc[i]).backward()
        opt.step()
    with torch.no_grad():
        return R.r2_torch(m(xt), yt), R.r2_torch(m(xe), ye)


def main():
    torch.set_num_threads(8)
    R.SIGMA = SIGMA
    with open(CSV, 'w', newline='', encoding='utf-8') as f:
        csv.DictWriter(f, fieldnames=FIELDS).writeheader()

    d = R.build_data()
    bayes = d['bayes_test_r2']
    xt = torch.from_numpy(d['xtr'])
    yt = torch.from_numpy(d['ytr']).float()
    xe = torch.from_numpy(d['xte'])
    ye = torch.from_numpy(d['yte']).float()
    yc = yt.view(-1, 1)

    print('=== refined regression PC: T_train sweep ===', flush=True)
    print('sigma=%.2f Bayes_test_R2=%.4f K=%d steps=%d bs=%d inf_lr=%g lr_w=%g'
          % (SIGMA, bayes, R.K, STEPS, R.BS, ILR, LR_W), flush=True)
    append(row(kind='BAYES', T='BAYES', test_r2=bayes))

    summary = []
    traj = {}
    for T in T_LIST:
        print('', flush=True)
        print('--- T_train=%d ---' % T, flush=True)
        net = R.PCNet(R.SEED)
        g = torch.Generator().manual_seed(R.SEED + 1000)
        t0 = time.time()
        xs, trs, tes = [], [], []
        for step in range(1, STEPS + 1):
            i = torch.randint(0, len(xt), (R.BS,), generator=g)
            net.learn(xt[i], yc[i], T, ILR, LR_W, R.CLIP)
            if step % MON == 0 or step == STEPS:
                tr2, te2, mabs, mina, meda, n1, n2 = R.evaluate(
                    net, xt, yt, xe, ye, T, ILR)
                el = time.time() - t0
                append(row(kind='STEP', T=T, step=step, train_r2=tr2,
                           test_r2=te2, mean_abs_h=mabs, min_act_rate=mina,
                           med_act_rate=meda, elapsed_s=el,
                           norm_e1=n1, norm_e2=n2))
                xs.append(step)
                trs.append(tr2)
                tes.append(te2)
                print('  step %d/%d train=%.4f test=%.4f mean|h|=%.4f '
                      'act_min=%.3f act_med=%.3f e1=%.4f e2=%.4f (%.1fs)'
                      % (step, STEPS, tr2, te2, mabs, mina, meda, n1, n2, el),
                      flush=True)
        tr2, te2, mabs, mina, meda, n1, n2 = R.evaluate(
            net, xt, yt, xe, ye, T, ILR)
        gate = bool(tr2 >= 0.92 and te2 >= 0.90 and mina >= 0.01 and mabs > 1e-3)
        append(row(kind='FINAL', T=T, step=STEPS, train_r2=tr2, test_r2=te2,
                   mean_abs_h=mabs, min_act_rate=mina, med_act_rate=meda,
                   elapsed_s=time.time() - t0, norm_e1=n1, norm_e2=n2,
                   gate_passed=gate))
        summary.append((T, tr2, te2, mina, mabs, gate))
        traj[T] = (xs, trs, tes)
        print('  FINAL T=%d train=%.4f test=%.4f min_act=%.3f mean|h|=%.4f '
              'gate=%s'
              % (T, tr2, te2, mina, mabs, 'PASS' if gate else 'FAIL'),
              flush=True)

    print('', flush=True)
    print('--- BP same-target reference (MSE, K=20, Adam) ---', flush=True)
    btr, bte = bp_ref(xt, yt, xe, ye)
    append(row(kind='BP', T='BP', step=STEPS, train_r2=btr, test_r2=bte))
    print('  BP train=%.4f test=%.4f   Bayes_ceiling=%.4f'
          % (btr, bte, bayes), flush=True)

    xs = traj[T_LIST[0]][0]
    R.plot_lines(R.OUT / 't_sweep_test_r2.png',
                 'test R2 vs step (per T_train)', xs,
                 {'T=%d' % T: traj[T][2] for T in T_LIST}, 'test R2')
    R.plot_lines(R.OUT / 't_sweep_train_r2.png',
                 'train R2 vs step (per T_train)', xs,
                 {'T=%d' % T: traj[T][1] for T in T_LIST}, 'train R2')

    print('', flush=True)
    print('SUMMARY (T | train_r2 | test_r2 | min_act | mean|h| | gate)',
          flush=True)
    for T, tr2, te2, mina, mabs, gate in summary:
        print('  T=%3d | %.4f | %.4f | %.3f | %.4f | %s'
              % (T, tr2, te2, mina, mabs, 'PASS' if gate else 'FAIL'),
              flush=True)
    print('  BP    | %.4f | %.4f | - | - | reference' % (btr, bte), flush=True)
    print('  BAYES | - | %.4f | - | - | ceiling' % bayes, flush=True)
    print('', flush=True)
    print('saved -> %s' % CSV, flush=True)


if __name__ == '__main__':
    main()
