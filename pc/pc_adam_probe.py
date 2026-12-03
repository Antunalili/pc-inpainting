"""Cheap control: PC local gradients + Adam weight update.

Same data/model/steps as the T-sweep (sigma=0.2, K=20, 3000 steps,
T in {25,200}, inf_lr=0.02). Only the weight optimizer changes:
SGD lr_w=0.3 baseline vs Adam lr in {3e-3, 1e-2}.

If Adam-PC reaches BP-level R^2 (BP test R^2 ~ 0.925): hypothesis (A)
(optimizer/step problem). If it stays ~0.86: supports (B) (PC update
direction differs from BP).

Appends LRPROBE rows to results/reg/sweep_summary.csv so the result is
readable even if stdout is lost.

Run: .venv/Scripts/python.exe -u pc/pc_adam_probe.py
"""

import time

import torch

import reg_pc_sweep as R

SIGMA = 0.2
ILR = 0.02
T_LIST = (25, 200)
STEPS = 3000
CFGS = [('sgd', 0.3), ('adam', 3e-3), ('adam', 1e-2)]


def pc_grads(net, x, y, T, ilr):
    h, z2, e1, e2, z1, _ = net.infer(x, y, T, ilr)
    d1 = e1 * (z1 > 0).float()
    n = x.shape[0]
    return (2.0 * (d1.T @ x) / n, 2.0 * d1.mean(0),
            2.0 * (e2.T @ h) / n, 2.0 * e2.mean(0))


def run(net, xt, yc, T, kind, lr, gen):
    ps = [net.W1, net.b1, net.W2, net.b2]
    if kind == 'adam':
        opt = torch.optim.Adam(ps, lr=lr)
        for _ in range(STEPS):
            i = torch.randint(0, len(xt), (R.BS,), generator=gen)
            gs = pc_grads(net, xt[i], yc[i], T, ILR)
            opt.zero_grad()
            for p, g in zip(ps, gs):
                p.grad = -g
            opt.step()
    else:
        for _ in range(STEPS):
            i = torch.randint(0, len(xt), (R.BS,), generator=gen)
            net.learn(xt[i], yc[i], T, ILR, lr, R.CLIP)


def main():
    torch.set_num_threads(8)
    R.SIGMA = SIGMA
    d = R.build_data()
    xt = torch.from_numpy(d['xtr'])
    yt = torch.from_numpy(d['ytr']).float()
    xe = torch.from_numpy(d['xte'])
    ye = torch.from_numpy(d['yte']).float()
    yc = yt.view(-1, 1)
    bayes = d['bayes_test_r2']

    print('=== pc_adam_probe (sigma=%.2f, Bayes test R2=%.4f) ==='
          % (SIGMA, bayes), flush=True)
    print('K=%d steps=%d bs=%d inf_lr=%g  T in %s'
          % (R.K, STEPS, R.BS, ILR, str(T_LIST)), flush=True)

    for T in T_LIST:
        for kind, lr in CFGS:
            net = R.PCNet(R.SEED)
            gen = torch.Generator().manual_seed(R.SEED + 1000)
            t0 = time.time()
            run(net, xt, yc, T, kind, lr, gen)
            tr2, te2, mabs, mina, meda, n1, n2 = R.evaluate(
                net, xt, yt, xe, ye, T, ILR)
            el = time.time() - t0
            rel = te2 / 0.9246 if 0.9246 > 0 else float('nan')
            R.append_row(R.base_row(
                kind='LRPROBE_%s_%g_T%d' % (kind, lr, T), T=T, step=STEPS,
                train_r2=tr2, test_r2=te2, mean_abs_h=mabs,
                min_act_rate=mina, med_act_rate=meda, elapsed_s=el,
                norm_e1=n1, norm_e2=n2, gate_passed=(rel >= 0.90)))
            print('  T=%3d %-4s lr=%-6g train=%.4f test=%.4f '
                  'min_act=%.3f mean|h|=%.4f  rel_to_BP=%.3f  (%.1fs)'
                  % (T, kind, lr, tr2, te2, mina, mabs, rel, el), flush=True)
    print('[done]', flush=True)


if __name__ == '__main__':
    main()
