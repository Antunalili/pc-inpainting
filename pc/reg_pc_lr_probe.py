"""Supplementary probe: is PC's gap due to inference T or weight-step size?

The main T-sweep showed T in {25,50,100,200} is flat (identical R^2), i.e.
with INF_LR=0.1 the hidden dynamics already reach the fixed point by T=25.
Here we hold T=25 (converged) and vary the weight update:
    plain SGD lr_w in {0.03, 0.1, 0.3}
    Adam on the same local PC gradients, lr in {1e-3, 3e-3}
Same data/model/steps=3000 as the main sweep. Appends rows to
results/reg/sweep_summary.csv with kind=LRPROBE.
"""

import time

import torch
import torch.nn.functional as F

import reg_pc_sweep as R


T = 25
STEPS = 3000


def grads(net, x, y, T, ilr):
    h, z2, e1, e2, z1, _ = net.infer(x, y, T, ilr)
    d1 = e1 * (z1 > 0).float()
    n = x.shape[0]
    return (2.0 * (d1.T @ x) / n, 2.0 * d1.mean(0),
            2.0 * (e2.T @ h) / n, 2.0 * e2.mean(0))


def run_sgd(net, xt, yt_c, lr_w, g):
    for _ in range(STEPS):
        idx = torch.randint(0, len(xt), (R.BS,), generator=g)
        net.learn(xt[idx], yt_c[idx], T, R.INF_LR, lr_w, R.CLIP)


def run_adam(net, xt, yt_c, lr, g):
    ps = [net.W1, net.b1, net.W2, net.b2]
    opt = torch.optim.Adam(ps, lr=lr)
    for _ in range(STEPS):
        idx = torch.randint(0, len(xt), (R.BS,), generator=g)
        gs = grads(net, xt[idx], yt_c[idx], T, R.INF_LR)
        opt.zero_grad()
        for p, gr in zip(ps, gs):
            p.grad = -gr
        opt.step()


def main():
    torch.set_num_threads(8)
    data = R.build_data()
    xt = torch.from_numpy(data['xtr'])
    yt = torch.from_numpy(data['ytr']).long().float()
    xe = torch.from_numpy(data['xte'])
    ye = torch.from_numpy(data['yte']).long().float()
    yt_c = yt.view(-1, 1)

    R.log('=== PC learning-rate probe (T=25, converged inference) ===')
    R.log(f'Bayes test R^2 = {data["bayes_test_r2"]:.4f}')

    cfgs = [('sgd', 0.03), ('sgd', 0.1), ('sgd', 0.3),
            ('adam', 1e-3), ('adam', 3e-3), ('adam', 1e-2)]
    for kind, lr in cfgs:
        net = R.PCNet(R.SEED)
        g = torch.Generator().manual_seed(R.SEED + 1000)
        t0 = time.time()
        if kind == 'sgd':
            run_sgd(net, xt, yt_c, lr, g)
        else:
            run_adam(net, xt, yt_c, lr, g)
        tr2, ter2, mabs, minar, medar, ne1, ne2 = R.evaluate(
            net, xt, yt, xe, ye, T, R.INF_LR)
        gate = bool(tr2 >= 0.92 and ter2 >= 0.90 and minar >= 0.01 and mabs > 1e-3)
        R.append_row(R.base_row(
            kind=f'LRPROBE_{kind}_{lr:g}', T=T, step=STEPS,
            train_r2=tr2, test_r2=ter2, mean_abs_h=mabs,
            min_act_rate=minar, med_act_rate=medar,
            elapsed_s=time.time() - t0, norm_e1=ne1, norm_e2=ne2,
            gate_passed=gate))
        R.log(f'  {kind:4s} lr={lr:g}: train_r2={tr2:.4f} test_r2={ter2:.4f} '
              f'min_act={minar:.3f} mean|h|={mabs:.4f} '
              f'gate={"PASS" if gate else "FAIL"}')

    R.log('[done]')


if __name__ == '__main__':
    main()
