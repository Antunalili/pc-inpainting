"""Finite-difference checks for the group-B implementation of pc_meta_pcn.

T1  the settling direction used in code equals the gradient of the *stopped*
    objective J = 1/2 sum_k ||d_k - g_k(d_{k+1})||^2 with the inner d_{k+1}
    frozen, summed over the batch (the same convention group A uses).
T2  the settled point is a zero of that direction.
T3  autograd on the unrolled meta-PE loss matches finite differences of L
    with respect to every weight and bias tensor.
T4  normalise() gives std = 1/(sqrt(m)+sqrt(n)) for hidden layers and leaves
    the linear output layer untouched.

Writes _p8_selfcheck.txt.
"""
import traceback

import numpy as np
import torch

import pc_meta_pcn as m

torch.set_default_dtype(torch.float64)
out = []


def line(s):
    out.append(s)
    print(s)


def build(dims, seed=0):
    g = torch.Generator().manual_seed(seed)
    Ws, bs = [], []
    for j in range(len(dims) - 1):
        Ws.append((torch.randn(dims[j + 1], dims[j], generator=g) *
                   (1.0 / np.sqrt(dims[j]))).requires_grad_(True))
        bs.append((0.01 * torch.randn(dims[j + 1], generator=g)
                   ).requires_grad_(True))
    return Ws, bs


def J_sum_stopped(zlist, c, Y, Ws, nz, zref, n):
    """0.5 * sum over batch of ||d_k - g_k(d_{k+1}^ref)||^2, summed over k."""
    dz = [zlist[k] - c[k] for k in range(nz)]
    dr = [zref[k] - c[k] for k in range(nz)]
    dLr = Y - c[nz]
    tot = 0.0
    for k in range(nz):
        src = dr[k + 1] if k + 1 < nz else dLr
        if k < nz - 1:
            gk = (src * (1.0 - c[k + 1] ** 2)) @ Ws[k + 1]
        else:
            gk = src @ Ws[k + 1]
        tot = tot + 0.5 * ((dz[k] - gk) ** 2).sum()
    return tot


def run():
    dims = [5, 4, 3, 2]
    L = len(dims)
    nz = L - 2
    n = 3

    # ---------------------------------------------------------------- T1 --
    Ws, bs = build(dims, seed=0)
    X = torch.randn(n, dims[0])
    Y = torch.randn(n, dims[-1])
    c = [t.detach() for t in m.forward_B(Ws, bs, X)]
    z0 = [c[k] + 0.05 * torch.randn(c[k].shape) for k in range(nz)]

    d = [z0[k] - c[k] for k in range(nz)] + [Y - c[nz]]
    impl = [d[k] - m._g(Ws, c, d, k, nz) for k in range(nz)]

    eps = 1e-6
    worst = 0.0
    for k in range(nz):
        num = torch.zeros_like(z0[k])
        for i in range(z0[k].shape[0]):
            for j in range(z0[k].shape[1]):
                zp = [t.clone() for t in z0]
                zm = [t.clone() for t in z0]
                zp[k][i, j] += eps
                zm[k][i, j] -= eps
                fp = J_sum_stopped(zp, c, Y, Ws, nz, z0, n)
                fm = J_sum_stopped(zm, c, Y, Ws, nz, z0, n)
                num[i, j] = (fp - fm) / (2 * eps)
        scale = num.abs().max().item()
        if scale > 1e-12:
            worst = max(worst, (impl[k] - num).abs().max().item() / scale)
    line('T1 settling direction vs FD of J (stopped, batch-summed): '
         'rel err %.3e  %s' % (worst, 'PASS' if worst < 1e-6 else 'FAIL'))

    # ---------------------------------------------------------------- T4 --
    Wn, bn = build(dims, seed=2)
    last_before = Wn[-1].detach().clone()
    m.normalise(Wn)
    stds = [float(W.std(unbiased=False)) for W in Wn]
    want = [1.0 / (np.sqrt(W.shape[0]) + np.sqrt(W.shape[1]))
            for W in Wn]
    std_err = max(abs(stds[j] - want[j]) for j in range(len(Wn) - 1))
    sn = [float(torch.linalg.matrix_norm(W, 2)) for W in Wn]
    untouched = float((Wn[-1].detach() - last_before).abs().max()) == 0.0
    line('T4 std err hidden %.3e   spectral %s   output untouched %s   %s'
         % (std_err, ' / '.join('%.3f' % s for s in sn),
            'YES' if untouched else 'NO',
            'PASS' if (std_err < 1e-12 and untouched) else 'FAIL'))

    # ---------------------------------------------------------------- T3 --
    Ws2, bs2 = build(dims, seed=1)
    Xb = torch.randn(4, dims[0])
    Yb = torch.randn(4, dims[-1])
    T, eta = 3, 0.05

    def loss_of(W_, b_):
        z, c_, d_, J, _ = m.meta_settle(W_, b_, Xb, Yb, T, eta)
        tot = 0.0
        for k in range(nz):
            tot = tot + ((z[k] - c_[k]) ** 2).sum()
        return 0.5 * tot / Xb.shape[0]

    z, c3, d3, J3, _ = m.meta_settle(Ws2, bs2, Xb, Yb, T, eta)
    loss = 0.0
    for k in range(nz):
        loss = loss + ((z[k] - c3[k]) ** 2).sum()
    loss = 0.5 * loss / Xb.shape[0]
    loss.backward()

    eps_w = 1e-6
    worstd = 0.0
    for p in Ws2 + bs2:
        num = torch.zeros_like(p)
        flat = num.reshape(-1)
        pv = p.detach().reshape(-1)
        for idx in range(pv.numel()):
            old = pv[idx].item()
            pv[idx] = old + eps_w
            fp = float(loss_of(Ws2, bs2))
            pv[idx] = old - eps_w
            fm = float(loss_of(Ws2, bs2))
            pv[idx] = old
            flat[idx] = (fp - fm) / (2 * eps_w)
        an = p.grad.detach()
        scale = num.abs().max().item()
        if scale > 1e-12:
            worstd = max(worstd, (an - num).abs().max().item() / scale)
    line('T3 autograd dL/dtheta vs FD: rel err %.3e  %s'
         % (worstd, 'PASS' if worstd < 1e-6 else 'FAIL'))

    # ---------------------------------------------------------------- T2 --
    Ws3, bs3 = build(dims, seed=3)
    X3 = torch.randn(2, dims[0])
    Y3 = torch.randn(2, dims[-1])
    res = []
    for Tn in (100, 1000, 10000, 100000):
        z3, c2, d2, J2, _ = m.meta_settle(Ws3, bs3, X3, Y3, Tn, 1e-3)
        dd = [z3[k] - c2[k] for k in range(nz)] + [Y3 - c2[nz]]
        gg = [dd[k] - m._g(Ws3, c2, dd, k, nz) for k in range(nz)]
        res.append(max(float(g.abs().max()) for g in gg))
    mono = all(res[i + 1] <= res[i] for i in range(len(res) - 1))
    line('T2 residual vs steps %s   monotone %s   %s'
         % (' / '.join('%.2e' % r for r in res),
            'YES' if mono else 'NO',
            'PASS' if (mono and res[-1] < res[0]) else 'FAIL'))

    # ---------------------------------------------------------------- T0 --
    for name, dd_ in m.DIMS.items():
        line('T0 %-10s dims %-28s params %d'
             % (name, str(dd_), m.param_count(dd_)))


if __name__ == '__main__':
    try:
        run()
    except Exception:
        line(traceback.format_exc())
    with open('_p8_selfcheck.txt', 'w', encoding='utf-8') as f:
        f.write('\n'.join(out) + '\n')
