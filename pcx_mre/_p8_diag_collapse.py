"""Why does group B collapse?  Three probes, all short.

D1  Does L(theta) depend on the target at all with the spec's loss range?
    Compare the loss and its gradient norm with the output term excluded vs
    included, on a network whose output layer is not degenerate.

D2  Follow the output layer weight norm and the forward R2 over the first
    2000 steps at eta = 0.01 (the setting where A is stable).

D3  Same as D2 with the output term included in L(theta).
"""
import numpy as np
import torch

import pc_meta_pcn as m


def probe_grad(include_out):
    dims = m.DIMS['shallow16']
    rng, Ws, bs = m.init_B(dims, 0)
    X = torch.tensor(np.random.default_rng(1).normal(size=(8, dims[0])))
    Y = torch.tensor(np.random.default_rng(2).normal(size=(8, dims[-1])))
    z, c, d, J, _ = m.meta_settle(Ws, bs, X, Y, 20, 0.01)
    nz = len(dims) - 2
    dl = [z[k] - c[k] for k in range(nz)]
    if include_out:
        dl = dl + [Y - c[nz]]
    loss = 0.5 * sum((t ** 2).sum() for t in dl) / X.shape[0]
    loss.backward()
    gn = [float(p.grad.norm()) for p in Ws + bs]
    return float(loss), gn, [float(torch.linalg.matrix_norm(W, 2)) for W in Ws]


def trace_curve(include_out, eta, steps=2000):
    adm, xt, xne, xe, xne_test, ym = m.load_data()
    dims = m.DIMS['shallow16']
    nz = len(dims) - 2
    rng, Ws, bs = m.init_B(dims, 0)
    opt = torch.optim.AdamW(Ws + bs, lr=m.LR, weight_decay=m.WD)
    Xa, Ya = xt, xne - ym
    n = len(Xa)
    rows = []
    for it in range(1, steps + 1):
        idx = rng.integers(0, n, m.BATCH)
        X = torch.tensor(Xa[idx])
        Y = torch.tensor(Ya[idx])
        z, c, d, J, _ = m.meta_settle(Ws, bs, X, Y, 20, eta)
        dl = [z[k] - c[k] for k in range(nz)]
        if include_out:
            dl = dl + [Y - c[nz]]
        loss = 0.5 * sum((t ** 2).sum() for t in dl) / X.shape[0]
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        m.normalise(Ws)
        if it % 200 == 0:
            with torch.no_grad():
                pv = m.forward_B(Ws, bs, torch.tensor(xe))[-1]
                r2 = m.pooled_r2(pv.numpy() + ym, xne_test, ym)
            rows.append((it, float(loss), r2,
                         float(torch.linalg.matrix_norm(Ws[-1], 2)),
                         float(Ws[-1].abs().mean())))
    return rows


def show(tag, rows):
    print(tag)
    print('   step      loss       R2      ||W_out||2   |W_out|mean')
    for it, ls, r2, wn, wm in rows:
        print('  %5d  %9.4f  %8.4f    %8.4f     %8.5f'
              % (it, ls, r2, wn, wm))


def main():
    for inc in (False, True):
        loss, gn, wn = probe_grad(inc)
        print('D1 include_out=%s  loss %.4f  |dL/dW| = %s'
              % (inc, loss, ' '.join('%.3e' % g for g in gn)))
        print('   spectral %s' % ' '.join('%.3f' % v for v in wn))

    adm, xt, xne, xe, xne_test, ym = m.load_data()
    print('P0 %.6f %.6f %.6f %.6f' % (adm['p0_1'], adm['p0_2'],
                                      adm['ar1'], adm['oracle']))
    show('D2 spec loss (output excluded), eta=0.01',
         trace_curve(False, 0.01))
    show('D3 output included, eta=0.01', trace_curve(True, 0.01))
    show('D4 output included, eta=0.2', trace_curve(True, 0.2))


if __name__ == '__main__':
    main()
