'''Analytic verification of the single-unit deletion effect (task 1).

Model: single hidden layer, linear scalar output
    y = sum_i h_i w_i ,   L = (y - t)^2
Deleting unit k gives y' = y - h_k w_k, so per sample
    dL = (h_k w_k)^2 - h_k * dL/dh_k
and over a batch
    E[dL] = w_k^2 E[h_k^2] - 2 w_k E[h_k e],   e = y - t.

Predictors (all K units, test set):
    P_exact   = w^2 mean(h^2) - 2 w mean(h e)
    P_rms     = w^2 mean(h^2)
    P_flux_sq = (mean|h|)^2 w^2
    P_sal     = |2 w mean(h e)|

measured_k = MSE(delete k) - MSE(base), MSE over the test set.

h, e, w come from the same forward pass the deletion uses, so P_exact must
reproduce measured up to floating point.  The scientific content is how well
the cheaper predictors (P_rms vs P_flux_sq) track it.

Outputs (under pc/results/reg):
    analytic_deletion.csv   per-unit rows (both nets)
    analytic_summary.csv    per-predictor fit/rank metrics
    analytic_deletion.log   incremental text log
    analytic_check.png      measured vs P_exact, y=x line
'''

import csv

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image, ImageDraw

import reg_pc_sweep as R
import synth_pc_signals as S

SIGMA = 0.2
BP_LR = 3e-3
BP_STEPS = 6000
PC_STEPS = 3000
PC_ADAM_LR = 1e-2
T_INFER = 200
ILR = 0.02
TOP_K = 5

OUT = R.OUT
CSV = OUT / 'analytic_deletion.csv'
SUM_CSV = OUT / 'analytic_summary.csv'
LOG = OUT / 'analytic_deletion.log'
PNG = OUT / 'analytic_check.png'

UNIT_FIELDS = ['net', 'unit', 'w', 'mean_h2', 'mean_abs_h', 'mean_h_e',
               'var_h', 'measured_dmse', 'pred_exact', 'pred_rms',
               'pred_flux_sq', 'pred_sal', 'resid_exact']
SUM_FIELDS = ['net', 'predictor', 'pearson_r2', 'slope', 'intercept',
              'spearman', 'auc', 'resid_mean', 'resid_std', 'resid_maxabs']

_logf = open(LOG, 'w', encoding='utf-8')


def log(msg=''):
    print(msg, flush=True)
    _logf.write(str(msg) + chr(10))
    _logf.flush()


def write_header(path, fields):
    with open(path, 'w', newline='', encoding='utf-8') as f:
        csv.DictWriter(f, fieldnames=fields).writeheader()


def append_rows(path, fields, rows):
    with open(path, 'a', newline='', encoding='utf-8') as f:
        w = csv.DictWriter(f, fieldnames=fields)
        for row in rows:
            w.writerow({k: ('{:.10g}'.format(v) if isinstance(v, float) else v)
                        for k, v in row.items()})


def train_bp(xt, yt, xe, ye):
    torch.manual_seed(0)
    m = torch.nn.Sequential(torch.nn.Linear(R.DIN, R.K), torch.nn.ReLU(),
                            torch.nn.Linear(R.K, 1))
    opt = torch.optim.Adam(m.parameters(), lr=BP_LR)
    g = torch.Generator().manual_seed(1000)
    yc = yt.view(-1, 1)
    for _ in range(BP_STEPS):
        i = torch.randint(0, len(xt), (R.BS,), generator=g)
        opt.zero_grad()
        F.mse_loss(m(xt[i]), yc[i]).backward()
        opt.step()
    with torch.no_grad():
        tr2 = R.r2_torch(m(xt), yt)
        te2 = R.r2_torch(m(xe), ye)
    return (m[0].weight.detach().clone(), m[0].bias.detach().clone(),
            m[2].weight.detach().clone(), m[2].bias.detach().clone(), tr2, te2)


def pc_grads(net, x, y, T, ilr):
    h, z2, e1, e2, z1, _ = net.infer(x, y, T, ilr)
    d1 = e1 * (z1 > 0).float()
    n = x.shape[0]
    return (2.0 * (d1.T @ x) / n, 2.0 * d1.mean(0),
            2.0 * (e2.T @ h) / n, 2.0 * e2.mean(0))


def train_pc_adam(xt, yc, xe, ye):
    net = R.PCNet(R.SEED)
    ps = [net.W1, net.b1, net.W2, net.b2]
    opt = torch.optim.Adam(ps, lr=PC_ADAM_LR)
    g = torch.Generator().manual_seed(R.SEED + 1000)
    for _ in range(PC_STEPS):
        i = torch.randint(0, len(xt), (R.BS,), generator=g)
        gs = pc_grads(net, xt[i], yc[i], T_INFER, ILR)
        opt.zero_grad()
        for p, gg in zip(ps, gs):
            p.grad = -gg
        opt.step()
    tr2 = R.r2_torch(net.forward(xt), yc.view(-1))
    te2 = R.r2_torch(net.forward(xe), ye)
    return net, tr2, te2


def forward_parts(W1, b1, W2, b2, x):
    z1 = x @ W1.T + b1
    h = F.relu(z1)
    y = h @ W2.T + b2
    return h, y


def eval_predictor(pred, meas, ess):
    pred = np.asarray(pred, dtype=np.float64)
    meas = np.asarray(meas, dtype=np.float64)
    X = np.column_stack([np.ones_like(pred), pred])
    coef, *_ = np.linalg.lstsq(X, meas, rcond=None)
    a, b = float(coef[0]), float(coef[1])
    fit = X @ coef
    ss_res = float(((meas - fit) ** 2).sum())
    ss_tot = float(((meas - meas.mean()) ** 2).sum())
    r2fit = 1.0 - ss_res / ss_tot if ss_tot > 0 else float('nan')
    r = S.pearson(pred, meas)
    sp = S.spearman(pred, meas)
    auc = S.auc_score(pred, ess)
    resid = meas - pred
    return {'pearson_r2': float(r * r), 'slope': b, 'intercept': a,
            'r2_fit': float(r2fit), 'spearman': float(sp), 'auc': float(auc),
            'resid_mean': float(resid.mean()),
            'resid_std': float(resid.std(ddof=1)),
            'resid_maxabs': float(np.abs(resid).max())}


def analytic_net(name, W1, b1, W2, b2, x, t):
    h, y = forward_parts(W1, b1, W2, b2, x)
    t = t.view(-1, 1)
    with torch.no_grad():
        base = float(((y - t) ** 2).mean())
        h_np = h.cpu().numpy().astype(np.float64)
        e_np = (y - t).cpu().numpy().astype(np.float64).reshape(-1)
        w = W2.cpu().numpy().astype(np.float64).reshape(-1)
        K = h_np.shape[1]
        meas = np.empty(K, dtype=np.float64)
        for k in range(K):
            W2d = W2.clone()
            W2d[0, k] = 0.0
            y_del = h @ W2d.T + b2
            meas[k] = float(((y_del - t) ** 2).mean()) - base
    h2 = (h_np ** 2).mean(axis=0)
    absmean = np.abs(h_np).mean(axis=0)
    he = (h_np * e_np[:, None]).mean(axis=0)
    var = h_np.var(axis=0)
    p_exact = (w ** 2) * h2 - 2.0 * w * he
    p_rms = (w ** 2) * h2
    p_flux_sq = (absmean ** 2) * (w ** 2)
    p_sal = np.abs(2.0 * w * he)

    order = np.argsort(-meas)
    ess = np.zeros(K, dtype=bool)
    ess[order[:TOP_K]] = True

    rows = []
    for i in range(K):
        rows.append({'net': name, 'unit': i, 'w': float(w[i]),
                     'mean_h2': float(h2[i]), 'mean_abs_h': float(absmean[i]),
                     'mean_h_e': float(he[i]), 'var_h': float(var[i]),
                     'measured_dmse': float(meas[i]),
                     'pred_exact': float(p_exact[i]),
                     'pred_rms': float(p_rms[i]),
                     'pred_flux_sq': float(p_flux_sq[i]),
                     'pred_sal': float(p_sal[i]),
                     'resid_exact': float(meas[i] - p_exact[i])})
    append_rows(CSV, UNIT_FIELDS, rows)

    preds = {'P_exact': p_exact, 'P_rms': p_rms,
             'P_flux_sq': p_flux_sq, 'P_sal': p_sal}
    res = {k: eval_predictor(v, meas, ess) for k, v in preds.items()}
    sum_rows = []
    for k in ('P_exact', 'P_rms', 'P_flux_sq', 'P_sal'):
        m = res[k]
        sum_rows.append({'net': name, 'predictor': k,
                         'pearson_r2': m['pearson_r2'], 'slope': m['slope'],
                         'intercept': m['intercept'], 'spearman': m['spearman'],
                         'auc': m['auc'], 'resid_mean': m['resid_mean'],
                         'resid_std': m['resid_std'],
                         'resid_maxabs': m['resid_maxabs']})
    append_rows(SUM_CSV, SUM_FIELDS, sum_rows)

    log('')
    log('--- %s ---' % name)
    log('  base MSE=%.6f  dMSE min/med/max=%.6f/%.6f/%.6f  top-%d by measured'
        % (base, float(meas.min()), float(np.median(meas)),
           float(meas.max()), TOP_K))
    log('  predictor      PearsonR2   slope   intercept   Spearman    AUC   '
        'resid mean/std/max')
    for k in ('P_exact', 'P_rms', 'P_flux_sq', 'P_sal'):
        m = res[k]
        log('  %-13s %9.4f  %7.4f  %+10.2e  %+9.3f  %.3f   %+.2e/%.2e/%.2e'
            % (k, m['pearson_r2'], m['slope'], m['intercept'],
               m['spearman'], m['auc'], m['resid_mean'],
               m['resid_std'], m['resid_maxabs']))
    log('  rank check: Spearman(P_rms)=%+.3f vs Spearman(P_flux_sq)=%+.3f ; '
        'Spearman(P_rms,P_flux_sq)=%+.3f'
        % (res['P_rms']['spearman'], res['P_flux_sq']['spearman'],
           S.spearman(p_rms, p_flux_sq)))
    return res, p_exact, meas


def plot_check(path, panels):
    W, H = 1240, 640
    img = Image.new('RGB', (W, H), 'white')
    d = ImageDraw.Draw(img)
    n = len(panels)
    pw = W // n
    for idx, (name, xv, yv) in enumerate(panels):
        ox = idx * pw
        x0, x1 = ox + 95, ox + pw - 45
        y0, y1 = 65, H - 95
        d.rectangle([x0, y0, x1, y1], outline='black')
        allv = np.concatenate([np.asarray(xv), np.asarray(yv)])
        lo = float(allv.min())
        hi = float(allv.max())
        if hi - lo < 1e-12:
            hi = lo + 1.0
        pad = 0.08 * (hi - lo)
        lo, hi = lo - pad, hi + pad

        def sx(v):
            return x0 + (x1 - x0) * (v - lo) / (hi - lo)

        def sy(v):
            return y1 - (y1 - y0) * (v - lo) / (hi - lo)

        d.line([(sx(lo), sy(lo)), (sx(hi), sy(hi))], fill='#888888', width=1)
        for a, b in zip(xv, yv):
            d.ellipse([sx(a) - 4, sy(b) - 4, sx(a) + 4, sy(b) + 4],
                      fill='#1f77b4')
        d.text((x0, 22), name, fill='black')
        d.text((x0, y1 + 14), 'P_exact', fill='black')
        d.text((8, y0), 'measured dMSE', fill='black')
        d.text((x1 - 60, y0 - 18), 'y=x', fill='#888888')
    d.text((95, H - 40), 'grey line: y = x (exact closed form)',
           fill='#444444')
    img.save(path)


def main():
    torch.set_num_threads(8)
    R.SIGMA = SIGMA
    write_header(CSV, UNIT_FIELDS)
    write_header(SUM_CSV, SUM_FIELDS)

    data = R.build_data()
    xt = torch.from_numpy(data['xtr'])
    yt = torch.from_numpy(data['ytr']).float()
    xe = torch.from_numpy(data['xte'])
    ye = torch.from_numpy(data['yte']).float()
    yc = yt.view(-1, 1)

    log('=== analytic deletion verification (sigma=%.2f) ===' % SIGMA)
    log('Bayes test R^2=%.4f  K=%d  test N=%d  dMSE target'
        % (data['bayes_test_r2'], R.K, len(xe)))

    panels = []

    W1, b1, W2, b2, btr, bte = train_bp(xt, yt, xe, ye)
    log('BP      train=%.4f test=%.4f' % (btr, bte))
    res, px, meas = analytic_net('BP', W1, b1, W2, b2, xe, ye)
    panels.append(('BP (seed 0): P_exact vs measured', px, meas))

    pc, ptr, pte = train_pc_adam(xt, yc, xe, ye)
    log('PC+Adam train=%.4f test=%.4f' % (ptr, pte))
    res_pc, px_pc, meas_pc = analytic_net(
        'PC_ADAM', pc.W1, pc.b1, pc.W2, pc.b2, xe, ye)
    panels.append(('PC+Adam: P_exact vs measured', px_pc, meas_pc))

    with torch.no_grad():
        h_inf, z2i, e1i, e2i, z1i, _ = pc.infer(xe, ye.view(-1, 1),
                                                T_INFER, ILR)
    hi = h_inf.cpu().numpy().astype(np.float64)
    e2i = e2i.cpu().numpy().astype(np.float64)
    z1i = z1i.cpu().numpy().astype(np.float64)
    wpc = pc.W2.cpu().numpy().astype(np.float64).reshape(-1)
    infl_flux = np.abs(hi).mean(axis=0) * np.abs(wpc)
    infl_sal = np.abs((e2i * wpc) * (z1i > 0)).mean(axis=0)
    order = np.argsort(-meas_pc)
    ess_pc = np.zeros(R.K, dtype=bool)
    ess_pc[order[:TOP_K]] = True
    mf = eval_predictor(infl_flux, meas_pc, ess_pc)
    ms = eval_predictor(infl_sal, meas_pc, ess_pc)
    log('')
    log('--- PC_ADAM infer-based bridge (vs forward dMSE) ---')
    log('  U_flux_infer     Spearman=%+.3f AUC=%.3f'
        % (mf['spearman'], mf['auc']))
    log('  U_saliency_infer Spearman=%+.3f AUC=%.3f'
        % (ms['spearman'], ms['auc']))

    plot_check(PNG, panels)
    log('')
    log('saved -> %s' % CSV)
    log('saved -> %s' % SUM_CSV)
    log('saved -> %s' % PNG)
    _logf.close()


if __name__ == '__main__':
    main()
