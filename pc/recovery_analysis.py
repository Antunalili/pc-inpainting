'''H10: recoverable fraction of single-unit deletion loss.

For every hidden unit k of a trained net:
    dL_frozen = MSE(test, delete k, weights frozen) - MSE_base
    dL_opt    = MSE(test, delete k, output layer refit on TRAIN) - MSE_base
    recovery  = (dL_frozen - dL_opt) / dL_frozen

All three MSEs are measured on the test set relative to the trained
network's test MSE.  Refit is least squares on the TRAIN set only; the
output bias is kept fixed and only the weights are refit.

Nets: BP and PC+Adam, seeds 0/1/2 (including seed1 BP, which failed the
resolution gate).  H is the forward hidden activation relu(x W1^T + b1),
the same H the frozen deletion acts on.

Outputs (pc/results/reg):
    recovery.csv            per-unit rows
    recovery_summary.csv    per net/seed stats + correlations
    recovery_aggregate.csv  per net, mean/std over seeds
    recovery.log            incremental text log
    recovery_hist.png       recovery histograms (2 nets x 3 seeds)
'''

import csv

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image, ImageDraw

import reg_pc_sweep as R
import synth_pc_signals as S

SEEDS = (0, 1, 2)
SIGMA = 0.2
BP_LR = 3e-3
BP_STEPS = 6000
PC_STEPS = 3000
PC_ADAM_LR = 1e-2
T_INFER = 200
ILR = 0.02
N_SIG = 4000
NAN_DL = 1e-6
HI = 0.8
LO = 0.2

UNIT_CSV = R.OUT / 'recovery.csv'
SUM_CSV = R.OUT / 'recovery_summary.csv'
AGG_CSV = R.OUT / 'recovery_aggregate.csv'
LOG = R.OUT / 'recovery.log'
PNG = R.OUT / 'recovery_hist.png'

UNIT_FIELDS = ['seed', 'net', 'unit_id', 'dL_frozen', 'dL_opt', 'recovery',
               'U_flux', 'h_rms', 'w']
SUM_FIELDS = ['net', 'seed', 'n_units', 'n_valid', 'n_nan',
              'rec_median', 'rec_q25', 'rec_q75', 'n_gt08', 'n_lt02',
              'frac_gt08', 'frac_lt02', 'base_mse', 'refit_full_mse',
              'delta_full', 'rho_flux_frozen', 'rho_flux_opt', 'rho_rank']
AGG_FIELDS = ['net', 'rec_median_mean', 'rec_median_std',
              'frac_gt08_mean', 'frac_gt08_std', 'frac_lt02_mean',
              'frac_lt02_std', 'rho_flux_frozen_mean', 'rho_flux_frozen_std',
              'rho_flux_opt_mean', 'rho_flux_opt_std',
              'rho_rank_mean', 'rho_rank_std', 'delta_full_mean',
              'delta_full_std']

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
            w.writerow({k: ('{:.12g}'.format(v) if isinstance(v, float) else v)
                        for k, v in row.items()})


def train_bp(seed, xt, yt):
    torch.manual_seed(seed)
    m = torch.nn.Sequential(torch.nn.Linear(R.DIN, R.K), torch.nn.ReLU(),
                            torch.nn.Linear(R.K, 1))
    opt = torch.optim.Adam(m.parameters(), lr=BP_LR)
    g = torch.Generator().manual_seed(1000 + seed)
    yc = yt.view(-1, 1)
    for _ in range(BP_STEPS):
        i = torch.randint(0, len(xt), (R.BS,), generator=g)
        opt.zero_grad()
        F.mse_loss(m(xt[i]), yc[i]).backward()
        opt.step()
    return m[0].weight, m[0].bias, m[2].weight, m[2].bias


def pc_grads(net, x, y, T, ilr):
    h, z2, e1, e2, z1, _ = net.infer(x, y, T, ilr)
    d1 = e1 * (z1 > 0).float()
    n = x.shape[0]
    return (2.0 * (d1.T @ x) / n, 2.0 * d1.mean(0),
            2.0 * (e2.T @ h) / n, 2.0 * e2.mean(0))


def train_pc(seed, xt, yc):
    net = R.PCNet(seed)
    ps = [net.W1, net.b1, net.W2, net.b2]
    opt = torch.optim.Adam(ps, lr=PC_ADAM_LR)
    g = torch.Generator().manual_seed(1000 + seed)
    for _ in range(PC_STEPS):
        i = torch.randint(0, len(xt), (R.BS,), generator=g)
        gs = pc_grads(net, xt[i], yc[i], T_INFER, ILR)
        opt.zero_grad()
        for p, gg in zip(ps, gs):
            p.grad = -gg
        opt.step()
    return net.W1, net.b1, net.W2, net.b2


def hidden(W1, b1, x):
    return F.relu(x @ W1.T + b1)


def run_net(name, seed, W1, b1, W2, b2, xt, yt, xe, ye):
    with torch.no_grad():
        Htr = hidden(W1, b1, xt).cpu().numpy().astype(np.float64)
        Hte = hidden(W1, b1, xe).cpu().numpy().astype(np.float64)
    w = W2.detach().cpu().numpy().astype(np.float64).reshape(-1)
    b = float(b2.detach().cpu().numpy().reshape(-1)[0])
    ytr = yt.cpu().numpy().astype(np.float64).reshape(-1)
    yte = ye.cpu().numpy().astype(np.float64).reshape(-1)
    K = Htr.shape[1]

    pred0 = Hte @ w + b
    base_mse = float(((pred0 - yte) ** 2).mean())

    dL_frozen = np.empty(K, dtype=np.float64)
    for k in range(K):
        wd = w.copy()
        wd[k] = 0.0
        dL_frozen[k] = float(((Hte @ wd + b - yte) ** 2).mean()) - base_mse

    rhs = ytr - b
    w_full, *_ = np.linalg.lstsq(Htr, rhs, rcond=None)
    refit_full_mse = float(((Hte @ w_full + b - yte) ** 2).mean())

    dL_opt = np.empty(K, dtype=np.float64)
    for k in range(K):
        Hk = np.delete(Htr, k, axis=1)
        wk, *_ = np.linalg.lstsq(Hk, rhs, rcond=None)
        Htek = np.delete(Hte, k, axis=1)
        dL_opt[k] = float(((Htek @ wk + b - yte) ** 2).mean()) - base_mse

    with np.errstate(divide='ignore', invalid='ignore'):
        recovery = (dL_frozen - dL_opt) / dL_frozen
    recovery = np.where(dL_frozen >= NAN_DL, recovery, np.nan)

    hs = Htr[:N_SIG]
    absmean = np.abs(hs).mean(axis=0)
    h_rms = np.sqrt((hs ** 2).mean(axis=0))
    U_flux = absmean * np.abs(w)

    rows = []
    for k in range(K):
        rows.append({'seed': seed, 'net': name, 'unit_id': k,
                     'dL_frozen': float(dL_frozen[k]),
                     'dL_opt': float(dL_opt[k]),
                     'recovery': float(recovery[k]),
                     'U_flux': float(U_flux[k]),
                     'h_rms': float(h_rms[k]), 'w': float(w[k])})
    append_rows(UNIT_CSV, UNIT_FIELDS, rows)

    fin = recovery[np.isfinite(recovery)]
    n_valid = int(fin.size)
    n_nan = int(K - n_valid)
    rec_med = float(np.median(fin)) if n_valid else float('nan')
    rec_q25 = float(np.percentile(fin, 25)) if n_valid else float('nan')
    rec_q75 = float(np.percentile(fin, 75)) if n_valid else float('nan')
    n_gt08 = int((fin > HI).sum())
    n_lt02 = int((fin < LO).sum())
    frac_gt08 = n_gt08 / n_valid if n_valid else float('nan')
    frac_lt02 = n_lt02 / n_valid if n_valid else float('nan')

    rho_ff = float(S.spearman(U_flux, dL_frozen))
    rho_fo = float(S.spearman(U_flux, dL_opt))
    rho_rk = float(S.spearman(dL_frozen, dL_opt))

    summ = {'net': name, 'seed': seed, 'n_units': K, 'n_valid': n_valid,
            'n_nan': n_nan, 'rec_median': rec_med, 'rec_q25': rec_q25,
            'rec_q75': rec_q75, 'n_gt08': n_gt08, 'n_lt02': n_lt02,
            'frac_gt08': frac_gt08, 'frac_lt02': frac_lt02,
            'base_mse': base_mse, 'refit_full_mse': refit_full_mse,
            'delta_full': refit_full_mse - base_mse,
            'rho_flux_frozen': rho_ff, 'rho_flux_opt': rho_fo,
            'rho_rank': rho_rk}

    log('')
    log('--- %s seed=%d ---' % (name, seed))
    log('  base_mse=%.6e  refit_full_mse=%.6e  delta_full=%+.3e'
        % (base_mse, refit_full_mse, refit_full_mse - base_mse))
    log('  recovery median=%.3f  q25=%.3f  q75=%.3f  valid=%d  nan=%d'
        % (rec_med, rec_q25, rec_q75, n_valid, n_nan))
    log('  recovery >%.1f: %d (%.1f%%)   <%.1f: %d (%.1f%%)'
        % (HI, n_gt08, 100.0 * frac_gt08, LO, n_lt02, 100.0 * frac_lt02))
    log('  rho(U_flux, dL_frozen)=%+.3f  rho(U_flux, dL_opt)=%+.3f  '
        'rho(dL_frozen, dL_opt)=%+.3f' % (rho_ff, rho_fo, rho_rk))
    if n_nan:
        nan_ids = [int(k) for k in range(K) if not np.isfinite(recovery[k])]
        log('  NaN recovery units (dL_frozen<%.0e): %s' % (NAN_DL, nan_ids))
    log('  dL_frozen min/med/max=%.3e/%.3e/%.3e  '
        'dL_opt min/med/max=%.3e/%.3e/%.3e'
        % (dL_frozen.min(), np.median(dL_frozen), dL_frozen.max(),
           dL_opt.min(), np.median(dL_opt), dL_opt.max()))
    log('  ascii histogram (recovery, 10 bins):')
    if n_valid:
        lo = min(float(fin.min()), -0.2)
        hi = max(float(fin.max()), 1.2)
        edges = np.linspace(lo, hi, 11)
        cnt, _ = np.histogram(fin, bins=edges)
        mx = max(int(cnt.max()), 1)
        for i in range(10):
            bar = '#' * int(round(40.0 * cnt[i] / mx))
            log('    [%+.2f,%+.2f) %3d %s'
                % (edges[i], edges[i + 1], int(cnt[i]), bar))

    return summ, recovery


def draw_hist(panels, path):
    pw, ph = 360, 280
    W, H = pw * 3, ph * 2
    img = Image.new('RGB', (W, H), 'white')
    d = ImageDraw.Draw(img)
    allv = [v for _, vals in panels for v in vals if np.isfinite(v)]
    lo = min(min(allv), -0.2) if allv else -0.2
    hi = max(max(allv), 1.2) if allv else 1.2
    edges = np.linspace(lo, hi, 16)
    for idx, (title, vals) in enumerate(panels):
        r, c = divmod(idx, 3)
        x0, y0 = c * pw, r * ph
        d.text((x0 + 8, y0 + 6), title, fill='black')
        fin = np.asarray([v for v in vals if np.isfinite(v)])
        if fin.size:
            cnt, _ = np.histogram(fin, bins=edges)
            mx = max(int(cnt.max()), 1)
            bx0, by0 = x0 + 34, y0 + 34
            bw, bh = pw - 50, ph - 74
            n = len(cnt)
            barw = bw / n
            for i in range(n):
                hgt = bh * cnt[i] / mx
                xa = bx0 + i * barw
                d.rectangle([xa + 1, by0 + bh - hgt, xa + barw - 1,
                             by0 + bh], fill=(60, 110, 180))
            d.line([bx0, by0 + bh, bx0 + bw, by0 + bh], fill='black')
            d.text((bx0, by0 + bh + 4), '%+.2f' % edges[0], fill='black')
            d.text((bx0 + bw - 28, by0 + bh + 4), '%+.2f' % edges[-1],
                   fill='black')
            d.text((bx0, by0 + 14), 'n=%d' % fin.size, fill='black')
    img.save(path)


def mean_std(vals):
    a = np.asarray(vals, dtype=np.float64)
    a = a[np.isfinite(a)]
    if a.size == 0:
        return float('nan'), float('nan')
    second = float(a.std(ddof=1)) if a.size > 1 else 0.0
    return float(a.mean()), second


def main():
    torch.set_num_threads(8)
    R.SIGMA = SIGMA
    write_header(UNIT_CSV, UNIT_FIELDS)
    write_header(SUM_CSV, SUM_FIELDS)
    write_header(AGG_CSV, AGG_FIELDS)

    data = R.build_data()
    xt = torch.from_numpy(data['xtr'])
    yt = torch.from_numpy(data['ytr']).float()
    xe = torch.from_numpy(data['xte'])
    ye = torch.from_numpy(data['yte']).float()
    yc = yt.view(-1, 1)

    log('=== H10 recoverable fraction (sigma=%.2f) ===' % SIGMA)
    log('Bayes test R^2=%.4f  K=%d  N_train=%d  N_test=%d  seeds=%s'
        % (data['bayes_test_r2'], R.K, R.N_TRAIN, R.N_TEST, str(SEEDS)))
    log('recovery=(dL_frozen-dL_opt)/dL_frozen ; refit on TRAIN, eval on TEST')
    log('recovery undefined (NaN) when dL_frozen < %.0e' % NAN_DL)

    summaries = []
    panels = []
    for name in ('BP', 'PC_ADAM'):
        for seed in SEEDS:
            if name == 'BP':
                W1, b1, W2, b2 = train_bp(seed, xt, yt)
            else:
                W1, b1, W2, b2 = train_pc(seed, xt, yc)
            summ, rec = run_net(name, seed, W1, b1, W2, b2, xt, yt, xe, ye)
            summaries.append(summ)
            panels.append(('%s seed=%d' % (name, seed), rec))
            append_rows(SUM_CSV, SUM_FIELDS, [summ])

    draw_hist(panels, PNG)

    log('')
    log('=== aggregate over seeds (mean +- std) ===')
    agg_rows = []
    for name in ('BP', 'PC_ADAM'):
        rr = [s for s in summaries if s['net'] == name]
        mm = mean_std([s['rec_median'] for s in rr])
        f8 = mean_std([s['frac_gt08'] for s in rr])
        f2 = mean_std([s['frac_lt02'] for s in rr])
        rf = mean_std([s['rho_flux_frozen'] for s in rr])
        ro = mean_std([s['rho_flux_opt'] for s in rr])
        rk = mean_std([s['rho_rank'] for s in rr])
        df = mean_std([s['delta_full'] for s in rr])
        agg_rows.append({'net': name, 'rec_median_mean': mm[0],
                         'rec_median_std': mm[1],
                         'frac_gt08_mean': f8[0], 'frac_gt08_std': f8[1],
                         'frac_lt02_mean': f2[0], 'frac_lt02_std': f2[1],
                         'rho_flux_frozen_mean': rf[0],
                         'rho_flux_frozen_std': rf[1],
                         'rho_flux_opt_mean': ro[0],
                         'rho_flux_opt_std': ro[1],
                         'rho_rank_mean': rk[0], 'rho_rank_std': rk[1],
                         'delta_full_mean': df[0],
                         'delta_full_std': df[1]})
        log('  %-8s rec_med=%.3f+-%.3f  >0.8=%.2f+-%.2f  <0.2=%.2f+-%.2f  '
            'rho_ff=%+.3f+-%.3f  rho_fo=%+.3f+-%.3f  rho_rank=%+.3f+-%.3f  '
            'delta_full=%+.3e+-%.3e'
            % (name, mm[0], mm[1], f8[0], f8[1], f2[0], f2[1],
               rf[0], rf[1], ro[0], ro[1], rk[0], rk[1], df[0], df[1]))
    append_rows(AGG_CSV, AGG_FIELDS, agg_rows)

    log('')
    log('=== total table ===')
    log('net/seed   | rec_med | >0.8 frac | rho(U_flux,frozen) | '
        'rho(U_flux,opt) | rho(frozen,opt)')
    for s in summaries:
        log('%-9s %d | %6.3f  | %9.2f | %+17.3f | %+14.3f | %+14.3f'
            % (s['net'], s['seed'], s['rec_median'], s['frac_gt08'],
               s['rho_flux_frozen'], s['rho_flux_opt'], s['rho_rank']))

    log('')
    log('saved -> %s' % UNIT_CSV)
    log('saved -> %s' % SUM_CSV)
    log('saved -> %s' % AGG_CSV)
    log('saved -> %s' % PNG)
    _logf.close()


if __name__ == '__main__':
    main()
