'''H10b: capacity sweep of the recoverable fraction.

Retrain BP and PC+Adam at hidden width K in (5, 10, 20, 40), seeds 0/1/2,
and recompute the H10 recoverable fraction for every unit:

    dL_frozen = MSE(test, delete k, weights frozen) - MSE_base
    dL_opt    = MSE(test, delete k, output layer refit on TRAIN) - MSE_base
    recovery  = (dL_frozen - dL_opt) / dL_frozen

The point is the trend of the recovery median with K: if K=5 collapses
below 0.3 the tight regime is found; if it stays near 0.8 the redundancy
is a property of the task rather than of the width.

Outputs (pc/results/reg):
    capacity.csv             per-unit rows
    capacity_summary.csv     per net/K/seed stats
    capacity_aggregate.csv   per net/K, mean/std over seeds
    capacity.log             incremental text log
'''

import csv

import numpy as np
import torch
import torch.nn.functional as F

import reg_pc_sweep as R
import synth_pc_signals as S

CAP_K = (5, 10, 20, 40)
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

UNIT_CSV = R.OUT / 'capacity.csv'
SUM_CSV = R.OUT / 'capacity_summary.csv'
AGG_CSV = R.OUT / 'capacity_aggregate.csv'
LOG = R.OUT / 'capacity.log'

UNIT_FIELDS = ['net', 'K', 'seed', 'unit_id', 'dL_frozen', 'dL_opt',
               'recovery', 'U_flux', 'h_rms', 'w']
SUM_FIELDS = ['net', 'K', 'seed', 'n_units', 'n_valid', 'n_nan',
              'rec_median', 'rec_q25', 'rec_q75', 'n_gt08', 'n_lt02',
              'frac_gt08', 'frac_lt02', 'test_r2', 'base_mse',
              'refit_full_mse', 'delta_full', 'rho_flux_frozen',
              'rho_flux_opt', 'rho_rank']
AGG_FIELDS = ['net', 'K', 'rec_median_mean', 'rec_median_std',
              'frac_gt08_mean', 'frac_gt08_std', 'frac_lt02_mean',
              'frac_lt02_std', 'test_r2_mean', 'test_r2_std',
              'delta_full_mean', 'delta_full_std',
              'rho_flux_frozen_mean', 'rho_flux_frozen_std',
              'rho_flux_opt_mean', 'rho_flux_opt_std',
              'rho_rank_mean', 'rho_rank_std']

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


def train_bp(seed, K, xt, yt):
    torch.manual_seed(seed)
    m = torch.nn.Sequential(torch.nn.Linear(R.DIN, K), torch.nn.ReLU(),
                            torch.nn.Linear(K, 1))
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


def train_pc(seed, K, xt, yc):
    net = R.PCNet(seed, k=K)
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


def run_net(name, K, seed, W1, b1, W2, b2, xt, yt, xe, ye):
    with torch.no_grad():
        Htr = hidden(W1, b1, xt).cpu().numpy().astype(np.float64)
        Hte = hidden(W1, b1, xe).cpu().numpy().astype(np.float64)
        pred_net = Hte @ W2.detach().cpu().numpy().astype(np.float64).reshape(-1) \
            + float(b2.detach().cpu().numpy().reshape(-1)[0])
    w = W2.detach().cpu().numpy().astype(np.float64).reshape(-1)
    b = float(b2.detach().cpu().numpy().reshape(-1)[0])
    ytr = yt.cpu().numpy().astype(np.float64).reshape(-1)
    yte = ye.cpu().numpy().astype(np.float64).reshape(-1)
    Kk = Htr.shape[1]

    base_mse = float(((pred_net - yte) ** 2).mean())
    test_r2 = float(R.r2_np(pred_net, yte))

    dL_frozen = np.empty(Kk, dtype=np.float64)
    for k in range(Kk):
        wd = w.copy()
        wd[k] = 0.0
        dL_frozen[k] = float(((Hte @ wd + b - yte) ** 2).mean()) - base_mse

    rhs = ytr - b
    w_full, *_ = np.linalg.lstsq(Htr, rhs, rcond=None)
    refit_full_mse = float(((Hte @ w_full + b - yte) ** 2).mean())

    dL_opt = np.empty(Kk, dtype=np.float64)
    for k in range(Kk):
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
    for k in range(Kk):
        rows.append({'net': name, 'K': K, 'seed': seed, 'unit_id': k,
                     'dL_frozen': float(dL_frozen[k]),
                     'dL_opt': float(dL_opt[k]),
                     'recovery': float(recovery[k]),
                     'U_flux': float(U_flux[k]),
                     'h_rms': float(h_rms[k]), 'w': float(w[k])})
    append_rows(UNIT_CSV, UNIT_FIELDS, rows)

    fin = recovery[np.isfinite(recovery)]
    n_valid = int(fin.size)
    n_nan = int(Kk - n_valid)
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

    summ = {'net': name, 'K': K, 'seed': seed, 'n_units': Kk,
            'n_valid': n_valid, 'n_nan': n_nan, 'rec_median': rec_med,
            'rec_q25': rec_q25, 'rec_q75': rec_q75, 'n_gt08': n_gt08,
            'n_lt02': n_lt02, 'frac_gt08': frac_gt08,
            'frac_lt02': frac_lt02, 'test_r2': test_r2,
            'base_mse': base_mse, 'refit_full_mse': refit_full_mse,
            'delta_full': refit_full_mse - base_mse,
            'rho_flux_frozen': rho_ff, 'rho_flux_opt': rho_fo,
            'rho_rank': rho_rk}

    log('  %-8s K=%2d seed=%d  testR2=%.4f  base=%.4e  delta_full=%+.3e  '
        'rec_med=%.3f (q25=%.3f q75=%.3f)  >0.8=%.0f%%  <0.2=%.0f%%  '
        'rho_ff=%+.3f rho_fo=%+.3f rho_rank=%+.3f'
        % (name, K, seed, test_r2, base_mse, refit_full_mse - base_mse,
           rec_med, rec_q25, rec_q75, 100.0 * frac_gt08,
           100.0 * frac_lt02, rho_ff, rho_fo, rho_rk))
    if n_nan:
        nan_ids = [int(k) for k in range(Kk) if not np.isfinite(recovery[k])]
        log('    NaN recovery units (dL_frozen<%.0e): %s' % (NAN_DL, nan_ids))
    return summ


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

    log('=== H10b capacity sweep (sigma=%.2f) ===' % SIGMA)
    log('Bayes test R^2=%.4f  K in %s  seeds=%s'
        % (data['bayes_test_r2'], str(CAP_K), str(SEEDS)))
    log('recovery=(dL_frozen-dL_opt)/dL_frozen ; refit on TRAIN, eval on TEST')
    log('recovery undefined (NaN) when dL_frozen < %.0e' % NAN_DL)

    summaries = []
    for K in CAP_K:
        for name in ('BP', 'PC_ADAM'):
            log('')
            log('--- %s  K=%d ---' % (name, K))
            for seed in SEEDS:
                if name == 'BP':
                    W1, b1, W2, b2 = train_bp(seed, K, xt, yt)
                else:
                    W1, b1, W2, b2 = train_pc(seed, K, xt, yc)
                summ = run_net(name, K, seed, W1, b1, W2, b2,
                               xt, yt, xe, ye)
                summaries.append(summ)
                append_rows(SUM_CSV, SUM_FIELDS, [summ])

    log('')
    log('=== aggregate over seeds (mean +- std) ===')
    agg_rows = []
    for K in CAP_K:
        for name in ('BP', 'PC_ADAM'):
            rr = [s for s in summaries if s['net'] == name and s['K'] == K]
            mm = mean_std([s['rec_median'] for s in rr])
            f8 = mean_std([s['frac_gt08'] for s in rr])
            f2 = mean_std([s['frac_lt02'] for s in rr])
            t2 = mean_std([s['test_r2'] for s in rr])
            df = mean_std([s['delta_full'] for s in rr])
            rf = mean_std([s['rho_flux_frozen'] for s in rr])
            ro = mean_std([s['rho_flux_opt'] for s in rr])
            rk = mean_std([s['rho_rank'] for s in rr])
            agg_rows.append({'net': name, 'K': K,
                             'rec_median_mean': mm[0],
                             'rec_median_std': mm[1],
                             'frac_gt08_mean': f8[0],
                             'frac_gt08_std': f8[1],
                             'frac_lt02_mean': f2[0],
                             'frac_lt02_std': f2[1],
                             'test_r2_mean': t2[0], 'test_r2_std': t2[1],
                             'delta_full_mean': df[0],
                             'delta_full_std': df[1],
                             'rho_flux_frozen_mean': rf[0],
                             'rho_flux_frozen_std': rf[1],
                             'rho_flux_opt_mean': ro[0],
                             'rho_flux_opt_std': ro[1],
                             'rho_rank_mean': rk[0],
                             'rho_rank_std': rk[1]})
            log('  %-8s K=%2d  rec_med=%.3f+-%.3f  >0.8=%.2f+-%.2f  '
                '<0.2=%.2f+-%.2f  testR2=%.4f+-%.4f  delta_full=%+.2e+-%.1e  '
                'rho_ff=%+.3f+-%.3f  rho_fo=%+.3f+-%.3f  rho_rank=%+.3f+-%.3f'
                % (name, K, mm[0], mm[1], f8[0], f8[1], f2[0], f2[1],
                   t2[0], t2[1], df[0], df[1], rf[0], rf[1],
                   ro[0], ro[1], rk[0], rk[1]))
    append_rows(AGG_CSV, AGG_FIELDS, agg_rows)

    log('')
    log('=== recovery median vs K (mean +- std over seeds) ===')
    log('K    | BP rec_med      | PC_ADAM rec_med')
    for K in CAP_K:
        cells = []
        for name in ('BP', 'PC_ADAM'):
            rr = [s for s in summaries if s['net'] == name and s['K'] == K]
            mm = mean_std([s['rec_median'] for s in rr])
            cells.append('%6.3f+-%.3f' % (mm[0], mm[1]))
        log('%-4d | %-15s | %s' % (K, cells[0], cells[1]))

    log('')
    log('saved -> %s' % UNIT_CSV)
    log('saved -> %s' % SUM_CSV)
    log('saved -> %s' % AGG_CSV)
    _logf.close()


if __name__ == '__main__':
    main()
