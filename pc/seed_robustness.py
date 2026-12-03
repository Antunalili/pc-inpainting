'''Multi-seed robustness for the four deletion signals (task 2).

Seeds 0,1,2 retrain BP (Adam 3e-3, 6000 steps) and PC+Adam (T=200,
lr=1e-2, 3000 steps); everything else matches reg_four_signals.py.

Per seed and net: test R^2, resolution-gate span and std/mean, four-signal
Spearman/AUC against measured deletion cost on dR^2 and dMSE, and the
within-seed top-5 overlap of signal ranking vs measured ranking.

Cross-seed unit-level stability is reported by unit index; unit indices are
not identifiable across seeds, so those numbers are exploratory.

Outputs (results/reg): seed_summary.csv, seed_aggregate.csv,
seed_predictors.csv, seed_predictor_aggregate.csv, seed_stability.csv,
seed_robustness.log.
'''

import csv

import numpy as np
import torch
import torch.nn.functional as F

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
K_GATE = 10
GATE_REPEATS = 5
TOP_K = 5

SIGNALS = ('R2', 'unique_var', 'U_flux', 'U_saliency')
PREDICTORS = ('P_exact', 'P_rms', 'P_flux_sq', 'P_sal')

SUM_CSV = R.OUT / 'seed_summary.csv'
AGG_CSV = R.OUT / 'seed_aggregate.csv'
PRED_CSV = R.OUT / 'seed_predictors.csv'
PRED_AGG_CSV = R.OUT / 'seed_predictor_aggregate.csv'
STAB_CSV = R.OUT / 'seed_stability.csv'
LOG = R.OUT / 'seed_robustness.log'

SUM_FIELDS = ['net', 'seed', 'signal', 'test_r2', 'gate_pass', 'gate_span',
              'gate_ratio', 'gate_mean', 'spearman_dr2', 'auc_dr2',
              'spearman_dmse', 'auc_dmse', 'top5_overlap_dr2']
AGG_FIELDS = ['net', 'item', 'test_r2_mean', 'test_r2_std', 'gate_span_mean',
              'gate_span_std', 'gate_ratio_mean', 'gate_ratio_std',
              'spearman_dr2_mean', 'spearman_dr2_std', 'auc_dr2_mean',
              'auc_dr2_std', 'spearman_dmse_mean', 'spearman_dmse_std',
              'auc_dmse_mean', 'auc_dmse_std', 'top5_mean', 'top5_std']
PRED_FIELDS = ['net', 'seed', 'predictor', 'pearson_r2', 'slope',
               'spearman', 'auc']
PRED_AGG_FIELDS = ['net', 'predictor', 'pearson_r2_mean', 'pearson_r2_std',
                   'slope_mean', 'slope_std', 'spearman_mean',
                   'spearman_std', 'auc_mean', 'auc_std']
STAB_FIELDS = ['net', 'kind', 'item', 'pair_spearman_mean',
               'pair_spearman_std', 'pair_top5_mean', 'pair_top5_std']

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


class Net:
    def __init__(self, W1, b1, W2, b2):
        self.W1 = W1.detach().clone()
        self.b1 = b1.detach().clone()
        self.W2 = W2.detach().clone()
        self.b2 = b2.detach().clone()
        self.k = int(self.W1.shape[0])

    def forward(self, x):
        return F.relu(x @ self.W1.T + self.b1) @ self.W2.T + self.b2


def train_bp(seed, xt, yt, xe, ye):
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
    with torch.no_grad():
        tr2 = R.r2_torch(m(xt), yt)
        te2 = R.r2_torch(m(xe), ye)
    net = Net(m[0].weight, m[0].bias, m[2].weight, m[2].bias)
    return net, tr2, te2


def pc_grads(net, x, y, T, ilr):
    h, z2, e1, e2, z1, _ = net.infer(x, y, T, ilr)
    d1 = e1 * (z1 > 0).float()
    n = x.shape[0]
    return (2.0 * (d1.T @ x) / n, 2.0 * d1.mean(0),
            2.0 * (e2.T @ h) / n, 2.0 * e2.mean(0))


def train_pc(seed, xt, yc, xe, ye):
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
    tr2 = R.r2_torch(net.forward(xt), yc.view(-1))
    te2 = R.r2_torch(net.forward(xe), ye)
    return net, tr2, te2


def resolution_gate(net, xe, ye, seed):
    rng = np.random.default_rng(seed)
    with torch.no_grad():
        base = R.r2_torch(net.forward(xe), ye)
        w2 = net.W2.clone()
        deltas = []
        for _ in range(GATE_REPEATS):
            units = rng.choice(net.k, size=min(K_GATE, net.k), replace=False)
            net.W2 = w2.clone()
            net.W2[:, units] = 0.0
            r = R.r2_torch(net.forward(xe), ye)
            deltas.append(base - r)
        net.W2 = w2
    d = np.asarray(deltas, dtype=np.float64)
    mean = float(d.mean())
    std = float(d.std(ddof=1)) if len(d) > 1 else 0.0
    ratio = std / abs(mean) if abs(mean) > 1e-12 else float('inf')
    span = float(d.max() - d.min())
    return bool(span > 0.02 and ratio > 0.3), dict(
        base=base, mean=mean, std=std, ratio=ratio, span=span)


def deletion_metrics(net, xe, ye):
    with torch.no_grad():
        pred = net.forward(xe)
        diff = pred.reshape(-1) - ye.reshape(-1)
        base_r2 = R.r2_torch(pred, ye)
        base_mse = float((diff ** 2).mean())
        w2 = net.W2.clone()
        dr2 = np.empty(net.k, dtype=np.float64)
        dmse = np.empty(net.k, dtype=np.float64)
        for i in range(net.k):
            net.W2 = w2.clone()
            net.W2[:, i] = 0.0
            pi = net.forward(xe)
            di = pi.reshape(-1) - ye.reshape(-1)
            dr2[i] = base_r2 - R.r2_torch(pi, ye)
            dmse[i] = float((di ** 2).mean()) - base_mse
        net.W2 = w2
    return base_r2, base_mse, dr2, dmse


def signal_values(h_np, e2_np, z1_np, W2_np):
    r2 = S.ols_r2(h_np)
    var = h_np.var(axis=0)
    absmean = np.abs(h_np).mean(axis=0)
    wn = np.linalg.norm(W2_np, axis=0)
    return {
        'R2': r2,
        'unique_var': (1.0 - r2) * var,
        'U_flux': absmean * wn,
        'U_saliency': np.abs((e2_np @ W2_np) * (z1_np > 0)).mean(axis=0),
    }


def predictor_values(h_np, e_np, W2_np):
    w = W2_np.reshape(-1)
    h2 = (h_np ** 2).mean(axis=0)
    absmean = np.abs(h_np).mean(axis=0)
    he = (h_np * e_np[:, None]).mean(axis=0)
    return {
        'P_exact': (w ** 2) * h2 + 2.0 * w * he,
        'P_rms': (w ** 2) * h2,
        'P_flux_sq': (absmean ** 2) * (w ** 2),
        'P_sal': np.abs(2.0 * w * he),
    }


def fit_metrics(pred, meas):
    pred = np.asarray(pred, dtype=np.float64)
    meas = np.asarray(meas, dtype=np.float64)
    X = np.column_stack([np.ones_like(pred), pred])
    coef, *_ = np.linalg.lstsq(X, meas, rcond=None)
    fit = X @ coef
    ss_res = float(((meas - fit) ** 2).sum())
    ss_tot = float(((meas - meas.mean()) ** 2).sum())
    r2 = 1.0 - ss_res / ss_tot if ss_tot > 1e-12 else float('nan')
    r = S.pearson(pred, meas)
    return {'pearson_r2': float(r * r), 'slope': float(coef[1]),
            'r2_fit': float(r2)}


def top5_mask(score):
    order = np.argsort(-np.asarray(score, dtype=np.float64))
    m = np.zeros(len(score), dtype=bool)
    m[order[:TOP_K]] = True
    return m


def top5_overlap(a, b):
    return float((top5_mask(a) & top5_mask(b)).sum()) / float(TOP_K)


def mean_std(vals):
    a = np.asarray(vals, dtype=np.float64)
    a = a[np.isfinite(a)]
    if a.size == 0:
        return float('nan'), float('nan')
    second = float(a.std(ddof=1)) if a.size > 1 else 0.0
    return float(a.mean()), second


def run_net(name, net, xt, yt, xe, ye, is_pc, seed, test_r2):
    gok, gd = resolution_gate(net, xe, ye, seed)
    log('  %-10s seed=%d test=%.4f  gate span=%.4f ratio=%.3f -> %s'
        % (name, seed, test_r2, gd['span'], gd['ratio'],
           'PASS' if gok else 'FAIL'))

    base_r2, base_mse, dr2, dmse = deletion_metrics(net, xe, ye)

    xsub = xt[:N_SIG]
    ysub = yt[:N_SIG]
    if is_pc:
        with torch.no_grad():
            h, z2, e1, e2, z1, _ = net.infer(xsub, ysub.view(-1, 1),
                                             T_INFER, ILR)
        h_sig = h.cpu().numpy().astype(np.float64)
        e2_sig = e2.cpu().numpy().astype(np.float64)
        z1_sig = z1.cpu().numpy().astype(np.float64)
    else:
        with torch.no_grad():
            z1 = xsub @ net.W1.T + net.b1
            h = F.relu(z1)
            pred = h @ net.W2.T + net.b2
            e2 = ysub.view(-1, 1) - pred
        h_sig = h.cpu().numpy().astype(np.float64)
        e2_sig = e2.cpu().numpy().astype(np.float64)
        z1_sig = z1.cpu().numpy().astype(np.float64)
    W2_np = net.W2.detach().cpu().numpy().astype(np.float64)

    sig = signal_values(h_sig, e2_sig, z1_sig, W2_np)
    ess_dr2 = top5_mask(dr2)
    ess_dmse = top5_mask(dmse)
    rows = []
    for sname in SIGNALS:
        v = sig[sname]
        rows.append({
            'net': name, 'seed': seed, 'signal': sname,
            'test_r2': float(test_r2), 'gate_pass': gok,
            'gate_span': gd['span'], 'gate_ratio': gd['ratio'],
            'gate_mean': gd['mean'],
            'spearman_dr2': float(S.spearman(v, dr2)),
            'auc_dr2': float(S.auc_score(v, ess_dr2)),
            'spearman_dmse': float(S.spearman(v, dmse)),
            'auc_dmse': float(S.auc_score(v, ess_dmse)),
            'top5_overlap_dr2': top5_overlap(v, dr2),
        })
    append_rows(SUM_CSV, SUM_FIELDS, rows)

    with torch.no_grad():
        zf = xe @ net.W1.T + net.b1
        hf = F.relu(zf)
        predf = hf @ net.W2.T + net.b2
        ef = ye.view(-1, 1) - predf
    hf_np = hf.cpu().numpy().astype(np.float64)
    ef_np = ef.cpu().numpy().astype(np.float64).reshape(-1)
    pv = predictor_values(hf_np, ef_np, W2_np)
    prows = []
    for pname in PREDICTORS:
        fm = fit_metrics(pv[pname], dmse)
        prows.append({
            'net': name, 'seed': seed, 'predictor': pname,
            'pearson_r2': fm['pearson_r2'], 'slope': fm['slope'],
            'spearman': float(S.spearman(pv[pname], dmse)),
            'auc': float(S.auc_score(pv[pname], ess_dmse)),
        })
    append_rows(PRED_CSV, PRED_FIELDS, prows)

    for r in rows:
        log('    %-11s sp(dR2)=%+.3f AUC=%.3f  sp(dMSE)=%+.3f AUC=%.3f '
            'top5=%d/5'
            % (r['signal'], r['spearman_dr2'], r['auc_dr2'],
               r['spearman_dmse'], r['auc_dmse'],
               int(round(r['top5_overlap_dr2'] * TOP_K))))
    return sig, dr2, dmse, rows, prows


def main():
    torch.set_num_threads(8)
    R.SIGMA = SIGMA
    write_header(SUM_CSV, SUM_FIELDS)
    write_header(AGG_CSV, AGG_FIELDS)
    write_header(PRED_CSV, PRED_FIELDS)
    write_header(PRED_AGG_CSV, PRED_AGG_FIELDS)
    write_header(STAB_CSV, STAB_FIELDS)

    data = R.build_data()
    xt = torch.from_numpy(data['xtr'])
    yt = torch.from_numpy(data['ytr']).float()
    xe = torch.from_numpy(data['xte'])
    ye = torch.from_numpy(data['yte']).float()
    yc = yt.view(-1, 1)

    log('=== multi-seed robustness (sigma=%.2f) ===' % SIGMA)
    log('Bayes test R^2=%.4f  K=%d  seeds=%s  T=%d  ilr=%g  n_sig=%d'
        % (data['bayes_test_r2'], R.K, str(SEEDS), T_INFER, ILR, N_SIG))

    store = {}
    for net_name in ('BP', 'PC_ADAM'):
        store[net_name] = {'sig': {}, 'dr2': {}, 'dmse': {}, 'test': [],
                           'span': [], 'ratio': [], 'rows': [], 'prows': []}

    for net_name, is_pc in (('BP', False), ('PC_ADAM', True)):
        log('')
        log('--- %s ---' % net_name)
        for seed in SEEDS:
            if is_pc:
                net, tr2, te2 = train_pc(seed, xt, yc, xe, ye)
            else:
                net, tr2, te2 = train_bp(seed, xt, yt, xe, ye)
            log('  %-10s seed=%d train=%.4f test=%.4f'
                % (net_name, seed, tr2, te2))
            sig, dr2, dmse, rows, prows = run_net(
                net_name, net, xt, yt, xe, ye, is_pc, seed, te2)
            st = store[net_name]
            st['sig'][seed] = sig
            st['dr2'][seed] = dr2
            st['dmse'][seed] = dmse
            st['test'].append(te2)
            st['span'].append(rows[0]['gate_span'])
            st['ratio'].append(rows[0]['gate_ratio'])
            st['rows'].extend(rows)
            st['prows'].extend(prows)

    log('')
    log('=== aggregate over seeds (mean +- std) ===')
    agg_rows = []
    for net_name in ('BP', 'PC_ADAM'):
        st = store[net_name]
        t_m, t_s = mean_std(st['test'])
        sp_m, sp_s = mean_std(st['span'])
        ra_m, ra_s = mean_std(st['ratio'])
        log('')
        log('--- %s ---' % net_name)
        log('  test R^2=%.4f +- %.4f   gate span=%.4f +- %.4f   '
            'std/mean=%.3f +- %.3f'
            % (t_m, t_s, sp_m, sp_s, ra_m, ra_s))
        for sname in SIGNALS:
            cols = {'sp_dr2': [], 'au_dr2': [], 'sp_dmse': [],
                    'au_dmse': [], 't5': []}
            for r in st['rows']:
                if r['signal'] == sname:
                    cols['sp_dr2'].append(r['spearman_dr2'])
                    cols['au_dr2'].append(r['auc_dr2'])
                    cols['sp_dmse'].append(r['spearman_dmse'])
                    cols['au_dmse'].append(r['auc_dmse'])
                    cols['t5'].append(r['top5_overlap_dr2'])
            row = {'net': net_name, 'item': sname,
                   'test_r2_mean': t_m, 'test_r2_std': t_s,
                   'gate_span_mean': sp_m, 'gate_span_std': sp_s,
                   'gate_ratio_mean': ra_m, 'gate_ratio_std': ra_s}
            for key, tag in (('sp_dr2', 'spearman_dr2'),
                             ('au_dr2', 'auc_dr2'),
                             ('sp_dmse', 'spearman_dmse'),
                             ('au_dmse', 'auc_dmse'),
                             ('t5', 'top5')):
                m_, s_ = mean_std(cols[key])
                row[tag + '_mean'] = m_
                row[tag + '_std'] = s_
            agg_rows.append(row)
            log('  %-11s sp(dR2)=%+.3f+-%.3f AUC(dR2)=%.3f+-%.3f  '
                'sp(dMSE)=%+.3f+-%.3f AUC(dMSE)=%.3f+-%.3f  top5=%.2f+-%.2f'
                % (sname, row['spearman_dr2_mean'], row['spearman_dr2_std'],
                   row['auc_dr2_mean'], row['auc_dr2_std'],
                   row['spearman_dmse_mean'], row['spearman_dmse_std'],
                   row['auc_dmse_mean'], row['auc_dmse_std'],
                   row['top5_mean'], row['top5_std']))
    append_rows(AGG_CSV, AGG_FIELDS, agg_rows)

    pred_agg = []
    for net_name in ('BP', 'PC_ADAM'):
        st = store[net_name]
        log('')
        log('--- %s predictors (task 1, vs dMSE) ---' % net_name)
        for pname in PREDICTORS:
            rr = [r for r in st['prows'] if r['predictor'] == pname]
            r2m, r2s = mean_std([r['pearson_r2'] for r in rr])
            slm, sls = mean_std([r['slope'] for r in rr])
            spm, sps = mean_std([r['spearman'] for r in rr])
            aum, aus = mean_std([r['auc'] for r in rr])
            pred_agg.append({'net': net_name, 'predictor': pname,
                             'pearson_r2_mean': r2m, 'pearson_r2_std': r2s,
                             'slope_mean': slm, 'slope_std': sls,
                             'spearman_mean': spm, 'spearman_std': sps,
                             'auc_mean': aum, 'auc_std': aus})
            log('  %-11s PearsonR2=%.4f+-%.4f slope=%.3f+-%.3f  '
                'Spearman=%+.3f+-%.3f AUC=%.3f+-%.3f'
                % (pname, r2m, r2s, slm, sls, spm, sps, aum, aus))
    append_rows(PRED_AGG_CSV, PRED_AGG_FIELDS, pred_agg)

    log('')
    log('=== cross-seed unit-level stability (by index; exploratory) ===')
    stab_rows = []
    for net_name in ('BP', 'PC_ADAM'):
        st = store[net_name]
        mats = {}
        for sname in SIGNALS:
            mats[sname] = np.column_stack(
                [st['sig'][s][sname] for s in SEEDS])
        mats['measured_dr2'] = np.column_stack(
            [st['dr2'][s] for s in SEEDS])
        log('--- %s ---' % net_name)
        for item, mat in mats.items():
            sps = []
            t5s = []
            for a in range(len(SEEDS)):
                for b in range(a + 1, len(SEEDS)):
                    sps.append(S.spearman(mat[:, a], mat[:, b]))
                    t5s.append(top5_overlap(mat[:, a], mat[:, b]))
            spm, sps_ = mean_std(sps)
            t5m, t5s_ = mean_std(t5s)
            kind = 'measured' if item == 'measured_dr2' else 'signal'
            stab_rows.append({'net': net_name, 'kind': kind, 'item': item,
                              'pair_spearman_mean': spm,
                              'pair_spearman_std': sps_,
                              'pair_top5_mean': t5m,
                              'pair_top5_std': t5s_})
            log('  %-13s cross-seed Spearman=%+.3f+-%.3f  '
                'top5 overlap=%.2f+-%.2f'
                % (item, spm, sps_, t5m, t5s_))
    append_rows(STAB_CSV, STAB_FIELDS, stab_rows)

    log('')
    log('saved -> %s' % SUM_CSV)
    log('saved -> %s' % AGG_CSV)
    log('saved -> %s' % PRED_CSV)
    log('saved -> %s' % PRED_AGG_CSV)
    log('saved -> %s' % STAB_CSV)
    _logf.close()


if __name__ == '__main__':
    main()
