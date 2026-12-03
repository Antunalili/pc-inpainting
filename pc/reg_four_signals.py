"""Four per-unit deletion signals on the regression task: PC+Adam vs BP.

Branch (A) follow-up.  The gradient-point diagnostic gave small D and
high C, and PC+Adam (T=200, lr=1e-2, 3000 steps) reached test R^2 ~0.915
vs BP ~0.928.  This script

  1. trains the BP reference (Adam 3e-3, 6000 steps), and the PC net with
     Adam (T=200, lr=1e-2, 3000 steps);
  2. re-runs the new resolution gate on both: delete a random 10 of 20
     units, 5 repeats, require range(dR^2) > 0.02 and std/mean > 0.3;
  3. computes four signals per hidden unit on a fixed training subset
     (target clamped): R^2, unique_var, U_flux, U_saliency;
  4. measures the ground-truth cost of deleting each unit one at a time
     (test R^2 drop), then scores each signal with Spearman and AUC
     against that deletion cost, with a 200x label-shuffle control.

Incremental rows are appended to results/reg/sweep_summary.csv.
Per-unit and summary tables go to results/reg/reg_four_signals.csv and
results/reg/reg_signal_summary.csv.

Run: .venv\\Scripts\\python.exe -u pc\\reg_four_signals.py
"""

import csv
import time

import numpy as np
import torch
import torch.nn.functional as F

import reg_pc_sweep as R
import synth_pc_signals as S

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
N_SHUFFLE = 200
TOP_K = 5

UNIT_CSV = R.OUT / 'reg_four_signals.csv'
SUM_CSV = R.OUT / 'reg_signal_summary.csv'
LOG = R.OUT / 'reg_four_signals.log'
UNIT_FIELDS = ['net', 'unit', 'r2', 'unique_var', 'u_flux', 'u_saliency',
               'delta_r2', 'delta_rank']
SUM_FIELDS = ['net', 'signal', 'spearman_dr2', 'auc', 'sp_shuffle_mean',
              'sp_shuffle_std', 'auc_shuffle_mean', 'auc_shuffle_std',
              'n_shuffle', 'top_k']

_logf = open(LOG, 'w', encoding='utf-8')


def log(msg=''):
    print(msg, flush=True)
    _logf.write(str(msg) + '\n')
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


def train_bp(xt, yt, xe, ye):
    torch.manual_seed(0)
    model = torch.nn.Sequential(torch.nn.Linear(R.DIN, R.K), torch.nn.ReLU(),
                                torch.nn.Linear(R.K, 1))
    opt = torch.optim.Adam(model.parameters(), lr=BP_LR)
    gen = torch.Generator().manual_seed(1000)
    yc = yt.view(-1, 1)
    for _ in range(BP_STEPS):
        idx = torch.randint(0, len(xt), (R.BS,), generator=gen)
        opt.zero_grad()
        F.mse_loss(model(xt[idx]), yc[idx]).backward()
        opt.step()
    with torch.no_grad():
        tr2 = R.r2_torch(model(xt), yt)
        te2 = R.r2_torch(model(xe), ye)
    net = Net(model[0].weight, model[0].bias,
              model[2].weight, model[2].bias)
    return net, tr2, te2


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
    gen = torch.Generator().manual_seed(R.SEED + 1000)
    for _ in range(PC_STEPS):
        idx = torch.randint(0, len(xt), (R.BS,), generator=gen)
        gs = pc_grads(net, xt[idx], yc[idx], T_INFER, ILR)
        opt.zero_grad()
        for p, g in zip(ps, gs):
            p.grad = -g
        opt.step()
    tr2 = R.r2_torch(net.forward(xt), yc.view(-1))
    te2 = R.r2_torch(net.forward(xe), ye)
    return net, tr2, te2


def resolution_gate(net, xe, ye, k=K_GATE, repeats=GATE_REPEATS, seed=0):
    rng = np.random.default_rng(seed)
    with torch.no_grad():
        base = R.r2_torch(net.forward(xe), ye)
        w2 = net.W2.clone()
        deltas = []
        for _ in range(repeats):
            units = rng.choice(net.k, size=min(k, net.k), replace=False)
            net.W2 = w2.clone()
            net.W2[:, units] = 0.0
            r = R.r2_torch(net.forward(xe), ye)
            deltas.append(base - r)
        net.W2 = w2
    d = np.asarray(deltas, dtype=np.float64)
    mean = float(d.mean())
    std = float(d.std(ddof=1)) if len(d) > 1 else 0.0
    ratio = std / abs(mean) if abs(mean) > 1e-12 else float('inf')
    cond_a = bool((d.max() - d.min()) > 0.02)
    cond_b = bool(ratio > 0.3)
    return bool(cond_a and cond_b), dict(
        base=base, deltas=d, mean=mean, std=std, ratio=ratio,
        span=float(d.max() - d.min()), cond_a=cond_a, cond_b=cond_b)


def compute_signals(net, x, y, is_pc):
    with torch.no_grad():
        if is_pc:
            h, z2, e1, e2, z1, _ = net.infer(x, y.view(-1, 1), T_INFER, ILR)
        else:
            z1 = x @ net.W1.T + net.b1
            h = F.relu(z1)
            e2 = y.view(-1, 1) - (h @ net.W2.T + net.b2)
        hn = h.detach().cpu().numpy().astype(np.float64)
        e2n = e2.detach().cpu().numpy().astype(np.float64)
        z1n = z1.detach().cpu().numpy().astype(np.float64)
        W2 = net.W2.detach().cpu().numpy().astype(np.float64)
    r2 = S.ols_r2(hn)
    var = hn.var(axis=0)
    mean_abs = np.abs(hn).mean(axis=0)
    return {
        'R2': r2,
        'unique_var': (1.0 - r2) * var,
        'U_flux': mean_abs * np.linalg.norm(W2, axis=0),
        'U_saliency': np.abs((e2n @ W2) * (z1n > 0)).mean(axis=0),
    }


def deletion_effects(net, xe, ye):
    with torch.no_grad():
        base = R.r2_torch(net.forward(xe), ye)
        w2 = net.W2.clone()
        delta = np.empty(net.k, dtype=np.float64)
        for i in range(net.k):
            net.W2 = w2.clone()
            net.W2[:, i] = 0.0
            delta[i] = base - R.r2_torch(net.forward(xe), ye)
        net.W2 = w2
    return base, delta


def score_net(name, net, x, y, xe, ye, is_pc, rng):
    base, delta = deletion_effects(net, xe, ye)
    sig = compute_signals(net, x, y, is_pc)
    order = np.argsort(-delta)
    ess = np.zeros(net.k, dtype=bool)
    ess[order[:TOP_K]] = True
    ranks = np.empty(net.k, dtype=np.int64)
    ranks[order] = np.arange(net.k)

    unit_rows = []
    for i in range(net.k):
        unit_rows.append({
            'net': name, 'unit': i,
            'r2': float(sig['R2'][i]),
            'unique_var': float(sig['unique_var'][i]),
            'u_flux': float(sig['U_flux'][i]),
            'u_saliency': float(sig['U_saliency'][i]),
            'delta_r2': float(delta[i]),
            'delta_rank': int(ranks[i]),
        })

    sum_rows = []
    for sname, v in sig.items():
        sp = S.spearman(v, delta)
        auc = S.auc_score(v, ess)
        sp_sh, auc_sh = [], []
        for _ in range(N_SHUFFLE):
            p = rng.permutation(v)
            sp_sh.append(S.spearman(p, delta))
            auc_sh.append(S.auc_score(p, ess))
        sp_m, sp_s = S.nan_ms(sp_sh)
        auc_m, auc_s = S.nan_ms(auc_sh)
        sum_rows.append({
            'net': name, 'signal': sname,
            'spearman_dr2': float(sp), 'auc': float(auc),
            'sp_shuffle_mean': float(sp_m), 'sp_shuffle_std': float(sp_s),
            'auc_shuffle_mean': float(auc_m), 'auc_shuffle_std': float(auc_s),
            'n_shuffle': N_SHUFFLE, 'top_k': TOP_K,
        })
        log('  %-12s %-11s spearman=%+.3f AUC=%.3f  |  shuffle '
            'spearman=%+.3f+-%.3f AUC=%.3f+-%.3f'
            % (name, sname, sp, auc, sp_m, sp_s, auc_m, auc_s))

    return base, delta, unit_rows, sum_rows


def append_probe(kind, T, step, tr2, te2, elapsed, gate=''):
    R.append_row(R.base_row(kind=kind, T=T, step=step, train_r2=tr2,
                            test_r2=te2, elapsed_s=elapsed,
                            gate_passed=gate))


def main():
    torch.set_num_threads(8)
    R.SIGMA = SIGMA
    write_header(UNIT_CSV, UNIT_FIELDS)
    write_header(SUM_CSV, SUM_FIELDS)

    data = R.build_data()
    xt = torch.from_numpy(data['xtr'])
    yt = torch.from_numpy(data['ytr']).float()
    xe = torch.from_numpy(data['xte'])
    ye = torch.from_numpy(data['yte']).float()
    yc = yt.view(-1, 1)
    bayes = data['bayes_test_r2']

    log('=== regression four-signal comparison (sigma=%.2f) ===' % SIGMA)
    log('Bayes test R^2=%.4f  K=%d  T=%d  ilr=%g  n_sig=%d'
        % (bayes, R.K, T_INFER, ILR, N_SIG))

    t0 = time.time()
    bp, btr, bte = train_bp(xt, yt, xe, ye)
    log('BP  train=%.4f test=%.4f  (%.1fs)' % (btr, bte, time.time() - t0))
    append_probe('GATE_BP_TRAIN', 'BP', BP_STEPS, btr, bte, time.time() - t0)

    t0 = time.time()
    pc, ptr, pte = train_pc_adam(xt, yc, xe, ye)
    log('PC+Adam train=%.4f test=%.4f  (%.1fs)'
        % (ptr, pte, time.time() - t0))
    append_probe('GATE_PC_ADAM_TRAIN', T_INFER, PC_STEPS, ptr, pte,
                 time.time() - t0)

    nets = [('BP', bp, btr, bte, False),
            ('PC_ADAM', pc, ptr, pte, True)]
    for name, net, tr2, te2, is_pc in nets:
        log('')
        log('--- %s ---' % name)
        gok, gd = resolution_gate(net, xe, ye)
        log('resolution gate: base=%.4f deltas=[%s]'
            % (gd['base'], ', '.join('%.4f' % v for v in gd['deltas'])))
        log('  mean=%.4f std=%.4f std/|mean|=%.3f span=%.4f  '
            '(a)span>0.02=%s (b)ratio>0.3=%s -> %s'
            % (gd['mean'], gd['std'], gd['ratio'], gd['span'],
               gd['cond_a'], gd['cond_b'], 'PASS' if gok else 'FAIL'))
        append_probe('GATE_RES_%s' % name,
                     'BP' if name == 'BP' else T_INFER,
                     BP_STEPS if name == 'BP' else PC_STEPS,
                     tr2, gd['base'], 0.0, gok)

        xsub = xt[:N_SIG]
        ysub = yt[:N_SIG]
        rng = np.random.default_rng(2026)
        base, delta, unit_rows, sum_rows = score_net(
            name, net, xsub, ysub, xe, ye, is_pc, rng)
        append_rows(UNIT_CSV, UNIT_FIELDS, unit_rows)
        append_rows(SUM_CSV, SUM_FIELDS, sum_rows)
        for row in sum_rows:
            R.append_row(R.base_row(
                kind='SIGNAL_%s_%s' % (name, row['signal']),
                T=T_INFER, step=PC_STEPS,
                test_r2=row['spearman_dr2'], norm_e1=row['auc'],
                norm_e2=row['sp_shuffle_mean']))
        log('  deletion base test R^2=%.4f  dR^2 min/med/max=%.4f/%.4f/%.4f'
            % (base, float(delta.min()), float(np.median(delta)),
               float(delta.max())))

    log('')
    log('saved -> %s' % UNIT_CSV)
    log('saved -> %s' % SUM_CSV)
    log('appended -> %s' % R.CSV)
    _logf.close()


if __name__ == '__main__':
    main()
