"""Gradient-point deviation diagnostic for PC vs BP.

Question: is PC's gap an optimizer/step-size issue (A), or does PC's
inference fixed point differ from BP's forward pass so its local update
direction differs (B)?

Protocol
--------
1. Train BP (20-20-1, Adam 3e-3, sigma=0.2) and snapshot weights the first
   time test R^2 crosses 0.5, 0.7, 0.9.
2. At each snapshot, on the same fixed batch:
   h_BP = forward hidden activity
   h_PC = hidden activity after T=200 steps of PC inference with x and y
          clamped
   D = mean_batch(||h_PC - h_BP|| / ||h_BP||)
3. On the same batch:
   u_PC = PC local update direction (2 * eps * f(x) / n, per layer)
   u_BP = -grad_BP (descent direction, per layer)
   C_layer = cosine(u_PC, u_BP)
   C = mean(C_W1, C_W2)
4. Writes grad_point_diag.csv incrementally, appends DIAG rows to
   results/reg/sweep_summary.csv, draws grad_point_diag.png.

Under Whittington-Bogacz, equivalence holds only for small output error:
D should fall and C should rise as BP test R^2 grows.
"""

import csv

import numpy as np
import torch
import torch.nn.functional as F

import reg_pc_sweep as R

SIGMA = 0.2
BP_LR = 3e-3
BP_STEPS = 6000
EVAL_EVERY = 25
THRESH = (0.5, 0.7, 0.9)
T_INFER = 200
ILR = 0.02
BATCH = 512
GATE_K = 10
GATE_REPEATS = 5

CSV = R.OUT / 'grad_point_diag.csv'
LOG = R.OUT / 'grad_point_diag.log'
FIELDS = ['checkpoint', 'target_r2', 'step', 'bp_train_r2', 'bp_test_r2',
          'D', 'C_W1', 'C_W2', 'C_mean', 'norm_h_bp', 'norm_h_pc',
          'e1_norm', 'e2_norm', 'pc_T', 'pc_ilr']

_logf = open(LOG, 'w', encoding='utf-8')


def log(msg=''):
    print(msg, flush=True)
    _logf.write(str(msg) + '\n')
    _logf.flush()


def cos(a, b):
    a = a.reshape(-1)
    b = b.reshape(-1)
    na = float(a.norm())
    nb = float(b.norm())
    if na < 1e-12 or nb < 1e-12:
        return float('nan')
    return float((a @ b) / (na * nb))


def append_csv(row):
    with open(CSV, 'a', newline='', encoding='utf-8') as f:
        w = csv.DictWriter(f, fieldnames=FIELDS)
        w.writerow({k: ('{:.10g}'.format(v) if isinstance(v, float) else v)
                    for k, v in row.items()})


def resolution_gate(pnet, xe, ye, k=GATE_K, repeats=GATE_REPEATS, seed=0):
    rng = np.random.default_rng(seed)
    with torch.no_grad():
        base = R.r2_torch(pnet.forward(xe), ye)
        w2 = pnet.W2.clone()
        deltas = []
        for _ in range(repeats):
            units = rng.choice(pnet.k, size=min(k, pnet.k), replace=False)
            pnet.W2 = w2.clone()
            pnet.W2[:, units] = 0.0
            r = R.r2_torch(pnet.forward(xe), ye)
            deltas.append(base - r)
        pnet.W2 = w2
    d = np.asarray(deltas, dtype=np.float64)
    mean = float(d.mean())
    std = float(d.std(ddof=1)) if len(d) > 1 else 0.0
    ratio = std / abs(mean) if abs(mean) > 1e-12 else float('inf')
    cond_a = bool((d.max() - d.min()) > 0.02)
    cond_b = bool(ratio > 0.3)
    return bool(cond_a and cond_b), dict(
        base=base, deltas=d, mean=mean, std=std, ratio=ratio,
        cond_a=cond_a, cond_b=cond_b)


def plot_dual(path, xs, dvals, cvals, xlabel):
    try:
        from PIL import Image, ImageDraw
    except Exception:
        return
    W, H = 1100, 620
    L, Rm, Tt, B = 100, 110, 70, 90
    img = Image.new('RGB', (W, H), 'white')
    d = ImageDraw.Draw(img)
    xmin, xmax = min(xs), max(xs)
    if xmax - xmin < 1e-9:
        xmax = xmin + 1e-6
    dmin, dmax = min(dvals), max(dvals)
    if dmax - dmin < 1e-9:
        dmax = dmin + 1e-6
    pad = 0.08 * (dmax - dmin)
    dmin, dmax = dmin - pad, dmax + pad
    cmin, cmax = min(cvals), max(cvals)
    if cmax - cmin < 1e-9:
        cmax = cmin + 1e-6
    pad = 0.08 * (cmax - cmin)
    cmin, cmax = cmin - pad, cmax + pad

    def sx(x):
        return L + (W - Rm - L) * (x - xmin) / (xmax - xmin)

    def sy_d(v):
        return H - B - (H - B - Tt) * (v - dmin) / (dmax - dmin)

    def sy_c(v):
        return H - B - (H - B - Tt) * (v - cmin) / (cmax - cmin)

    d.rectangle([L, Tt, W - Rm, H - B], outline='black')
    for i in range(5):
        f = i / 4.0
        y = H - B - (H - B - Tt) * f
        dv = dmin + (dmax - dmin) * f
        cv = cmin + (cmax - cmin) * f
        d.line([L, y, W - Rm, y], fill='#dddddd')
        d.line([L - 6, y, L, y], fill='red')
        d.text((L - 92, y - 6), '%.3f' % dv, fill='red')
        d.line([W - Rm, y, W - Rm + 6, y], fill='blue')
        d.text((W - Rm + 12, y - 6), '%.3f' % cv, fill='blue')
    for x in xs:
        xx = sx(x)
        d.line([xx, H - B, xx, H - B + 6], fill='black')
        d.text((xx - 16, H - B + 12), '%.2f' % x, fill='black')
        d.line([xx, Tt, xx, H - B], fill='#f0f0f0')
    dpts = [(sx(xs[i]), sy_d(dvals[i])) for i in range(len(xs))]
    cpts = [(sx(xs[i]), sy_c(cvals[i])) for i in range(len(xs))]
    if len(dpts) > 1:
        d.line(dpts, fill='red', width=3)
    for p in dpts:
        d.ellipse([p[0] - 5, p[1] - 5, p[0] + 5, p[1] + 5], fill='red')
    if len(cpts) > 1:
        d.line(cpts, fill='blue', width=3)
    for p in cpts:
        d.rectangle([p[0] - 5, p[1] - 5, p[0] + 5, p[1] + 5], fill='blue')
    d.text((L, 22), 'Gradient-point diagnostic: D and C vs BP test R^2',
           fill='black')
    d.text((L, 44), 'x = BP test R^2 at snapshot', fill='#444444')
    d.text((5, H - 25), 'left axis: D (red circle)', fill='red')
    d.text((W - 260, H - 25), 'right axis: C (blue square)', fill='blue')
    d.text((L, H - 50), xlabel, fill='black')
    img.save(path)


def main():
    torch.set_num_threads(8)
    R.SIGMA = SIGMA
    with open(CSV, 'w', newline='', encoding='utf-8') as f:
        csv.DictWriter(f, fieldnames=FIELDS).writeheader()

    data = R.build_data()
    xt = torch.from_numpy(data['xtr'])
    yt = torch.from_numpy(data['ytr']).float()
    xe = torch.from_numpy(data['xte'])
    ye = torch.from_numpy(data['yte']).float()
    ytc = yt.view(-1, 1)
    bayes = data['bayes_test_r2']

    log('=== gradient-point diagnostic (BP checkpoints, sigma=%.2f) ==='
        % SIGMA)
    log('Bayes test R^2 = %.4f  T_infer=%d  ilr=%g  batch=%d'
        % (bayes, T_INFER, ILR, BATCH))

    torch.manual_seed(0)
    model = torch.nn.Sequential(torch.nn.Linear(R.DIN, R.K), torch.nn.ReLU(),
                                torch.nn.Linear(R.K, 1))
    opt = torch.optim.Adam(model.parameters(), lr=BP_LR)
    gen = torch.Generator().manual_seed(1000)
    captured = set()
    diag_rows = []

    def snapshot():
        return (model[0].weight.detach().clone(),
                model[0].bias.detach().clone(),
                model[2].weight.detach().clone(),
                model[2].bias.detach().clone())

    def diagnose(W1, b1, W2, b2, target, step, tr2, te2):
        pnet = R.PCNet(0)
        pnet.W1 = W1.clone()
        pnet.b1 = b1.clone()
        pnet.W2 = W2.clone()
        pnet.b2 = b2.clone()
        xb = xe[:BATCH]
        yb = ye[:BATCH].view(-1, 1)
        with torch.no_grad():
            z1b = xb @ W1.T + b1
            hb = F.relu(z1b)
            pred = hb @ W2.T + b2
            e2b = yb - pred
            hpc, z2p, e1p, e2p, z1p, _ = pnet.infer(xb, yb, T_INFER, ILR)
            n = xb.shape[0]
            u1p = 2.0 * ((e1p * (z1p > 0).float()).T @ xb) / n
            u2p = 2.0 * (e2p.T @ hpc) / n
            g1b = (e2b @ W2) * (z1b > 0).float()
            u1b = 2.0 * (g1b.T @ xb) / n
            u2b = 2.0 * (e2b.T @ hb) / n
            c1 = cos(u1p, u1b)
            c2 = cos(u2p, u2b)
            diff = (hpc - hb).norm(dim=1)
            base = hb.norm(dim=1).clamp(min=1e-8)
            D = float((diff / base).mean())
            cmean = float(np.nanmean([c1, c2]))
            nhb = float(hb.norm(dim=1).mean())
            nhp = float(hpc.norm(dim=1).mean())
            ne1 = float(e1p.norm(dim=1).mean())
            ne2 = float(e2p.norm(dim=1).mean())
        row = dict(checkpoint=target, target_r2=target, step=step,
                   bp_train_r2=tr2, bp_test_r2=te2, D=D,
                   C_W1=c1, C_W2=c2, C_mean=cmean,
                   norm_h_bp=nhb, norm_h_pc=nhp,
                   e1_norm=ne1, e2_norm=ne2,
                   pc_T=T_INFER, pc_ilr=ILR)
        append_csv(row)
        R.append_row(R.base_row(kind='DIAG', T=target, step=step,
                                train_r2=tr2, test_r2=te2,
                                norm_e1=D, norm_e2=cmean))
        diag_rows.append(row)
        log('  checkpoint %-5s step=%d bp_train=%.4f bp_test=%.4f  '
            'D=%.4f C_W1=%.4f C_W2=%.4f C=%.4f'
            % (str(target), step, tr2, te2, D, c1, c2, cmean))
        return row

    last = (float('nan'), float('nan'))
    for step in range(1, BP_STEPS + 1):
        idx = torch.randint(0, len(xt), (R.BS,), generator=gen)
        opt.zero_grad()
        F.mse_loss(model(xt[idx]), ytc[idx]).backward()
        opt.step()
        if step % EVAL_EVERY == 0 or step == BP_STEPS:
            with torch.no_grad():
                tr2 = R.r2_torch(model(xt), yt)
                te2 = R.r2_torch(model(xe), ye)
            last = (tr2, te2)
            for th in THRESH:
                if th not in captured and te2 >= th:
                    captured.add(th)
                    W1, b1, W2, b2 = snapshot()
                    diagnose(W1, b1, W2, b2, th, step, tr2, te2)
            if step == BP_STEPS:
                log('  BP final step=%d train=%.4f test=%.4f'
                    % (step, tr2, te2))

    if 0.9 not in captured:
        W1, b1, W2, b2 = snapshot()
        diagnose(W1, b1, W2, b2, 'final', BP_STEPS, last[0], last[1])

    W1f, b1f, W2f, b2f = snapshot()
    pnet = R.PCNet(0)
    pnet.W1 = W1f.clone()
    pnet.b1 = b1f.clone()
    pnet.W2 = W2f.clone()
    pnet.b2 = b2f.clone()
    gok, gd = resolution_gate(pnet, xe, ye)
    R.append_row(R.base_row(kind='GATE_BP', T='BP', step=BP_STEPS,
                            train_r2=last[0], test_r2=gd['base'],
                            gate_passed=gok))
    log('')
    log('resolution gate (BP final, delete 10/20 units x%d):'
        % GATE_REPEATS)
    log('  base test R^2=%.4f  deltas=%s' % (
        gd['base'], ', '.join('%.4f' % v for v in gd['deltas'])))
    log('  mean=%.4f std=%.4f std/|mean|=%.3f range=%.4f  '
        '(a)range>0.02:%s (b)ratio>0.3:%s  gate=%s'
        % (gd['mean'], gd['std'], gd['ratio'],
           float(gd['deltas'].max() - gd['deltas'].min()),
           gd['cond_a'], gd['cond_b'], 'PASS' if gok else 'FAIL'))

    num = [r for r in diag_rows
           if isinstance(r['target_r2'], (int, float))]
    if num:
        xs = [r['target_r2'] for r in num]
        ds = [r['D'] for r in num]
        cs = [r['C_mean'] for r in num]
        plot_dual(R.OUT / 'grad_point_diag.png', xs, ds, cs,
                  'BP test R^2 at snapshot')
        log('saved -> %s' % (R.OUT / 'grad_point_diag.png'))
    log('saved -> %s' % CSV)
    _logf.close()


if __name__ == '__main__':
    main()
