'''Synthetic ground-truth benchmark for per-unit deletion signals in a PC net.

Data: x in R^20, standardized.
  x[0:5]   ~ N(0,1)                 useful
  x[5:10]  = x[0:5] + N(0,sigma)    duplicated (sigma=0.4, retry 0.8)
  x[10:20] ~ N(0,1)                 pure noise
  y = nonlinear function of sign bits of x[0:5], 4 classes

PC net: input(20, clamped) -> hidden(K=20, free) -> output(4, clamped in
training / free in testing). Signals are computed after settling:
  R2, unique_var, U_flux, U_saliency
Ground truth is a structural single-unit deletion of every hidden unit.

Run: .venv/Scripts/python.exe pc/synth_pc_signals.py
'''

import argparse
import csv
import json
import math
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image, ImageDraw

ROOT = Path(__file__).resolve().parents[1]
OUT = Path(__file__).resolve().parent / 'results' / 'synth'
OUT.mkdir(parents=True, exist_ok=True)

DIN = 20
DOUT = 4
N_TRAIN = 20000
N_TEST = 5000
DATA_SEED = 2026
DEFAULT_SIGMA = 0.4
DEFAULT_SEEDS = (0, 1, 2)

K_DEFAULT = 20
T_DEFAULT = 12
INF_LR_DEFAULT = 0.10
BS_DEFAULT = 128
STEPS_DEFAULT = 6000
LR_W_DEFAULT = 0.01
CLIP_DEFAULT = 5.0
MONITOR_EVERY = 250
MONITOR_N = 2000
N_SHUFFLE = 200

SIGNAL_NAMES = ('R2', 'unique_var', 'U_flux', 'U_saliency')
GROUP_NAMES = ('essential', 'redundant', 'useless')


def make_data(n, sigma, seed):
    rng = np.random.default_rng(seed)
    true = rng.standard_normal((n, 5)).astype(np.float64)
    dup = true + sigma * rng.standard_normal((n, 5))
    noise = rng.standard_normal((n, 10))
    x = np.concatenate([true, dup, noise], axis=1).astype(np.float32)
    bits = (true >= 0.0).astype(np.int64)
    y = ((bits[:, 0] ^ bits[:, 1]) * 2 + (bits[:, 2] ^ (bits[:, 3] & bits[:, 4])))
    return x, y.astype(np.int64)


def standardize(train, test):
    mu = train.mean(axis=0, keepdims=True)
    sd = train.std(axis=0, keepdims=True)
    sd[sd < 1e-8] = 1.0
    return (train - mu) / sd, (test - mu) / sd, mu, sd


class PCNet:
    def __init__(self, k=K_DEFAULT, din=DIN, dout=DOUT, seed=0):
        g = torch.Generator().manual_seed(seed + 7000)
        self.W1 = torch.randn(k, din, generator=g) * (2.0 / din) ** 0.5
        self.b1 = torch.zeros(k)
        self.W2 = torch.randn(dout, k, generator=g) * (2.0 / k) ** 0.5
        self.b2 = torch.zeros(dout)
        self.K = k

    def clone(self):
        n = PCNet.__new__(PCNet)
        n.W1 = self.W1.clone()
        n.b1 = self.b1.clone()
        n.W2 = self.W2.clone()
        n.b2 = self.b2.clone()
        n.K = self.K
        return n

    def infer(self, x, y=None, T=T_DEFAULT, inf_lr=INF_LR_DEFAULT):
        z1 = x @ self.W1.T + self.b1
        h = F.relu(z1)
        z2 = h @ self.W2.T + self.b2
        y_act = z2.clone() if y is None else y
        for _ in range(T):
            z1 = x @ self.W1.T + self.b1
            z2 = h @ self.W2.T + self.b2
            e1 = h - F.relu(z1)
            e2 = y_act - z2
            g1 = e1 - e2 @ self.W2
            h = h - 2.0 * inf_lr * g1
            if y is None:
                y_act = y_act - 2.0 * inf_lr * e2
        z1 = x @ self.W1.T + self.b1
        z2 = h @ self.W2.T + self.b2
        e1 = h - F.relu(z1)
        e2 = y_act - z2
        return h, z2, e1, e2, z1, y_act


def drop_unit(net, i):
    keep = [j for j in range(net.K) if j != i]
    n = PCNet.__new__(PCNet)
    n.W1 = net.W1[keep].clone()
    n.b1 = net.b1[keep].clone()
    n.W2 = net.W2[:, keep].clone()
    n.b2 = net.b2.clone()
    n.K = len(keep)
    return n


def n_params(net):
    return net.W1.numel() + net.b1.numel() + net.W2.numel() + net.b2.numel()


def learn(net, x, y_onehot, T, inf_lr, lr_w, clip):
    h, z2, e1, e2, z1, _ = net.infer(x, y_onehot, T=T, inf_lr=inf_lr)
    d1 = e1 * (z1 > 0).float()
    n = x.shape[0]
    u1 = (2.0 * (d1.T @ x) / n).clamp(-clip, clip)
    u2 = (2.0 * (e2.T @ h) / n).clamp(-clip, clip)
    net.W1 += lr_w * u1
    net.b1 += lr_w * (2.0 * d1.mean(0)).clamp(-clip, clip)
    net.W2 += lr_w * u2
    net.b2 += lr_w * (2.0 * e2.mean(0)).clamp(-clip, clip)


@torch.no_grad()
def collect(net, x, y, T, inf_lr, batch=512):
    hs, z2s, e1s, e2s, z1s, yas = [], [], [], [], [], []
    for s in range(0, len(x), batch):
        xb = x[s:s + batch]
        yb = None if y is None else F.one_hot(y[s:s + batch], DOUT).float()
        h, z2, e1, e2, z1, ya = net.infer(xb, yb, T=T, inf_lr=inf_lr)
        hs.append(h)
        z2s.append(z2)
        e1s.append(e1)
        e2s.append(e2)
        z1s.append(z1)
        yas.append(ya)
    return (torch.cat(hs), torch.cat(z2s), torch.cat(e1s),
            torch.cat(e2s), torch.cat(z1s), torch.cat(yas))


def metrics(logits, y):
    loss = F.cross_entropy(logits, y).item()
    acc = (logits.argmax(1) == y).float().mean().item()
    return acc, loss


def act_rate_of(h):
    ha = h.detach().cpu().numpy()
    mx = float(ha.max()) if ha.size else 0.0
    if mx <= 0.0:
        return np.zeros(ha.shape[1], dtype=np.float64), mx
    return (ha > 0.01 * mx).mean(axis=0), mx


def load_norms(w1):
    w = w1.detach().cpu().numpy()
    norms = np.linalg.norm(w, axis=1)
    safe = np.where(norms > 1e-12, norms, 1.0)
    true = np.linalg.norm(w[:, 0:5], axis=1) / safe
    dup = np.linalg.norm(w[:, 5:10], axis=1) / safe
    noise = np.linalg.norm(w[:, 10:20], axis=1) / safe
    return true, dup, noise


def rankdata(a):
    a = np.asarray(a, dtype=np.float64)
    order = np.argsort(a, kind='mergesort')
    ranks = np.empty(len(a), dtype=np.float64)
    i = 0
    while i < len(a):
        j = i + 1
        while j < len(a) and a[order[j]] == a[order[i]]:
            j += 1
        ranks[order[i:j]] = 0.5 * (i + j - 1) + 1.0
        i = j
    return ranks


def pearson(a, b):
    a = np.asarray(a, dtype=np.float64)
    b = np.asarray(b, dtype=np.float64)
    da, db = a - a.mean(), b - b.mean()
    va, vb = float((da * da).sum()), float((db * db).sum())
    if va <= 1e-18 or vb <= 1e-18:
        return float('nan')
    return float((da * db).sum() / math.sqrt(va * vb))


def spearman(a, b):
    return pearson(rankdata(a), rankdata(b))


def auc_score(score, label):
    score = np.asarray(score, dtype=np.float64)
    label = np.asarray(label, dtype=bool)
    pos = score[label]
    neg = score[~label]
    if len(pos) == 0 or len(neg) == 0:
        return float('nan')
    ranks = rankdata(np.concatenate([pos, neg]))
    n_pos, n_neg = len(pos), len(neg)
    return float((ranks[:n_pos].sum() - n_pos * (n_pos + 1) / 2.0) / (n_pos * n_neg))


def ols_r2(A):
    n, k = A.shape
    r2 = np.full(k, np.nan, dtype=np.float64)
    for i in range(k):
        y = A[:, i]
        sst = float(np.sum((y - y.mean()) ** 2))
        if sst < 1e-12:
            continue
        X = np.delete(A, i, axis=1)
        Xd = np.column_stack([np.ones(n, dtype=np.float64), X])
        coef, *_ = np.linalg.lstsq(Xd, y, rcond=None)
        resid = y - Xd @ coef
        r2[i] = 1.0 - float(np.sum(resid ** 2)) / sst
    return r2


def top5(score):
    return np.argsort(-np.asarray(score, dtype=np.float64))[:5]


def nan_ms(vals):
    a = np.asarray(vals, dtype=np.float64)
    a = a[np.isfinite(a)]
    if a.size == 0:
        return float('nan'), float('nan')
    return float(a.mean()), float(a.std(ddof=1)) if a.size > 1 else 0.0


# === PART 2 ===


def fmt_ms(mean, std, signed=True):
    if not np.isfinite(mean):
        return 'nan'
    if signed:
        return f'{mean:+.3f}+-{std:.3f}'
    return f'{mean:.3f}+-{std:.3f}'


def write_rows(path, fieldnames, rows):
    with open(path, 'w', newline='', encoding='utf-8') as f:
        w = csv.DictWriter(f, fieldnames=fieldnames)
        w.writeheader()
        for row in rows:
            w.writerow({k: ('{:.10g}'.format(v)) if isinstance(v, float) else v
                        for k, v in row.items()})


def plot_lines(path, title, xs, series, ylabel):
    W, H = 1000, 540
    L, R, T, B = 85, 30, 55, 75
    img = Image.new('RGB', (W, H), 'white')
    d = ImageDraw.Draw(img)
    d.rectangle([L, T, W - R, H - B], outline='black')
    vals = [v for arr in series.values() for v in arr if np.isfinite(v)]
    if not vals:
        return
    lo, hi = min(vals), max(vals)
    if hi - lo < 1e-9:
        hi = lo + 1.0
    pad = 0.05 * (hi - lo)
    lo, hi = lo - pad, hi + pad

    def sx(x):
        if len(xs) <= 1:
            return L + (W - R - L) / 2.0
        return L + (W - R - L) * (x - xs[0]) / (xs[-1] - xs[0])

    def sy(v):
        return H - B - (H - B - T) * (v - lo) / (hi - lo)

    colors = ['#1f77b4', '#d62728', '#2ca02c', '#ff7f0e', '#9467bd']
    for idx, (name, arr) in enumerate(series.items()):
        col = colors[idx % len(colors)]
        pts = [(sx(xs[i]), sy(arr[i])) for i in range(len(xs)) if np.isfinite(arr[i])]
        if len(pts) > 1:
            d.line(pts, fill=col, width=2)
        for p in pts:
            d.ellipse([p[0] - 2, p[1] - 2, p[0] + 2, p[1] + 2], fill=col)
        ly = T + 8 + idx * 17
        d.line([(W - R - 190, ly + 6), (W - R - 155, ly + 6)], fill=col, width=3)
        d.text((W - R - 148, ly), name, fill='black')

    d.text((L, 20), title, fill='black')
    d.text((5, T), f'{hi:.3g}', fill='black')
    d.text((5, H - B - 8), f'{lo:.3g}', fill='black')
    d.text((L, H - B + 18), f'step {xs[0]}..{xs[-1]}', fill='black')
    d.text((5, H - 25), ylabel, fill='black')
    img.save(path)


def box_stats(vals):
    a = np.asarray(vals, dtype=np.float64)
    a = a[np.isfinite(a)]
    if a.size == 0:
        return None
    q1, med, q3 = np.percentile(a, [25, 50, 75])
    return float(a.min()), float(q1), float(med), float(q3), float(a.max())


def plot_boxplot(path, title, values):
    W, H = 1100, 900
    left, right, top, bottom = 140, 30, 70, 70
    rows = len(SIGNAL_NAMES)
    row_h = (H - top - bottom) / rows
    img = Image.new('RGB', (W, H), 'white')
    d = ImageDraw.Draw(img)
    d.text((left, 20), title, fill='black')
    colors = ['#4c78a8', '#f58518', '#54a24b']
    for r, sig in enumerate(SIGNAL_NAMES):
        y0 = top + r * row_h
        y1 = y0 + row_h
        d.text((10, y0 + row_h / 2 - 6), sig, fill='black')
        allv = [v for g in GROUP_NAMES for v in values[sig][g] if np.isfinite(v)]
        if not allv:
            continue
        lo, hi = min(allv), max(allv)
        if hi - lo < 1e-9:
            hi = lo + 1.0
        pad = 0.08 * (hi - lo)
        lo, hi = lo - pad, hi + pad

        def sy(v):
            return y1 - 15 - (y1 - y0 - 30) * (v - lo) / (hi - lo)

        d.line([(left, y0), (left, y1)], fill='black')
        d.text((left - 55, y0), f'{hi:.3g}', fill='black')
        d.text((left - 55, y1 - 12), f'{lo:.3g}', fill='black')
        for gi, g in enumerate(GROUP_NAMES):
            cx = left + 90 + gi * 250
            st = box_stats(values[sig][g])
            if st is None:
                continue
            vmin, q1, med, q3, vmax = st
            col = colors[gi]
            d.line([(cx, sy(vmin)), (cx, sy(vmax))], fill=col, width=2)
            d.line([(cx - 8, sy(vmax)), (cx + 8, sy(vmax))], fill=col, width=2)
            d.line([(cx - 8, sy(vmin)), (cx + 8, sy(vmin))], fill=col, width=2)
            d.rectangle([cx - 35, sy(q3), cx + 35, sy(q1)], outline=col, width=2)
            d.line([(cx - 35, sy(med)), (cx + 35, sy(med))], fill=col, width=3)
            d.text((cx - 30, y1 + 2), g, fill='black')
    img.save(path)


# === PART 3 ===


def train_one(seed, data, args, log):
    log('')
    log(f'--- training seed {seed} ---')
    torch.manual_seed(seed)
    net = PCNet(k=args.k, seed=seed)
    xtr, ytr = data['xtr'], data['ytr']
    xte, yte = data['xte'], data['yte']
    xt = torch.from_numpy(xtr)
    yt = torch.from_numpy(ytr).long()
    xe = torch.from_numpy(xte)
    ye = torch.from_numpy(yte).long()

    mon_idx = torch.arange(min(MONITOR_N, len(xt)))
    xm, ym = xt[mon_idx], yt[mon_idx]
    g = torch.Generator().manual_seed(seed + 1000)

    traj = []
    t0 = time.time()
    for step in range(1, args.steps + 1):
        idx = torch.randint(0, len(xt), (args.bs,), generator=g)
        xb = xt[idx]
        yb = F.one_hot(yt[idx], DOUT).float()
        learn(net, xb, yb, args.T, args.inf_lr, args.lr_w, args.clip)

        if step % args.monitor_every == 0 or step == args.steps:
            h_m, _, e1_m, e2_m, _, _ = collect(net, xm, ym, args.T, args.inf_lr)
            _, logits_m, _, _, _, _ = collect(net, xm, None, args.T, args.inf_lr)
            acc_m = (logits_m.argmax(1) == ym).float().mean().item()
            ar_m, _ = act_rate_of(h_m)
            mean_abs = float(h_m.abs().mean().item())
            n0 = float(e1_m.norm(dim=1).mean().item())
            n1 = float(e2_m.norm(dim=1).mean().item())
            row = {
                'step': step,
                'train_acc': acc_m,
                'mean_abs_h': mean_abs,
                'act_min': float(ar_m.min()),
                'act_med': float(np.median(ar_m)),
                'act_max': float(ar_m.max()),
                'norm_e0': n0,
                'norm_e1': n1,
            }
            traj.append(row)
            log(f'step {step:5d}/{args.steps}  acc={acc_m:.3f}  mean|h|={mean_abs:.3f}  '
                f'act[min/med/max]={ar_m.min():.3f}/{np.median(ar_m):.3f}/{ar_m.max():.3f}  '
                f'||e_hidden||={n0:.4f} ||e_output||={n1:.4f}  ({time.time()-t0:.1f}s)')

    log(f'training finished in {time.time()-t0:.1f}s')

    h_tr, _, e1_tr, e2_tr, z1_tr, _ = collect(net, xt, yt, args.T, args.inf_lr)
    _, logits_tr, _, _, _, _ = collect(net, xt, None, args.T, args.inf_lr)
    h_te, _, _, _, _, _ = collect(net, xe, None, args.T, args.inf_lr)
    _, logits_te, _, _, _, _ = collect(net, xe, None, args.T, args.inf_lr)

    train_acc, train_loss = metrics(logits_tr, yt)
    test_acc, test_loss = metrics(logits_te, ye)
    ar_te, _ = act_rate_of(h_te)
    mean_h_norm = float(h_te.norm(dim=1).mean().item())
    true_load, dup_load, noise_load = load_norms(net.W1)
    dup_med = float(np.median(dup_load))

    train_ok = train_acc >= 0.90
    test_ok = test_acc >= 0.80
    act_ok = bool(ar_te.min() > 0.01 and ar_te.max() < 0.99)
    norm_ok = bool(np.isfinite(mean_h_norm) and mean_h_norm > 0.1)
    passed = bool(train_ok and test_ok and act_ok and norm_ok)

    log(f'final: train_acc={train_acc:.4f} test_acc={test_acc:.4f} '
        f'train_loss={train_loss:.4f} test_loss={test_loss:.4f}')
    log(f'act_rate test min/med/max={ar_te.min():.4f}/{np.median(ar_te):.4f}/{ar_te.max():.4f}  '
        f'mean||h||={mean_h_norm:.4f}')
    log(f'dup_load median={dup_med:.4f}  gate: train={train_ok} test={test_ok} '
        f'act={act_ok} norm={norm_ok} -> {"PASS" if passed else "FAIL"}')

    traj_fields = ['step', 'train_acc', 'mean_abs_h', 'act_min', 'act_med',
                   'act_max', 'norm_e0', 'norm_e1']
    write_rows(OUT / f'trajectory_seed{seed}.csv', traj_fields, traj)
    xs = [r['step'] for r in traj]
    plot_lines(
        OUT / f'trajectory_activity_seed{seed}.png',
        f'seed {seed}: hidden activity',
        xs,
        {
            'mean_abs_h': [r['mean_abs_h'] for r in traj],
            'act_min': [r['act_min'] for r in traj],
            'act_med': [r['act_med'] for r in traj],
            'act_max': [r['act_max'] for r in traj],
        },
        'value',
    )
    plot_lines(
        OUT / f'trajectory_errors_seed{seed}.png',
        f'seed {seed}: layer error norms',
        xs,
        {
            '||e_hidden||': [r['norm_e0'] for r in traj],
            '||e_output||': [r['norm_e1'] for r in traj],
        },
        'mean L2 norm',
    )

    return {
        'seed': seed,
        'net': net,
        'train_acc': train_acc,
        'test_acc': test_acc,
        'train_loss': train_loss,
        'test_loss': test_loss,
        'dup_med': dup_med,
        'gate': {
            'train_ok': train_ok,
            'test_ok': test_ok,
            'act_ok': act_ok,
            'norm_ok': norm_ok,
            'passed': passed,
            'act_min': float(ar_te.min()),
            'act_max': float(ar_te.max()),
            'mean_h_norm': mean_h_norm,
        },
        'h_tr': h_tr,
        'e2_tr': e2_tr,
        'z1_tr': z1_tr,
        'h_te': h_te,
        'logits_te': logits_te,
    }


# === PART 4 ===


def analyze_results(results, data, args, log):
    xte = torch.from_numpy(data['xte'])
    yte = torch.from_numpy(data['yte']).long()

    agg = {s: {'sp': [], 'auc': [], 'ca': [], 'cv': [],
               'sp_sh': [], 'auc_sh': [], 'ca_sh': []}
           for s in SIGNAL_NAMES}
    agg_sh_global = {'sp': [], 'auc': [], 'ca': []}
    seed_metric_rows = []
    group_rows = []
    box_values = {s: {g: [] for g in GROUP_NAMES} for s in SIGNAL_NAMES}

    for res in results:
        seed = res['seed']
        net = res['net']
        log('')
        log(f'--- signals + deletion seed {seed} ---')

        h = res['h_tr'].detach().cpu().numpy().astype(np.float64)
        e2 = res['e2_tr'].detach().cpu().numpy().astype(np.float64)
        z1 = res['z1_tr'].detach().cpu().numpy().astype(np.float64)
        W2 = net.W2.detach().cpu().numpy().astype(np.float64)

        r2 = ols_r2(h)
        var = h.var(axis=0)
        var_bad = var < 1e-6
        unique_var = (1.0 - r2) * var
        mean_abs_h = np.abs(h).mean(axis=0)
        act_rate, _ = act_rate_of(res['h_tr'])
        u_flux = mean_abs_h * np.linalg.norm(W2, axis=0)
        sal_raw = (e2 @ W2) * (z1 > 0).astype(np.float64)
        u_sal = np.abs(sal_raw).mean(axis=0)

        true_load, dup_load, noise_load = load_norms(net.W1)
        ess = np.zeros(net.K, dtype=bool)
        red = np.zeros(net.K, dtype=bool)
        use = np.zeros(net.K, dtype=bool)
        ess[top5(true_load)] = True
        red[top5(dup_load)] = True
        use[top5(noise_load)] = True
        others = (red | use) & ~ess

        log(f'groups: essential={ess.sum()} redundant={red.sum()} useless={use.sum()} '
            f'AUC-others={others.sum()} overlaps(ess&red)={int((ess & red).sum())} '
            f'(ess&use)={int((ess & use).sum())}')

        _, base_logits, _, _, _, _ = collect(net, xte, None, args.T, args.inf_lr)
        base_acc, base_loss = metrics(base_logits, yte)

        zero = drop_unit(net, -1)
        _, zlog, _, _, _, _ = collect(zero, xte[:128], None, args.T, args.inf_lr)
        _, blog, _, _, _, _ = collect(net, xte[:128], None, args.T, args.inf_lr)
        allclose_ok = bool(torch.allclose(zlog, blog, atol=1e-6, rtol=0))
        assert allclose_ok, '0-drop output mismatch'
        assert n_params(zero) == n_params(net), '0-drop changed parameter count'
        one = drop_unit(net, 0)
        assert n_params(one) < n_params(net), 'one-drop did not reduce parameters'
        log(f'unit test: 0-drop allclose(atol=1e-6)=True; '
            f'params {n_params(net)} -> {n_params(one)} after one deletion')

        delta_acc = np.empty(net.K, dtype=np.float64)
        delta_loss = np.empty(net.K, dtype=np.float64)
        for i in range(net.K):
            dn = drop_unit(net, i)
            _, lg, _, _, _, _ = collect(dn, xte, None, args.T, args.inf_lr)
            a, l = metrics(lg, yte)
            delta_acc[i] = a - base_acc
            delta_loss[i] = l - base_loss

        rows = []
        for i in range(net.K):
            members = []
            if ess[i]:
                members.append('essential')
            if red[i]:
                members.append('redundant')
            if use[i]:
                members.append('useless')
            rows.append({
                'seed': seed,
                'unit_id': i,
                'r2': float(r2[i]),
                'var': float(var[i]),
                'var_unreliable': bool(var_bad[i]),
                'unique_var': float(unique_var[i]),
                'u_flux': float(u_flux[i]),
                'u_saliency': float(u_sal[i]),
                'mean_abs_h': float(mean_abs_h[i]),
                'act_rate': float(act_rate[i]),
                'true_load': float(true_load[i]),
                'dup_load': float(dup_load[i]),
                'noise_load': float(noise_load[i]),
                'is_essential': bool(ess[i]),
                'is_redundant': bool(red[i]),
                'is_useless': bool(use[i]),
                'group_membership': '|'.join(members),
                'delta_acc': float(delta_acc[i]),
                'delta_loss': float(delta_loss[i]),
            })
        write_rows(OUT / f'unit_metrics_seed{seed}.csv', list(rows[0].keys()), rows)

        for gname, mask in (('essential', ess), ('redundant', red), ('useless', use)):
            da = delta_acc[mask]
            dl = delta_loss[mask]
            group_rows.append({
                'seed': seed,
                'group': gname,
                'n': int(mask.sum()),
                'delta_acc_mean': float(da.mean()),
                'delta_acc_std': float(da.std(ddof=1)) if da.size > 1 else 0.0,
                'delta_acc_median': float(np.median(da)),
                'delta_loss_mean': float(dl.mean()),
                'delta_loss_std': float(dl.std(ddof=1)) if dl.size > 1 else 0.0,
                'delta_loss_median': float(np.median(dl)),
            })
            log(f'delete {gname:9s} n={mask.sum():2d}  '
                f'dAcc mean/med={da.mean():+.4f}/{np.median(da):+.4f}  '
                f'dLoss mean/med={dl.mean():+.4f}/{np.median(dl):+.4f}')

        rng = np.random.default_rng(seed + 12345)
        sig_values = {'R2': r2, 'unique_var': unique_var,
                      'U_flux': u_flux, 'U_saliency': u_sal}
        for sname in SIGNAL_NAMES:
            sig = sig_values[sname]
            sp = spearman(sig, delta_loss)
            auc = auc_score(sig[ess | others], ess[ess | others])
            ca = spearman(sig, act_rate)
            cv = spearman(sig, var)
            sp_sh, auc_sh, ca_sh = [], [], []
            for _ in range(N_SHUFFLE):
                p = rng.permutation(sig)
                sp_sh.append(spearman(p, delta_loss))
                auc_sh.append(auc_score(p[ess | others], ess[ess | others]))
                ca_sh.append(spearman(p, act_rate))
            sp_m, sp_s = nan_ms(sp_sh)
            auc_m, auc_s = nan_ms(auc_sh)
            ca_m, ca_s = nan_ms(ca_sh)
            agg[sname]['sp'].append(sp)
            agg[sname]['auc'].append(auc)
            agg[sname]['ca'].append(ca)
            agg[sname]['cv'].append(cv)
            agg[sname]['sp_sh'].append(sp_m)
            agg[sname]['auc_sh'].append(auc_m)
            agg[sname]['ca_sh'].append(ca_m)
            agg_sh_global['sp'].append(sp_m)
            agg_sh_global['auc'].append(auc_m)
            agg_sh_global['ca'].append(ca_m)
            seed_metric_rows.append({
                'seed': seed,
                'signal': sname,
                'sp_dloss': sp,
                'auc': auc,
                'corr_act_rate': ca,
                'corr_var': cv,
                'sp_sh_mean': sp_m,
                'sp_sh_std': sp_s,
                'auc_sh_mean': auc_m,
                'auc_sh_std': auc_s,
                'corr_act_sh_mean': ca_m,
                'corr_act_sh_std': ca_s,
            })
            log(f'signal {sname:11s} sp(dLoss)={sp:+.3f}  AUC={auc:.3f}  '
                f'corr(act)={ca:+.3f}  corr(var)={cv:+.3f}  '
                f'shuffled sp={sp_m:+.3f} AUC={auc_m:.3f}')

            for gname, mask in (('essential', ess), ('redundant', red), ('useless', use)):
                box_values[sname][gname].extend(sig[mask].tolist())

    write_rows(OUT / 'signal_metrics_per_seed.csv',
               list(seed_metric_rows[0].keys()), seed_metric_rows)
    write_rows(OUT / 'deletion_by_group.csv',
               list(group_rows[0].keys()), group_rows)

    plot_boxplot(OUT / 'boxplot_signals_by_group.png',
                 'signals by ground-truth group (all seeds)', box_values)

    summary_rows = []
    for sname in SIGNAL_NAMES:
        d = agg[sname]
        sp_m, sp_s = nan_ms(d['sp'])
        auc_m, auc_s = nan_ms(d['auc'])
        ca_m, ca_s = nan_ms(d['ca'])
        cv_m, cv_s = nan_ms(d['cv'])
        spsh_m, spsh_s = nan_ms(d['sp_sh'])
        aucsh_m, aucsh_s = nan_ms(d['auc_sh'])
        cash_m, cash_s = nan_ms(d['ca_sh'])
        summary_rows.append({
            'signal': sname,
            'sp_dloss_mean': sp_m,
            'sp_dloss_std': sp_s,
            'auc_mean': auc_m,
            'auc_std': auc_s,
            'corr_act_mean': ca_m,
            'corr_act_std': ca_s,
            'corr_var_mean': cv_m,
            'corr_var_std': cv_s,
            'sp_sh_mean': spsh_m,
            'sp_sh_std': spsh_s,
            'auc_sh_mean': aucsh_m,
            'auc_sh_std': aucsh_s,
            'corr_act_sh_mean': cash_m,
            'corr_act_sh_std': cash_s,
        })

    sp_m, sp_s = nan_ms(agg_sh_global['sp'])
    auc_m, auc_s = nan_ms(agg_sh_global['auc'])
    ca_m, ca_s = nan_ms(agg_sh_global['ca'])
    summary_rows.append({
        'signal': 'shuffled_control',
        'sp_dloss_mean': sp_m,
        'sp_dloss_std': sp_s,
        'auc_mean': auc_m,
        'auc_std': auc_s,
        'corr_act_mean': ca_m,
        'corr_act_std': ca_s,
        'corr_var_mean': float('nan'),
        'corr_var_std': float('nan'),
        'sp_sh_mean': sp_m,
        'sp_sh_std': sp_s,
        'auc_sh_mean': auc_m,
        'auc_sh_std': auc_s,
        'corr_act_sh_mean': ca_m,
        'corr_act_sh_std': ca_s,
    })
    write_rows(OUT / 'final_table.csv', list(summary_rows[0].keys()), summary_rows)

    log('')
    log('FINAL TABLE (mean +- std over seeds)')
    log('signal        | Spearman vs dLoss | AUC(essential vs others) | corr(act_rate)')
    for row in summary_rows:
        log(f"{row['signal']:13s} | {fmt_ms(row['sp_dloss_mean'], row['sp_dloss_std']):17s} | "
            f"{fmt_ms(row['auc_mean'], row['auc_std'], signed=False):24s} | "
            f"{fmt_ms(row['corr_act_mean'], row['corr_act_std'])}")
    log('')
    log(f'saved -> {OUT / "final_table.csv"}')
    log(f'saved -> {OUT / "unit_metrics_seed*.csv"}')
    log(f'saved -> {OUT / "deletion_by_group.csv"}')
    log(f'saved -> {OUT / "boxplot_signals_by_group.png"}')


# === PART 5 ===


def parse_seeds(text):
    return tuple(int(s) for s in text.split(',') if s.strip())


def build_data(sigma):
    xtr, ytr = make_data(N_TRAIN, sigma, DATA_SEED)
    xte, yte = make_data(N_TEST, sigma, DATA_SEED + 1)
    xtr, xte, mu, sd = standardize(xtr, xte)
    return {'xtr': xtr.astype(np.float32), 'ytr': ytr,
            'xte': xte.astype(np.float32), 'yte': yte,
            'mu': mu, 'sd': sd}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--seeds', default=','.join(str(s) for s in DEFAULT_SEEDS))
    ap.add_argument('--sigma', type=float, default=DEFAULT_SIGMA)
    ap.add_argument('--k', type=int, default=K_DEFAULT)
    ap.add_argument('--T', type=int, default=T_DEFAULT)
    ap.add_argument('--inf-lr', type=float, default=INF_LR_DEFAULT)
    ap.add_argument('--bs', type=int, default=BS_DEFAULT)
    ap.add_argument('--steps', type=int, default=STEPS_DEFAULT)
    ap.add_argument('--lr-w', type=float, default=LR_W_DEFAULT)
    ap.add_argument('--clip', type=float, default=CLIP_DEFAULT)
    ap.add_argument('--monitor-every', type=int, default=MONITOR_EVERY)
    ap.add_argument('--auto-retry-sigma', action='store_true', default=True)
    ap.add_argument('--no-auto-retry', dest='auto_retry_sigma', action='store_false')
    args = ap.parse_args()
    seeds = parse_seeds(args.seeds)

    logf = open(OUT / 'synth_pc_signals.log', 'w', encoding='utf-8')

    def log(msg=''):
        print(msg)
        logf.write(str(msg) + '\n')
        logf.flush()

    log('=== synth PC: four per-unit signals vs ground-truth deletion ===')
    log(f'seeds={seeds}  K={args.k}  T={args.T}  inf_lr={args.inf_lr}  '
        f'bs={args.bs}  steps={args.steps}  lr_w={args.lr_w}  clip={args.clip}')
    log(f'data: N_train={N_TRAIN} N_test={N_TEST} data_seed={DATA_SEED} '
        f'sigma={args.sigma}  monitor_every={args.monitor_every}')

    sigma = args.sigma
    results = None
    data = None
    for attempt in range(2):
        data = build_data(sigma)
        log('')
        log(f'=== attempt {attempt + 1}: duplicate-noise sigma={sigma} ===')
        results = [train_one(s, data, args, log) for s in seeds]
        dup_meds = [r['dup_med'] for r in results]
        passed = all(r['gate']['passed'] for r in results)
        dup_ok = all(m >= 0.1 for m in dup_meds)
        log('')
        log(f'attempt {attempt + 1}: gates passed={passed}  dup_load medians='
            + ', '.join(f'{m:.4f}' for m in dup_meds) + f'  dup_ok={dup_ok}')
        if passed and dup_ok:
            break
        if not dup_ok and args.auto_retry_sigma and sigma < 0.8:
            log('duplicate dims ignored (dup_load median < 0.1): retrying with sigma=0.8')
            sigma = 0.8
            continue
        break

    if not all(r['gate']['passed'] for r in results):
        log('')
        log('STOP: convergence gate failed. Signals are NOT computed.')
        for r in results:
            g = r['gate']
            log(f"  seed {r['seed']}: train_acc={r['train_acc']:.4f} "
                f"test_acc={r['test_acc']:.4f} act_min={g['act_min']:.4f} "
                f"act_max={g['act_max']:.4f} mean||h||={g['mean_h_norm']:.4f}")
        log('See trajectory_*.csv/png for the collapse curves. Adjust --inf-lr, --T, or --k.')
        logf.close()
        return 2

    if any(r['dup_med'] < 0.1 for r in results):
        log('STOP: at least one seed ignored the duplicate dimensions (dup_load < 0.1).')
        log('Retry with --sigma 0.8 or --no-auto-retry to inspect the failure.')
        logf.close()
        return 3

    analyze_results(results, data, args, log)
    log('')
    log('[done]')
    logf.close()
    return 0


if __name__ == '__main__':
    sys.exit(main())
