"""Regression PC: T_train sweep + BP same-target reference + Bayes ceiling.

Generative model (per sample):
    z ~ N(0, I_10)
    x[0:10]  = z      + N(0, sigma^2 I_10)    first noisy view of every z
    x[10:20] = z[0:5] + N(0, sigma^2 I_5)     second noisy view of z[0:5]
    f(z) = sin(z0*z1) + z2^2 - log1p(|z3|) + tanh(z4)*z0
    y = (f(z) - mean_train) / std_train        (so var(y) ~ 1)

Model: 20 -> K=20 ReLU -> 1 linear.
PC:   layer0 clamped to x, layer1 hidden free, layer2 clamped to y.
      energy = ||h - relu(W1 x + b1)||^2 + ||y - (W2 h + b2)||^2.

Gate (all four required):
    train R^2 >= 0.92
    test  R^2 >= 0.90
    no dead unit: min act_rate >= 0.01
    activity not collapsed: mean(|h|) > 1e-3

Incremental summary is appended to results/reg/sweep_summary.csv every
MONITOR steps and once per T as a FINAL row, so results are readable even
if the process is interrupted or its stdout is lost.

Run: .venv\\Scripts\\python.exe -u pc\\reg_pc_sweep.py
"""

import csv
import time
import argparse
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

OUT = Path(__file__).resolve().parent / 'results' / 'reg'
OUT.mkdir(parents=True, exist_ok=True)
CSV = OUT / 'sweep_summary.csv'
LOG = OUT / 'reg_pc_sweep.log'

DIN, K = 20, 20
N_TRAIN, N_TEST = 20000, 5000
SEED = 2026
SIGMA = 0.5
BS = 128
STEPS = 3000
T_LIST = (25, 50, 100, 200)
INF_LR = 0.10
LR_W = 0.01
CLIP = 5.0
MONITOR = 250

FIELDS = ['kind', 'T', 'step', 'train_r2', 'test_r2', 'mean_abs_h',
          'min_act_rate', 'med_act_rate', 'elapsed_s', 'norm_e1', 'norm_e2',
          'gate_passed']

_logf = open(LOG, 'w', encoding='utf-8')


def log(msg=''):
    print(msg, flush=True)
    _logf.write(str(msg) + '\n')
    _logf.flush()


def append_row(row):
    with open(CSV, 'a', newline='', encoding='utf-8') as f:
        w = csv.DictWriter(f, fieldnames=FIELDS)
        w.writerow({k: ('{:.10g}'.format(v) if isinstance(v, float) else v)
                    for k, v in row.items()})


def base_row(**kw):
    r = {k: '' for k in FIELDS}
    r.update(kw)
    return r


def f_true(z):
    z0, z1, z2, z3, z4 = (z[:, i] for i in range(5))
    return np.sin(z0 * z1) + z2 ** 2 - np.log1p(np.abs(z3)) + np.tanh(z4) * z0


def make_data(n, seed):
    rng = np.random.default_rng(seed)
    z = rng.standard_normal((n, 10))
    x = np.empty((n, 20), dtype=np.float64)
    x[:, 0:10] = z + SIGMA * rng.standard_normal((n, 10))
    x[:, 10:20] = z + SIGMA * rng.standard_normal((n, 10))
    return x, f_true(z)


def r2_np(pred, y):
    pred = np.asarray(pred, dtype=np.float64).reshape(-1)
    y = np.asarray(y, dtype=np.float64).reshape(-1)
    ss_res = float(((pred - y) ** 2).sum())
    ss_tot = float(((y - y.mean()) ** 2).sum())
    return 1.0 - ss_res / ss_tot if ss_tot > 1e-12 else float('nan')


def r2_torch(pred, y):
    p = pred.detach().reshape(-1)
    y = y.detach().reshape(-1)
    ss_res = float(((p - y) ** 2).sum())
    ss_tot = float(((y - y.mean()) ** 2).sum())
    return 1.0 - ss_res / ss_tot if ss_tot > 1e-12 else float('nan')


def bayes_r2(xraw, yte_std, ym, ys, seed=7, M=400):
    """Estimate the Bayes-optimal R^2 given x: E[f(z)|x] via posterior MC."""
    rng = np.random.default_rng(seed)
    n = len(xraw)
    a = xraw[:, 0:10]
    b = xraw[:, 10:20]
    prec = 1.0 + 2.0 / SIGMA ** 2
    pm = np.empty((n, 10))
    pv = np.empty((n, 10))
    pm[:, 0:10] = (a + b) / SIGMA ** 2 / prec
    pv[:, 0:10] = 1.0 / prec
    sd = np.sqrt(pv)
    acc = np.zeros(n)
    for _ in range(M):
        zs = pm + sd * rng.standard_normal((n, 10))
        acc += f_true(zs)
    pred = (acc / M - ym) / ys
    return r2_np(pred, yte_std)


def build_data():
    xtr_raw, ytr_raw = make_data(N_TRAIN, SEED)
    xte_raw, yte_raw = make_data(N_TEST, SEED + 1)
    mu = xtr_raw.mean(0, keepdims=True)
    sd = xtr_raw.std(0, keepdims=True)
    sd[sd < 1e-8] = 1.0
    xtr = ((xtr_raw - mu) / sd).astype(np.float32)
    xte = ((xte_raw - mu) / sd).astype(np.float32)
    ym, ys = float(ytr_raw.mean()), float(ytr_raw.std())
    if ys < 1e-8:
        ys = 1.0
    ytr = ((ytr_raw - ym) / ys).astype(np.float32)
    yte = ((yte_raw - ym) / ys).astype(np.float32)
    bte = bayes_r2(xte_raw, yte.astype(np.float64), ym, ys)
    return {'xtr': xtr, 'ytr': ytr, 'xte': xte, 'yte': yte, 'bayes_test_r2': bte}


class PCNet:
    def __init__(self, seed, k=K):
        g = torch.Generator().manual_seed(seed + 7000)
        self.W1 = torch.randn(k, DIN, generator=g) * (2.0 / DIN) ** 0.5
        self.b1 = torch.zeros(k)
        self.W2 = torch.randn(1, k, generator=g) * (2.0 / k) ** 0.5
        self.b2 = torch.zeros(1)
        self.k = k

    def infer(self, x, y, T, ilr):
        z1 = x @ self.W1.T + self.b1
        h = F.relu(z1)
        z2 = h @ self.W2.T + self.b2
        y_act = z2.clone() if y is None else y
        for _ in range(T):
            z1 = x @ self.W1.T + self.b1
            z2 = h @ self.W2.T + self.b2
            e1 = h - F.relu(z1)
            e2 = y_act - z2
            h = h - 2.0 * ilr * (e1 - e2 @ self.W2)
            if y is None:
                y_act = y_act - 2.0 * ilr * e2
        z1 = x @ self.W1.T + self.b1
        z2 = h @ self.W2.T + self.b2
        e1 = h - F.relu(z1)
        e2 = y_act - z2
        return h, z2, e1, e2, z1, y_act

    def learn(self, x, y, T, ilr, lr_w, clip):
        h, z2, e1, e2, z1, _ = self.infer(x, y, T, ilr)
        d1 = e1 * (z1 > 0).float()
        n = x.shape[0]
        u1 = (2.0 * (d1.T @ x) / n).clamp(-clip, clip)
        u2 = (2.0 * (e2.T @ h) / n).clamp(-clip, clip)
        self.W1 += lr_w * u1
        self.b1 += lr_w * (2.0 * d1.mean(0)).clamp(-clip, clip)
        self.W2 += lr_w * u2
        self.b2 += lr_w * (2.0 * e2.mean(0)).clamp(-clip, clip)

    def forward(self, x):
        return F.relu(x @ self.W1.T + self.b1) @ self.W2.T + self.b2


def act_rate(h):
    hn = h.detach().cpu().numpy()
    mx = float(hn.max()) if hn.size else 0.0
    if mx <= 0.0:
        return np.zeros(hn.shape[1], dtype=np.float64), mx
    return (hn > 0.01 * mx).mean(axis=0), mx


@torch.no_grad()
def evaluate(net, xt, yt, xe, ye, T, ilr, mon_n=1000):
    tr2 = r2_torch(net.forward(xt), yt)
    ter2 = r2_torch(net.forward(xe), ye)
    he = F.relu(xe @ net.W1.T + net.b1)
    ar, _ = act_rate(he)
    mabs = float(he.abs().mean().item())
    h, z2, e1, e2, z1, _ = net.infer(xt[:mon_n], yt[:mon_n].view(-1, 1), T, ilr)
    ne1 = float(e1.norm(dim=1).mean().item())
    ne2 = float(e2.norm(dim=1).mean().item())
    return tr2, ter2, mabs, float(ar.min()), float(np.median(ar)), ne1, ne2


def bp_reference(xt, yt, xe, ye, seed=0, steps=5000, lr=1e-3, bs=128):
    torch.manual_seed(seed)
    model = torch.nn.Sequential(torch.nn.Linear(DIN, K), torch.nn.ReLU(),
                                torch.nn.Linear(K, 1))
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    g = torch.Generator().manual_seed(seed + 1000)
    yt_c = yt.view(-1, 1)
    for _ in range(steps):
        idx = torch.randint(0, len(xt), (bs,), generator=g)
        opt.zero_grad()
        F.mse_loss(model(xt[idx]), yt_c[idx]).backward()
        opt.step()
    with torch.no_grad():
        return r2_torch(model(xt), yt), r2_torch(model(xe), ye)


def plot_lines(path, title, xs, series, ylabel):
    try:
        from PIL import Image, ImageDraw
    except Exception:
        return
    W, H = 1000, 540
    L, R, Tt, B = 85, 30, 55, 75
    img = Image.new('RGB', (W, H), 'white')
    d = ImageDraw.Draw(img)
    d.rectangle([L, Tt, W - R, H - B], outline='black')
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
        return H - B - (H - B - Tt) * (v - lo) / (hi - lo)

    colors = ['#1f77b4', '#d62728', '#2ca02c', '#ff7f0e', '#9467bd']
    for idx, (name, arr) in enumerate(series.items()):
        col = colors[idx % len(colors)]
        pts = [(sx(xs[i]), sy(arr[i])) for i in range(len(xs))
               if i < len(arr) and np.isfinite(arr[i])]
        if len(pts) > 1:
            d.line(pts, fill=col, width=2)
        for p in pts:
            d.ellipse([p[0] - 2, p[1] - 2, p[0] + 2, p[1] + 2], fill=col)
        ly = Tt + 8 + idx * 17
        d.line([(W - R - 190, ly + 6), (W - R - 155, ly + 6)], fill=col, width=3)
        d.text((W - R - 148, ly), str(name), fill='black')

    d.text((L, 20), title, fill='black')
    d.text((5, Tt), f'{hi:.3g}', fill='black')
    d.text((5, H - B - 8), f'{lo:.3g}', fill='black')
    d.text((L, H - B + 18), f'step {xs[0]}..{xs[-1]}', fill='black')
    d.text((5, H - 25), ylabel, fill='black')
    img.save(path)


def main():
    global SIGMA, INF_LR, LR_W, STEPS, T_LIST, CSV
    torch.set_num_threads(8)
    ap = argparse.ArgumentParser()
    ap.add_argument('--sigma', type=float, default=SIGMA)
    ap.add_argument('--inf-lr', type=float, default=INF_LR)
    ap.add_argument('--lr-w', type=float, default=LR_W)
    ap.add_argument('--steps', type=int, default=STEPS)
    ap.add_argument('--T', default=','.join(str(t) for t in T_LIST))
    ap.add_argument('--tag', default='')
    args = ap.parse_args()
    SIGMA = args.sigma
    INF_LR = args.inf_lr
    LR_W = args.lr_w
    STEPS = args.steps
    T_LIST = tuple(int(t) for t in args.T.split(',') if t.strip())
    if args.tag:
        CSV = OUT / f'sweep_summary_{args.tag}.csv'
    with open(CSV, 'w', newline='', encoding='utf-8') as f:
        csv.DictWriter(f, fieldnames=FIELDS).writeheader()

    data = build_data()
    xt = torch.from_numpy(data['xtr'])
    yt = torch.from_numpy(data['ytr']).long().float()
    xe = torch.from_numpy(data['xte'])
    ye = torch.from_numpy(data['yte']).long().float()
    yt_c = yt.view(-1, 1)

    log('=== regression PC: T_train sweep ===')
    log(f'K={K} steps={STEPS} bs={BS} inf_lr={INF_LR} lr_w={LR_W} '
        f'clip={CLIP} sigma={SIGMA}')
    log(f'Bayes-optimal test R^2 estimate = {data["bayes_test_r2"]:.4f}')

    append_row(base_row(kind='BAYES', T='BAYES', step='',
                        train_r2='', test_r2=data['bayes_test_r2'],
                        mean_abs_h='', min_act_rate='', med_act_rate='',
                        elapsed_s='', norm_e1='', norm_e2='', gate_passed=''))

    trajectories = {}
    summary = []
    for T in T_LIST:
        log('')
        log(f'--- T_train = {T} ---')
        net = PCNet(SEED)
        g = torch.Generator().manual_seed(SEED + 1000)
        t0 = time.time()
        traj = {'step': [], 'train_r2': [], 'test_r2': [], 'mean_abs_h': [],
                'min_act_rate': [], 'med_act_rate': [], 'norm_e1': [], 'norm_e2': []}
        for step in range(1, STEPS + 1):
            idx = torch.randint(0, len(xt), (BS,), generator=g)
            net.learn(xt[idx], yt_c[idx], T, INF_LR, LR_W, CLIP)
            if step % MONITOR == 0 or step == STEPS:
                tr2, ter2, mabs, minar, medar, ne1, ne2 = evaluate(
                    net, xt, yt, xe, ye, T, INF_LR)
                el = time.time() - t0
                append_row(base_row(kind='STEP', T=T, step=step, train_r2=tr2,
                                    test_r2=ter2, mean_abs_h=mabs,
                                    min_act_rate=minar, med_act_rate=medar,
                                    elapsed_s=el, norm_e1=ne1, norm_e2=ne2))
                for k, v in (('step', step), ('train_r2', tr2), ('test_r2', ter2),
                             ('mean_abs_h', mabs), ('min_act_rate', minar),
                             ('med_act_rate', medar), ('norm_e1', ne1),
                             ('norm_e2', ne2)):
                    traj[k].append(v)
                log(f'  step {step:5d}/{STEPS}  train_r2={tr2:.4f} test_r2={ter2:.4f} '
                    f'mean|h|={mabs:.4f} act[min/med]={minar:.3f}/{medar:.3f} '
                    f'e1={ne1:.4f} e2={ne2:.4f}  ({el:.1f}s)')
        trajectories[T] = traj
        tr2, ter2, mabs, minar, medar, ne1, ne2 = evaluate(
            net, xt, yt, xe, ye, T, INF_LR)
        gate = bool(tr2 >= 0.92 and ter2 >= 0.90 and minar >= 0.01 and mabs > 1e-3)
        append_row(base_row(kind='FINAL', T=T, step=STEPS, train_r2=tr2,
                            test_r2=ter2, mean_abs_h=mabs, min_act_rate=minar,
                            med_act_rate=medar, elapsed_s=time.time() - t0,
                            norm_e1=ne1, norm_e2=ne2, gate_passed=gate))
        summary.append((T, tr2, ter2, mabs, minar, gate))
        log(f'  FINAL T={T}: train_r2={tr2:.4f} test_r2={ter2:.4f} '
            f'min_act={minar:.3f} mean|h|={mabs:.4f} gate={"PASS" if gate else "FAIL"}')

    log('')
    log('--- BP same-target reference (MSE regression, K=20) ---')
    btr, bte = bp_reference(xt, yt, xe, ye)
    append_row(base_row(kind='BP', T='BP', step=5000, train_r2=btr, test_r2=bte,
                        mean_abs_h='', min_act_rate='', med_act_rate='',
                        elapsed_s='', norm_e1='', norm_e2='', gate_passed=''))
    log(f'  BP train_r2={btr:.4f} test_r2={bte:.4f}')
    log(f'  Bayes ceiling test_r2={data["bayes_test_r2"]:.4f}')

    if trajectories:
        xs = trajectories[T_LIST[0]]['step']
        plot_lines(OUT / 'r2_test_vs_steps.png',
                   'test R^2 vs step (one curve per T_train)', xs,
                   {f'T={T}': trajectories[T]['test_r2'] for T in T_LIST},
                   'test R^2')
        plot_lines(OUT / 'r2_train_vs_steps.png',
                   'train R^2 vs step (one curve per T_train)', xs,
                   {f'T={T}': trajectories[T]['train_r2'] for T in T_LIST},
                   'train R^2')
        plot_lines(OUT / 'activity_vs_steps.png',
                   'mean(|h|) vs step (one curve per T_train)', xs,
                   {f'T={T}': trajectories[T]['mean_abs_h'] for T in T_LIST},
                   'mean |h|')

    log('')
    log('SUMMARY (T | train_r2 | test_r2 | min_act | mean|h| | gate)')
    for T, tr2, ter2, mabs, minar, gate in summary:
        log(f'  T={T:3d} | {tr2:.4f} | {ter2:.4f} | {minar:.3f} | {mabs:.4f} | '
            f'{"PASS" if gate else "FAIL"}')
    log(f'  BP   | {btr:.4f} | {bte:.4f} | - | - | reference')
    log(f'  BAYES| - | {data["bayes_test_r2"]:.4f} | - | - | ceiling')
    log('')
    log(f'saved -> {CSV}')
    log(f'saved -> {OUT / "r2_test_vs_steps.png"}')
    _logf.close()


if __name__ == '__main__':
    main()
