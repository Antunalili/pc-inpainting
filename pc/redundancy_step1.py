"""Step 1: measure per-unit redundancy in the trained PC autoencoder.

Rebuilds the exact pc_gen.py network (SEED=0, 600 steps), runs the full
settling pass on N=2000 test images, records the hidden activity matrix A,
then fits one OLS per unit using the other units of the same layer.

R2_i = 1 - SS_res / SS_tot, OLS with intercept.
A Gaussian random matrix of the same shape is run through the identical
pipeline as the control for spurious R2.

Run: .venv/Scripts/python.exe pc/redundancy_step1.py
"""

import csv
import time

import numpy as np
import torch

from pc_gen import (
    PCAutoencoder,
    load_mnist,
    eval_mse,
    BS,
    STEPS,
    LR,
    SEED,
    OUT,
    T,
    INF_LR,
)

N_SAMPLES = 2000
SAMPLE_SEED = 2026             # which test images are used
RANDOM_SEED = SAMPLE_SEED + 1  # Gaussian control matrix
VAR_EPS = 1e-8
BATCH = 512


def train_net(tr):
    """Same deterministic recipe as pc_gen.py / pc_inpaint.py."""
    torch.manual_seed(SEED)
    net = PCAutoencoder()
    opt = torch.optim.Adam(net.params, lr=LR)
    g = torch.Generator().manual_seed(SEED + 1234)
    for _ in range(STEPS):
        idx = torch.randint(0, len(tr), (BS,), generator=g)
        x = torch.stack([tr[i][0].view(-1) for i in idx.tolist()])
        net.learn(x, opt)
    return net


@torch.no_grad()
def collect_acts(net, te, n, seed):
    """Full settling with the model's own T / INF_LR; return A and indices."""
    g = torch.Generator().manual_seed(seed)
    idx = torch.randperm(len(te), generator=g)[:n]
    xs = torch.stack([te[int(i)][0].view(-1) for i in idx])
    chunks = []
    for s in range(0, n, BATCH):
        r1, _, _, _, _, _ = net.infer(xs[s:s + BATCH], T=T, lr=INF_LR)
        chunks.append(r1)
    acts = torch.cat(chunks, dim=0).double().numpy()
    return acts, idx.numpy()


def redundancy_r2(A):
    """OLS R2 of each column predicted by all other columns + intercept."""
    n, k = A.shape
    r2 = np.full(k, np.nan, dtype=np.float64)
    for i in range(k):
        y = A[:, i]
        ss_tot = float(np.sum((y - y.mean()) ** 2))
        if ss_tot < VAR_EPS:
            continue
        X = np.delete(A, i, axis=1)
        Xd = np.column_stack([np.ones(n, dtype=np.float64), X])
        coef, *_ = np.linalg.lstsq(Xd, y, rcond=None)
        resid = y - Xd @ coef
        r2[i] = 1.0 - float(np.sum(resid ** 2)) / ss_tot
    return r2


def summarize(r2):
    valid = r2[~np.isnan(r2)]
    q25, med, q75 = np.percentile(valid, [25, 50, 75])
    return {
        "n_valid": int(valid.size),
        "q25": float(q25),
        "median": float(med),
        "q75": float(q75),
        "frac_gt_0.9": float(np.mean(valid > 0.9)),
        "frac_lt_0.5": float(np.mean(valid < 0.5)),
    }


def main():
    logf = open(OUT / "redundancy_step1.log", "w", encoding="utf-8")

    def log(msg):
        print(msg)
        logf.write(str(msg) + "\n")
        logf.flush()

    log("=== redundancy step 1 ===")
    log(f"seeds: model=SEED={SEED}, sample=SAMPLE_SEED={SAMPLE_SEED}, "
        f"random_control=RANDOM_SEED={RANDOM_SEED}")
    log(f"settling: T={T}, INF_LR={INF_LR} (pc_gen defaults)")

    tr, te = load_mnist()
    t0 = time.time()
    net = train_net(tr)
    train_secs = time.time() - t0
    train_mse = eval_mse(net, tr)
    test_mse = eval_mse(net, te)
    log(f"rebuilt net: {STEPS} steps in {train_secs:.1f}s  "
        f"train_mse={train_mse:.4f}  test_mse={test_mse:.4f}")
    log("expected from pc_gen.log: train_mse=0.0060  test_mse=0.0059")
    if abs(test_mse - 0.0059) > 5e-4:
        log("WARNING: rebuilt net does not match pc_gen.log; check determinism")

    t0 = time.time()
    A, idx = collect_acts(net, te, N_SAMPLES, SAMPLE_SEED)
    log(f"collected acts: A={A.shape} in {time.time() - t0:.1f}s")
    n, k = A.shape
    log(f"N={n}  K={k}  (null R2 for random data is ~(K-1)/(N-1)="
        f"{(k - 1) / (n - 1):.4f})")

    t0 = time.time()
    r2 = redundancy_r2(A)
    log(f"OLS R2 done in {time.time() - t0:.1f}s")

    mean = A.mean(axis=0)
    std = A.std(axis=0)
    max_act = float(A.max())
    act_rate = (A > 0.01 * max_act).mean(axis=0)

    with np.errstate(invalid="ignore", divide="ignore"):
        corr = np.corrcoef(A, rowvar=False)

    np.save(OUT / "acts.npy", A)
    np.save(OUT / "corr_layer0.npy", corr)
    np.save(OUT / "sample_idx.npy", idx)

    with open(OUT / "unit_stats.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["unit_id", "layer", "mean", "std", "act_rate", "r2_redundancy"])
        for i in range(k):
            w.writerow([
                i,
                0,
                f"{mean[i]:.8g}",
                f"{std[i]:.8g}",
                f"{act_rate[i]:.8g}",
                "" if np.isnan(r2[i]) else f"{r2[i]:.8g}",
            ])

    torch.save(
        {
            "W1": net.W1.detach().clone(),
            "b1": net.b1.detach().clone(),
            "W2": net.W2.detach().clone(),
            "b2": net.b2.detach().clone(),
            "h": k,
            "seed": SEED,
            "steps": STEPS,
            "test_mse": test_mse,
        },
        OUT / "pc_ae.pt",
    )

    rng = np.random.default_rng(RANDOM_SEED)
    A_rand = rng.standard_normal((n, k))
    r2_rand = redundancy_r2(A_rand)

    s = summarize(r2)
    sr = summarize(r2_rand)

    log("")
    log("--- real network ---")
    log(f"R2 median={s['median']:.4f}  q25={s['q25']:.4f}  q75={s['q75']:.4f}")
    log(f"R2 > 0.9: {s['frac_gt_0.9'] * 100:.2f}%")
    log(f"R2 < 0.5: {s['frac_lt_0.5'] * 100:.2f}%")
    log(f"NaN units: {k - s['n_valid']}")
    log("")
    log("--- Gaussian random control (same N,K,pipeline) ---")
    log(f"R2 median={sr['median']:.4f}  q25={sr['q25']:.4f}  q75={sr['q75']:.4f}")
    log(f"R2 > 0.9: {sr['frac_gt_0.9'] * 100:.2f}%")
    log(f"R2 < 0.5: {sr['frac_lt_0.5'] * 100:.2f}%")
    log("")
    if sr["median"] > 0.3:
        log("CONTROL FAILED: random R2 median > 0.3 -> results untrustworthy. STOP.")
    else:
        log("control ok: random R2 median <= 0.3 (note the finite-N null above).")

    log(f"saved -> {OUT / 'acts.npy'}")
    log(f"saved -> {OUT / 'corr_layer0.npy'}")
    log(f"saved -> {OUT / 'unit_stats.csv'}")
    log(f"saved -> {OUT / 'pc_ae.pt'}")
    logf.close()


if __name__ == "__main__":
    main()
