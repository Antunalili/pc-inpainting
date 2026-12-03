"""Test A: extreme contrast -- structural single-unit deletion vs redundancy R2.

Uses the stage-1 checkpoint (results/pc_ae.pt) and per-unit R2
(results/unit_stats.csv). A deletion is structural: the hidden unit's input
column (W1[:, i]), bias (b1[i]) and output row (W2[i, :]) are removed, so the
parameter count drops and the forward pass runs on a narrower layer.

Groups (20 units each):
  high   : top-20 R2
  low    : bottom-20 R2
  random : 20 uniform units, fixed seed

Each row is one independent single-unit deletion from the full network.

Readers reused from check_inpaint_block_readers.py: mlp, knn5, cnn.

Run: .venv/Scripts/python.exe pc/redundancy_test_a.py
"""

import csv
import time

import numpy as np
import torch
import torch.nn.functional as F

from pc_gen import load_mnist, SEED, T, INF_LR, OUT
from check_inpaint_bp import train_clf, acc_of
from check_inpaint_block_readers import build_knn, knn_acc, train_cnn, cnn_acc

CKPT = OUT / "pc_ae.pt"
TOP_K = 20
READER_SEED = 3026
RANDOM_UNITS_SEED = 3027
KNN_REFS = 10000
KNN_K = 5


def load_net():
    ck = torch.load(CKPT, map_location="cpu")
    return ck


def infer_with(W1, b1, W2, b2, x, T=T, lr=INF_LR):
    """Verbatim copy of PCAutoencoder.infer on plain tensors."""
    r1 = F.relu(x @ W1.T + b1)
    for _ in range(T):
        z1 = x @ W1.T + b1
        z2 = r1 @ W2.T + b2
        r2 = torch.sigmoid(z2)
        e1 = r1 - F.relu(z1)
        e2 = x - r2
        g1 = e1 - (e2 * r2 * (1 - r2)) @ W2
        r1 = r1 - 2 * lr * g1
    z1 = x @ W1.T + b1
    z2 = r1 @ W2.T + b2
    r2 = torch.sigmoid(z2)
    e1 = r1 - F.relu(z1)
    e2 = x - r2
    return r1, r2, e1, e2, z1, z2


def drop_units(ck, drop):
    """Remove hidden units structurally; returns sliced tensors + kept ids."""
    drop = set(int(i) for i in drop)
    keep = [i for i in range(ck["h"]) if i not in drop]
    ki = torch.tensor(keep, dtype=torch.long)
    W1 = ck["W1"][ki]
    b1 = ck["b1"][ki]
    W2 = ck["W2"][:, ki]
    b2 = ck["b2"]
    return W1, b1, W2, b2, keep


def n_params(W1, b1, W2, b2):
    return W1.numel() + b1.numel() + W2.numel() + b2.numel()


def check_zero_deletion(ck, x):
    W1, b1, W2, b2, keep = drop_units(ck, [])
    assert keep == list(range(ck["h"])), "keep-all must preserve order"
    r1a, r2a = infer_with(W1, b1, W2, b2, x)[:2]
    r1b, r2b = infer_with(ck["W1"], ck["b1"], ck["W2"], ck["b2"], x)[:2]
    assert torch.allclose(r1a, r1b, atol=1e-6, rtol=0), "r1 mismatch on 0-drop"
    assert torch.allclose(r2a, r2b, atol=1e-6, rtol=0), "r2 mismatch on 0-drop"
    full = n_params(ck["W1"], ck["b1"], ck["W2"], ck["b2"])
    one = drop_units(ck, [0])
    smaller = n_params(*one[:4])
    assert smaller < full, "structural deletion must reduce parameter count"
    return full, smaller


def evaluate(W1, b1, W2, b2, xs, ys, readers):
    _, r2 = infer_with(W1, b1, W2, b2, xs)[:2]
    mse = F.mse_loss(r2, xs).item()
    accs = {name: fn(r2, ys) for name, fn in readers.items()}
    return mse, accs


def group_stats(vals):
    a = np.asarray(vals, dtype=np.float64)
    return a.mean(), a.std(ddof=1), float(np.median(a))


def main():
    logf = open(OUT / "deletion_extremes.log", "w", encoding="utf-8")

    def log(msg):
        print(msg)
        logf.write(str(msg) + "\n")
        logf.flush()

    torch.manual_seed(READER_SEED)
    np.random.seed(READER_SEED)

    log("=== test A: structural deletion extremes ===")
    log(f"model=SEED={SEED}, readers=READER_SEED={READER_SEED}, "
        f"random_units=RANDOM_UNITS_SEED={RANDOM_UNITS_SEED}")
    log(f"settling T={T}, INF_LR={INF_LR}; checkpoint={CKPT.name}")

    ck = load_net()

    r2 = np.full(ck["h"], np.nan)
    with open(OUT / "unit_stats.csv", newline="", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            r2[int(row["unit_id"])] = float(row["r2_redundancy"])
    assert not np.isnan(r2).any(), "unit_stats.csv has missing R2"

    idx = np.load(OUT / "sample_idx.npy")
    tr, te = load_mnist()
    xs = torch.stack([te[int(i)][0].view(-1) for i in idx])
    ys = torch.tensor([int(te[int(i)][1]) for i in idx])
    log(f"eval set: N={len(xs)} (sample_idx.npy, stage-1 sample)")

    # --- unit test: zero deletion must be bit-identical ---
    full_p, one_p = check_zero_deletion(ck, xs[:64])
    log(f"unit test ok: 0-drop allclose(atol=1e-6); "
        f"params {full_p} -> {one_p} after one deletion")

    # --- readers ---
    t0 = time.time()
    clf = train_clf(tr)
    log(f"mlp reader trained in {time.time() - t0:.1f}s")
    t0 = time.time()
    xr, xr2, yr = build_knn(tr, KNN_REFS, SEED + 991)
    log(f"knn5 refs={KNN_REFS} in {time.time() - t0:.1f}s")
    t0 = time.time()
    cnn = train_cnn(tr)
    log(f"cnn reader trained in {time.time() - t0:.1f}s")

    readers = {
        "mlp": lambda z, y: acc_of(clf, z, y),
        "knn5": lambda z, y: knn_acc(xr, xr2, yr, z, y, k=KNN_K),
        "cnn": lambda z, y: cnn_acc(cnn, z, y),
    }

    base_mse, base_acc = evaluate(
        ck["W1"], ck["b1"], ck["W2"], ck["b2"], xs, ys, readers
    )
    log("baseline: mse={:.6f}  ".format(base_mse)
        + "  ".join(f"{k}={v:.4f}" for k, v in base_acc.items()))

    order = np.argsort(r2)
    groups = {
        "high": [int(i) for i in order[-TOP_K:][::-1]],
        "low": [int(i) for i in order[:TOP_K]],
        "random": [int(i) for i in np.random.default_rng(RANDOM_UNITS_SEED)
                    .choice(ck["h"], size=TOP_K, replace=False)],
    }

    rows = []
    t0 = time.time()
    for gname in ("high", "low", "random"):
        for uid in groups[gname]:
            W1, b1, W2, b2, _ = drop_units(ck, [uid])
            mse, acc = evaluate(W1, b1, W2, b2, xs, ys, readers)
            rows.append({
                "unit_id": uid,
                "r2": float(r2[uid]),
                "group": gname,
                "delta_mse": mse - base_mse,
                "delta_acc_mlp": acc["mlp"] - base_acc["mlp"],
                "delta_acc_knn5": acc["knn5"] - base_acc["knn5"],
                "delta_acc_cnn": acc["cnn"] - base_acc["cnn"],
            })
        log(f"group {gname} done ({time.time() - t0:.1f}s elapsed)")

    fields = ["unit_id", "r2", "group", "delta_mse",
              "delta_acc_mlp", "delta_acc_knn5", "delta_acc_cnn"]
    with open(OUT / "deletion_extremes.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        for r in rows:
            w.writerow({k: (f"{v:.10g}" if isinstance(v, float) else v)
                        for k, v in r.items()})

    metrics = ["delta_mse", "delta_acc_mlp", "delta_acc_knn5", "delta_acc_cnn"]
    log("")
    log("mean / std(ddof=1) / median of deltas (deleted - baseline)")
    log("group   " + "  ".join(f"{m}" for m in metrics))
    for gname in ("high", "low", "random"):
        sub = [r for r in rows if r["group"] == gname]
        cells = []
        for m in metrics:
            mu, sd, med = group_stats([r[m] for r in sub])
            cells.append(f"{mu:+.6f}/{sd:.6f}/{med:+.6f}")
        log(f"{gname:6s}  " + "  ".join(cells))

    log("")
    log(f"saved -> {OUT / 'deletion_extremes.csv'}")
    log(f"saved -> {OUT / 'deletion_extremes.log'}")
    logf.close()


if __name__ == "__main__":
    main()
