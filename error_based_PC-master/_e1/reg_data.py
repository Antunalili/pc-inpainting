"""Feature-selection regression: fixed synthetic dataset + closed-form baselines.

Data (cycle-3 step-1 task):
    d = 20, x ~ N(0, I_20)
    f(x) = tanh(x0 + x1) + 0.7 * x2 * x3
    y = f(x) + sigma * eps, eps ~ N(0, 1)

sigma is obtained from a large-sample estimate of Var(f):
    sigma = sqrt(Var(f) * (1 / 0.85 - 1))  =>  R2_max = 0.85

Split: train 80k / val 20k / test 20k.  The dataset is generated once and shared
by every seed; seeds only change network initialisation.
"""
from __future__ import annotations

import json
import os

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "results_reg")

DATA_SEED = 20241217
MOMENT_SEED = 20241234
N_MOMENT = 20_000_000
CHUNK = 1_000_000
N_TRAIN, N_VAL, N_TEST = 80_000, 20_000, 20_000
D = 20
TARGET_R2 = 0.85


def f_numpy(x: np.ndarray) -> np.ndarray:
    return np.tanh(x[:, 0] + x[:, 1]) + 0.7 * x[:, 2] * x[:, 3]


def estimate_var_f() -> tuple[float, float]:
    rng = np.random.default_rng(MOMENT_SEED)
    s1 = 0.0
    s2 = 0.0
    n = 0
    for _ in range(N_MOMENT // CHUNK):
        x = rng.standard_normal((CHUNK, 4))
        f = np.tanh(x[:, 0] + x[:, 1]) + 0.7 * x[:, 2] * x[:, 3]
        s1 += float(f.sum())
        s2 += float((f * f).sum())
        n += CHUNK
    mean_f = s1 / n
    var_f = s2 / n - mean_f ** 2
    return float(mean_f), float(var_f)


def r2_score(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    y_true = y_true.reshape(-1)
    y_pred = y_pred.reshape(-1)
    sst = float(((y_true - y_true.mean()) ** 2).sum())
    sse = float(((y_true - y_pred) ** 2).sum())
    return 1.0 - sse / sst


def main() -> None:
    os.makedirs(OUT, exist_ok=True)

    # ---- 1) large-sample moments of f and sigma --------------------------
    mean_f, var_f = estimate_var_f()
    sigma = float(np.sqrt(var_f * (1.0 / TARGET_R2 - 1.0)))
    r2_max = float(var_f / (var_f + sigma ** 2))

    # ---- 2) fixed dataset (generated once, shared by all seeds) ----------
    rng = np.random.default_rng(DATA_SEED)
    n = N_TRAIN + N_VAL + N_TEST
    x = rng.standard_normal((n, D))
    f = f_numpy(x)
    eps = rng.standard_normal(n)
    y = f + sigma * eps

    sl = {
        "train": slice(0, N_TRAIN),
        "val": slice(N_TRAIN, N_TRAIN + N_VAL),
        "test": slice(N_TRAIN + N_VAL, n),
    }
    parts = {}
    for name, s in sl.items():
        parts[f"x_{name}"] = x[s].astype(np.float32)
        parts[f"y_{name}"] = y[s].astype(np.float32).reshape(-1, 1)
        parts[f"f_{name}"] = f[s].astype(np.float32)
    np.savez(os.path.join(OUT, "data.npz"), **parts)

    # ---- 3) dataset summary stats ---------------------------------------
    stats = {
        "data_seed": DATA_SEED,
        "moment_seed": MOMENT_SEED,
        "n_moment": N_MOMENT,
        "mean_f_mc": mean_f,
        "var_f": var_f,
        "sigma": sigma,
        "r2_max": r2_max,
        "n_train": N_TRAIN,
        "n_val": N_VAL,
        "n_test": N_TEST,
        "d": D,
        "split_stats": {},
    }
    for name, s in sl.items():
        yn = y[s]
        stats["split_stats"][name] = {
            "mean_abs_y": float(np.mean(np.abs(yn))),
            "var_y": float(np.var(yn)),
            "mean_y": float(np.mean(yn)),
            "var_f": float(np.var(f[s])),
        }
    stats["all_stats"] = {
        "mean_abs_y": float(np.mean(np.abs(y))),
        "var_y": float(np.var(y)),
        "mean_y": float(np.mean(y)),
        "var_f": float(np.var(f)),
    }

    # ---- 4) closed-form baselines ---------------------------------------
    x_tr = np.concatenate([x[sl["train"]], np.ones((N_TRAIN, 1))], axis=1)
    coef, *_ = np.linalg.lstsq(x_tr, y[sl["train"]], rcond=None)
    pred_lin = lambda xx: xx @ coef[:-1] + coef[-1]

    y_tr = y[sl["train"]]
    y_va = y[sl["val"]]
    y_te = y[sl["test"]]
    y_mean_train = float(y_tr.mean())

    stats["baselines"] = {
        "linear_regression": {
            "train_r2": r2_score(y_tr, pred_lin(x[sl["train"]])),
            "val_r2": r2_score(y_va, pred_lin(x[sl["val"]])),
            "test_r2": r2_score(y_te, pred_lin(x[sl["test"]])),
            "intercept": float(coef[-1]),
            "coef_first4": [float(c) for c in coef[:4]],
            "coef_rest_max_abs": float(np.max(np.abs(coef[4:-1]))),
        },
        "zero_model": {
            "predict": y_mean_train,
            "test_r2_predict_train_mean": r2_score(y_te, np.full_like(y_te, y_mean_train)),
            "test_r2_predict_test_mean": r2_score(y_te, np.full_like(y_te, y_te.mean())),
            "val_r2_predict_train_mean": r2_score(y_va, np.full_like(y_va, y_mean_train)),
        },
        "bayes_ceiling": {
            "r2_max": r2_max,
            "test_r2_of_true_f": r2_score(y_te, f[sl["test"]]),
            "test_mse_of_true_f": float(np.mean((y_te - f[sl["test"]]) ** 2)),
        },
    }

    with open(os.path.join(OUT, "data_stats.json"), "w", encoding="utf-8") as fh:
        json.dump(stats, fh, indent=2)
    print(json.dumps(stats, indent=2))


if __name__ == "__main__":
    main()
