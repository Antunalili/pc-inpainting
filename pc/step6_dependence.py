r"""Cycle 2 / step 6: is "downstream dependence" a better unit-importance signal?

Observational only.  Reuses the existing PC regression net and the existing
training loop (pc/reg_four_signals.train_pc_adam); no new model, no
hyper-parameter changes, no structural module.

20 -> K=20 ReLU -> 1, PC, Adam 1e-2, sigma=0.2, T=200, ilr=0.02.

Signals per hidden unit i (computed on the first N_SIG training samples,
target clamped, i.e. the same protocol as reg_four_signals.py):

    dep_i     = sum_j |W_ij| * mean_activity_j      (j = downstream units)
    flux_i    = mean(|h_i|) * |w_out_i|
    contrib_i = |E[eps_out * w_out_i]|
    cost_i    = |w_out_i|
    shuffled  = dep with labels permuted             (lower bound)

Oracle: dR2_i = R2_base - R2(test, unit i removed).

Run:
    .venv\Scripts\python.exe -u pc\step6_dependence.py --seed-idx 0
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

# reg_four_signals opens its log in 'w' mode at import; keep the old bytes.
_LOG4 = HERE / "results" / "reg" / "reg_four_signals.log"
_OLD = _LOG4.read_bytes() if _LOG4.exists() else b""

import reg_pc_sweep as R          # noqa: E402
import reg_four_signals as F4     # noqa: E402
import synth_pc_signals as S      # noqa: E402

if _OLD:
    # Reopen without newline translation: the preserved bytes already contain CRLF.
    F4._logf.close()
    F4._logf = open(_LOG4, "w", encoding="utf-8", newline="")
    F4._logf.write(_OLD.decode("utf-8"))
    F4._logf.flush()

OUT = HERE / "results" / "reg"
OUT.mkdir(parents=True, exist_ok=True)

SIGMA = 0.2
N_SIG = F4.N_SIG          # 4000, same protocol as reg_four_signals.py
N_SHUFFLE = 1000
SEED0 = 2026              # seed-idx 0 -> the seed used by the published runs

UNIT_CSV = OUT / "step6_units.csv"
SPEAR_CSV = OUT / "step6_spearman.csv"
SUM_JSON = OUT / "step6_summary.json"
LOG = OUT / "step6_dependence.log"

UNIT_FIELDS = ["seed_idx", "seed", "unit", "dep", "flux", "contrib", "cost",
               "delta_r2", "mean_abs_h"]

_lines = []


def log(msg=""):
    print(msg, flush=True)
    _lines.append(str(msg))


def spearman(a, b):
    return float(S.spearman(np.asarray(a, float), np.asarray(b, float)))


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed-idx", type=int, default=0,
                    help="0/1/2 -> R.SEED = 2026 + idx")
    ap.add_argument("--append", action="store_true",
                    help="append to the per-unit CSV instead of rewriting it")
    args = ap.parse_args(argv)

    torch.set_num_threads(8)
    R.SEED = SEED0 + args.seed_idx
    R.SIGMA = SIGMA

    t_all = time.time()
    data = R.build_data()
    xt = torch.from_numpy(data["xtr"])
    yt = torch.from_numpy(data["ytr"]).float()
    xe = torch.from_numpy(data["xte"])
    ye = torch.from_numpy(data["yte"]).float()
    yc = yt.view(-1, 1)

    log("=== step 6: downstream dependence vs deletion cost ===")
    log("seed_idx=%d  R.SEED=%d  sigma=%.2f  K=%d  T=%d  ilr=%g  n_sig=%d"
        % (args.seed_idx, R.SEED, SIGMA, R.K, F4.T_INFER, F4.ILR, N_SIG))
    log("Bayes test R^2 ceiling = %.4f" % data["bayes_test_r2"])

    t0 = time.time()
    net, tr2, te2 = F4.train_pc_adam(xt, yc, xe, ye)
    train_s = time.time() - t0
    log("PC+Adam train R^2=%.4f  test R^2=%.4f  (%.1fs)"
        % (tr2, te2, train_s))

    xsub, ysub = xt[:N_SIG], yt[:N_SIG]

    # --- signals on the fixed training subset (target clamped) -----------
    std_sig = F4.compute_signals(net, xsub, ysub, is_pc=True)
    with torch.no_grad():
        h, z2, e1, e2, z1, y_act = net.infer(
            xsub, ysub.view(-1, 1), F4.T_INFER, F4.ILR)
    hn = h.cpu().numpy().astype(np.float64)
    e2n = e2.cpu().numpy().astype(np.float64)
    w2 = net.W2.detach().cpu().numpy().astype(np.float64).reshape(-1)
    mean_abs_h = np.abs(hn).mean(axis=0)
    mean_act_out = float(np.abs(y_act.cpu().numpy()).mean())
    mean_abs_pred = float(np.abs(z2.cpu().numpy()).mean())

    # hidden unit i feeds exactly one downstream unit (the output).
    dep = np.abs(w2) * mean_act_out
    flux = std_sig["U_flux"]
    contrib = np.abs(e2n.mean(axis=0) * w2)
    cost = np.abs(w2)

    # flux from compute_signals must agree with the explicit formula.
    flux_err = float(np.max(np.abs(flux - mean_abs_h * np.abs(w2))))

    # --- oracle ----------------------------------------------------------
    base, delta = F4.deletion_effects(net, xe, ye)
    log("deletion base test R^2=%.4f  dR2 min/med/max = %.4f / %.4f / %.4f"
        % (base, float(delta.min()), float(np.median(delta)),
           float(delta.max())))

    # --- shuffle control -------------------------------------------------
    rng = np.random.default_rng(R.SEED)
    sh = [spearman(rng.permutation(dep), delta) for _ in range(N_SHUFFLE)]
    sh_mean, sh_std = float(np.mean(sh)), float(np.std(sh, ddof=1))
    sp_shuffled = sh_mean

    # --- correlations ----------------------------------------------------
    names = ["dep", "flux", "contrib", "cost", "shuffled"]
    vecs = {"dep": dep, "flux": flux, "contrib": contrib, "cost": cost}
    with_dr2 = {k: spearman(v, delta) for k, v in vecs.items()}
    with_dr2["shuffled"] = sp_shuffled

    matrix = np.zeros((len(names), len(names)))
    for i, a in enumerate(names):
        for j, b in enumerate(names):
            if a == "shuffled" or b == "shuffled":
                matrix[i, j] = np.nan       # shuffle is a distribution, not a vector
                continue
            matrix[i, j] = spearman(vecs[a], vecs[b])

    # dep is proportional to cost iff the only downstream unit is the output
    c = mean_act_out
    dep_resid = float(np.max(np.abs(dep - c * cost)))
    dep_rank_same = np.array_equal(np.argsort(-dep), np.argsort(-cost))

    # --- activity stats --------------------------------------------------
    mx = float(mean_abs_h.max())
    n_dead_1e3 = int((mean_abs_h < 1e-3).sum())
    n_dead_rel = int((mean_abs_h < 1e-2 * mx).sum())
    act_stats = {
        "mean": float(mean_abs_h.mean()),
        "median": float(np.median(mean_abs_h)),
        "max": mx,
        "min": float(mean_abs_h.min()),
        "n_below_1e-3": n_dead_1e3,
        "n_below_1pct_max": n_dead_rel,
        "n_units": int(len(mean_abs_h)),
        "mean_abs_output": mean_act_out,
        "mean_abs_prediction": mean_abs_pred,
    }
    dead_frac = (hn == 0).mean(axis=0)
    act_stats["mean_zero_activation_rate"] = float(dead_frac.mean())

    # --- report ----------------------------------------------------------
    log("")
    log("mean_activity(h): mean=%.4f median=%.4f max=%.4f min=%.4f"
        % (act_stats["mean"], act_stats["median"], act_stats["max"],
           act_stats["min"]))
    log("  units < 1e-3: %d/%d   units < 1%% of max: %d/%d   "
        "mean zero-activation rate=%.3f"
        % (n_dead_1e3, len(mean_abs_h), n_dead_rel, len(mean_abs_h),
           act_stats["mean_zero_activation_rate"]))
    log("  mean|y|=%.4f  mean|z2|=%.4f  (both are global scalars: the output "
        "is the only downstream unit)" % (mean_act_out, mean_abs_pred))
    log("  dep = mean|y| * cost exactly: max residual=%.3e  "
        "same ranking=%s" % (dep_resid, dep_rank_same))
    log("  flux cross-check vs mean(|h|)*|w_out|: max abs err=%.2e" % flux_err)

    log("")
    log("| unit | dep | flux | contrib | cost | dR2 |")
    log("|---:|---:|---:|---:|---:|---:|")
    for i in range(int(R.K)):
        log("| %d | %.6f | %.6f | %.6f | %.6f | %.6f |"
            % (i, dep[i], flux[i], contrib[i], cost[i], delta[i]))

    log("")
    log("Spearman vs dR2:")
    for k in names:
        log("  rho(%-9s, dR2) = %+.4f" % (k, with_dr2[k]))
    log("  shuffled = mean %+.4f +- %.4f over %d permutations"
        % (sh_mean, sh_std, N_SHUFFLE))

    log("")
    log("Spearman matrix (shuffled has no fixed vector -> shown as nan):")
    log("            " + "".join("%10s" % n for n in names))
    for i, a in enumerate(names):
        cells = []
        for j in range(len(names)):
            v = matrix[i, j]
            cells.append("%10s" % ("nan" if not np.isfinite(v) else "%.3f" % v))
        log("%-12s" % a + "".join(cells))

    # --- persist ---------------------------------------------------------
    mode = "a" if args.append else "w"
    with open(UNIT_CSV, mode, newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=UNIT_FIELDS)
        if mode == "w":
            w.writeheader()
        for i in range(int(R.K)):
            w.writerow({
                "seed_idx": args.seed_idx, "seed": R.SEED, "unit": i,
                "dep": "%.10g" % dep[i], "flux": "%.10g" % flux[i],
                "contrib": "%.10g" % contrib[i], "cost": "%.10g" % cost[i],
                "delta_r2": "%.10g" % delta[i],
                "mean_abs_h": "%.10g" % mean_abs_h[i],
            })

    with open(SPEAR_CSV, mode, newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=["seed_idx", "metric", "rho_dr2"])
        if mode == "w":
            w.writeheader()
        for k in names:
            w.writerow({"seed_idx": args.seed_idx, "metric": k,
                        "rho_dr2": "%.10g" % with_dr2[k]})

    summary = {
        "seed_idx": args.seed_idx, "seed": R.SEED, "sigma": SIGMA,
        "K": int(R.K), "T_infer": F4.T_INFER, "ilr": F4.ILR,
        "n_sig": N_SIG, "n_shuffle": N_SHUFFLE,
        "train_r2": tr2, "test_r2": te2,
        "bayes_test_r2": data["bayes_test_r2"],
        "train_s": train_s,
        "base_test_r2": base,
        "delta_r2": delta.tolist(),
        "spearman_vs_dr2": with_dr2,
        "spearman_matrix": {n: [None if not np.isfinite(v) else float(v)
                                for v in row]
                            for n, row in zip(names, matrix)},
        "shuffle_mean": sh_mean, "shuffle_std": sh_std,
        "dep_equals_mean_y_times_cost": dep_rank_same,
        "dep_max_residual": dep_resid,
        "mean_abs_output": mean_act_out,
        "mean_abs_prediction": mean_abs_pred,
        "activity": act_stats,
        "flux_formula_max_err": flux_err,
        "n_units": int(R.K),
    }
    with open(OUT / ("step6_summary_seed%d.json" % args.seed_idx), "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=1, ensure_ascii=False)

    log("")
    log("total %.1fs  -> %s" % (time.time() - t_all, UNIT_CSV))
    with open(OUT / ("step6_dependence_seed%d.log" % args.seed_idx), "w", encoding="utf-8") as f:
        f.write("\n".join(_lines) + "\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
