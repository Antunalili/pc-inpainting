"""Report generator for the random-sparse-density sweep (cycle 3 step 2).

Reads results_reg_sparse/sparse_rho*_seed*.json and prints:
  A. density x test R^2 (3 seeds, median + each seed)
  B. at the density matching 0.65-0.70: R^2/R^2_max, edges, params
  C. per-layer actual edge counts per density
  D. training curve summary (loss vs epoch, last-epoch convergence flag)
  E. divergence / e_lr sensitivity flags
Also checks the conditional branches from the brief.
"""
from __future__ import annotations

import glob
import json
import os
import statistics as st
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
RES = os.path.join(HERE, "results_reg_sparse")
R2MAX = 0.85
TARGET_LO, TARGET_HI = 0.65, 0.70


def load_all(prefix="sparse_"):
    recs = []
    for p in sorted(glob.glob(os.path.join(RES, prefix + "rho*_seed*.json"))):
        with open(p, encoding="utf-8") as fh:
            recs.append(json.load(fh))
    return recs


def load_prefix(prefix):
    recs = []
    for p in sorted(glob.glob(os.path.join(RES, prefix + "*.json"))):
        with open(p, encoding="utf-8") as fh:
            recs.append(json.load(fh))
    return recs


def print_group(title, recs):
    print("\n=== %s ===" % title)
    if not recs:
        print("(none yet)")
        return
    by_rho = {}
    for r in recs:
        by_rho.setdefault((float(r["rho"]), float(r["recipe"]["e_lr"]),
                           int(r["recipe"]["epochs"])), []).append(r)
    for key in sorted(by_rho):
        rho, e_lr, epochs = key
        rs = sorted(by_rho[key], key=lambda x: x["seed"])
        r2s = [x["test"]["r2_pooled"] for x in rs]
        med = st.median(r2s) if r2s else float("nan")
        mins = []
        lasts = []
        still = []
        for x in rs:
            ls = [e["train_loss_epoch"] for e in x["epoch_losses"]]
            mn = min(ls)
            mins.append("%.5f@ep%d" % (mn, ls.index(mn) + 1))
            lasts.append("%.5f" % ls[-1])
            still.append(bool(ls[-1] <= mn * 1.001 + 1e-12))
        seed_r2 = {int(x["seed"]): x["test"]["r2_pooled"] for x in rs}
        print("rho=%.2f e_lr=%.4g epochs=%d  median=%.4f  %s" % (
            rho, e_lr, epochs, med,
            " ".join("s%d=%.4f" % (s, seed_r2[s]) for s in sorted(seed_r2))))
        print("    per_seed(min_loss, last_loss, still_down)=%s" % (
            {int(x["seed"]): (mins[i], lasts[i], still[i])
             for i, x in enumerate(rs)},))


def summarize(recs):
    by_rho: dict[float, list[dict]] = {}
    for r in recs:
        by_rho.setdefault(float(r["rho"]), []).append(r)
    rows = []
    for rho in sorted(by_rho):
        rs = sorted(by_rho[rho], key=lambda x: x["seed"])
        r2s = [x["test"]["r2_pooled"] for x in rs]
        med = st.median(r2s)
        edges = rs[0]["edge_counts"]
        last_epoch_losses = [x["epoch_losses"][-1]["train_loss_epoch"] for x in rs]
        # "still decreasing" = the minimum over all epochs sits at the last epoch
        # (a rebound after an earlier minimum is instability, not convergence)
        still_down = []
        min_epochs = []
        rebound = []
        for x in rs:
            ls = [e["train_loss_epoch"] for e in x["epoch_losses"]]
            mn = min(ls)
            min_epochs.append(ls.index(mn) + 1)
            still_down.append(bool(ls[-1] <= mn * 1.001 + 1e-12))
            rebound.append(bool(min_epochs[-1] < len(ls) and ls[-1] > 1.5 * mn))
        rows.append({
            "rho": rho,
            "seeds": {x["seed"]: x["test"]["r2_pooled"] for x in rs},
            "median": med,
            "min": min(r2s),
            "max": max(r2s),
            "ratio_med": med / R2MAX,
            "edges": edges,
            "n_params": rs[0]["n_params"],
            "diverged": [x["diverged"] for x in rs],
            "still_down": still_down,
            "min_epochs": min_epochs,
            "rebound": rebound,
            "last_losses": last_epoch_losses,
            "recs": rs,
        })
    return rows


def main():
    recs = load_all()
    if not recs:
        print("no sparse results found in", RES)
        return
    rows = summarize(recs)

    print("=== A. density x test R^2 (median of 3 seeds + each seed) ===")
    print("%-6s %-8s %-8s %-8s %-8s %-8s %s" % ("rho", "median", "s0", "s1", "s2", "med/R2max", "last_loss_each"))
    for r in rows:
        print("%-6.2f %-8.4f %-8.4f %-8.4f %-8.4f %-8.4f %s" % (
            r["rho"], r["median"],
            r["seeds"].get(0, float("nan")), r["seeds"].get(1, float("nan")),
            r["seeds"].get(2, float("nan")), r["ratio_med"],
            ", ".join("%.4f%s" % (l, "*" if s else "") for l, s in zip(r["last_losses"], r["still_down"]))))

    print("\n=== C. per-layer actual edge counts per density ===")
    for r in rows:
        e = r["edges"]
        print("rho=%.2f  W1=%d  W2=%d  W3=%d  masked_total=%d  all_total=%d  params=%d" % (
            r["rho"], e["W1"], e["W2"], e["W3"], e["total_masked_layers"],
            e["total_all_layers"], r["n_params"]))

    print("\n=== B. density matching target ~0.65-0.70 ===")
    cands = [r for r in rows if TARGET_LO <= r["median"] <= TARGET_HI]
    if not cands:
        cands = sorted(rows, key=lambda r: abs(r["median"] - 0.675))[:1]
        print("(no density with median in [0.65,0.70]; showing nearest)")
    for r in cands:
        print("rho=%.2f  median R2=%.4f  R2/R2max=%.4f  edges=%s  n_params=%d  seeds=%s" % (
            r["rho"], r["median"], r["ratio_med"], r["edges"], r["n_params"], r["seeds"]))

    print("\n=== D. training curve (loss vs epoch, epoch 1 / 13 / 25) ===")
    for r in rows:
        for seed, rec in sorted((x["seed"], x) for x in r["recs"]):
            el = rec["epoch_losses"]
            picks = [el[0], el[len(el) // 2], el[-1]]
            print("rho=%.2f seed=%d  loss: %s  still_down=%s" % (
                r["rho"], seed,
                " -> ".join("ep%d=%.4f" % (p["epoch"], p["train_loss_epoch"]) for p in picks),
                r["still_down"][seed] if seed < len(r["still_down"]) else "?"))

    print("\n=== E. divergence / low-R2 check ===")
    bad = [r for r in rows if any(r["diverged"]) or r["median"] < 0.5]
    if bad:
        for r in bad:
            print("CHECK rho=%.2f median=%.4f diverged=%s min_epochs=%s rebound=%s -> needs e_lr resweep" % (
                r["rho"], r["median"], r["diverged"], r["min_epochs"], r["rebound"]))
    else:
        print("no density has median < 0.5 or diverged flag")
    for r in rows:
        if r["median"] >= 0.5 and any(r["rebound"]):
            print("NOTE rho=%.2f median=%.4f has loss rebound in seeds %s (min_epochs=%s); R2>0.5 so no forced resweep, but instability is noted" % (
                r["rho"], r["median"],
                [seed for seed, rb in enumerate(r["rebound"]) if rb],
                r["min_epochs"]))

    print("\n=== branch condition check ===")
    meds = [r["median"] for r in rows]
    if all(m > 0.75 for m in meds):
        print("BRANCH: all 10-50% > 0.75 -> need extra 5% sweep")
    elif all(m < 0.60 for m in meds):
        print("BRANCH: all 10-50% < 0.60 -> need extra 70%, 80% sweep")
    else:
        print("BRANCH: no extra density sweep needed (some in 0.60-0.75)")
    if any(r["still_down"] for r in rows):
        print("BRANCH: some density still decreasing at epoch 25 -> run 40 epochs")
    else:
        print("BRANCH: no density still decreasing at epoch 25")

    print_group("F. e_lr resweep at anomalous densities (branch 2: <0.5 or rebound)",
                load_prefix("resweep_"))
    print_group("G. 40-epoch extensions (branch 3: still decreasing at ep25)",
                load_prefix("ext40_"))


if __name__ == "__main__":
    main()
