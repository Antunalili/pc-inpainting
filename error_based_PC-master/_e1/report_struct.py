"""Report generator for prune-and-sprout on rho=0.20 (cycle 3, step 3).

Reads results_struct/*.json (A/B/C/Z/D x seeds) and the step-0 calibration
results_reg_sparse/calib40_rho0.2_*.json, and prints the items requested by
the brief:
  A. step-0 e_lr scan table (3 e_lr x 3 seeds)
  B. A/B/C/Z/D test R^2 (3-seed median + each seed)
  C. structure recovery rate per round (W1 edges touching S / W1 edges)
  D. per-round edges, deleted, sprouted
  E. hungry-set rotation (Jaccard vs previous round)
  F. epsilon distribution (CV) and hungry tie-fixes
  G. protection-period share
  H. full hyperparameters
"""
from __future__ import annotations

import glob
import json
import os
import statistics as st

HERE = os.path.dirname(os.path.abspath(__file__))
RES_STRUCT = os.path.join(HERE, "results_struct")
RES_SPARSE = os.path.join(HERE, "results_reg_sparse")
R2MAX = 0.85


def load(folder, pattern):
    recs = []
    for p in sorted(glob.glob(os.path.join(folder, pattern))):
        with open(p, encoding="utf-8") as fh:
            recs.append(json.load(fh))
    return recs


def step0_table():
    recs = load(RES_SPARSE, "calib40_rho0.2_*.json")
    print("=== A. Step-0 e_lr scan (rho=0.20, 40 epochs, 3 seeds) ===")
    if not recs:
        print("(none)")
        return
    by = {}
    for r in recs:
        by.setdefault(float(r["recipe"]["e_lr"]), []).append(r)
    print("%-8s %-8s %-8s %-8s %-8s %-10s %-8s" % (
        "e_lr", "median", "min", "s0", "s1", "s2", "rebound"))
    for el in sorted(by):
        rs = sorted(by[el], key=lambda x: x["seed"])
        r2 = {int(x["seed"]): x["test"]["r2_pooled"] for x in rs}
        vals = list(r2.values())
        rebounds = []
        for x in rs:
            ls = [e["train_loss_epoch"] for e in x["epoch_losses"]]
            mn = min(ls)
            rebounds.append(bool(ls.index(mn) + 1 < len(ls)
                                 and ls[-1] > 1.05 * mn))
        print("%-8.4g %-8.4f %-8.4f %-8.4f %-8.4f %-8.4f %d/3" % (
            el, st.median(vals), min(vals),
            r2.get(0, float("nan")), r2.get(1, float("nan")),
            r2.get(2, float("nan")), sum(rebounds)))


def cond_summary(recs):
    by = {}
    for r in recs:
        by.setdefault(r["cond"], []).append(r)
    return by


def main():
    step0_table()

    recs = load(RES_STRUCT, "*_seed*.json")
    print("\n=== B. A/B/C/Z/D test R^2 (headline = before final round's ops) ===")
    if not recs:
        print("(none yet)")
        return
    by = cond_summary(recs)
    order = ["A", "B", "C", "Z", "D"]
    print("%-4s %-8s %-8s %-8s %-8s %-8s %-8s %-8s" % (
        "cond", "median", "s0", "s1", "s2", "min", "max", "final_med"))
    for c in order:
        rs = sorted(by.get(c, []), key=lambda x: x["seed"])
        if not rs:
            continue
        hl = {int(x["seed"]): x["headline_r2"] for x in rs}
        fin = {int(x["seed"]): x["final_test_r2"] for x in rs}
        vals = list(hl.values())
        print("%-4s %-8.4f %-8.4f %-8.4f %-8.4f %-8.4f %-8.4f %-8.4f" % (
            c, st.median(vals), hl.get(0, float("nan")), hl.get(1, float("nan")),
            hl.get(2, float("nan")), min(vals), max(vals),
            st.median(fin.values())))
    if "Z" not in by and "A" in by:
        print("(Z will be run after A completes; targets read from A results)")

    # C. structure recovery
    print("\n=== C. W1 structure recovery per round (S={0,1,2,3}) ===")
    for c in ("A", "C"):
        for r in sorted(by.get(c, []), key=lambda x: x["seed"]):
            ser = r.get("w1_recovery_series") or []
            if not ser:
                continue
            print("cond=%s seed=%d  first=%.3f  last=%.3f  mean=%.3f  "
                  "chance=0.200  series=%s" % (
                      c, r["seed"], ser[0], ser[-1], st.mean(ser),
                      [round(v, 3) for v in ser[::4]]))

    # D. per-round edges / deletes / sprouts (cond A)
    print("\n=== D. Per-round structure ops (cond A) ===")
    for r in sorted(by.get("A", []), key=lambda x: x["seed"]):
        h = r["hist"]
        print("A seed=%d  epochs=%d  start=%s  final=%s  deleted=%d  "
              "sprouted=%d  seconds=%.0f" % (
                  r["seed"], r["total_epochs"], r["start_edges"],
                  r["final_edges"], r["deleted_total"], r["sprouted_total"],
                  r["seconds"]))
        for rec in h:
            if "deleted" in rec:
                print("  r%02d edges=%-10s -%d +%d blocked=%d R2_before=%.4f "
                      "R2_after=%.4f w1rec=%.3f prot=%.3f" % (
                          rec["round"], rec["edges"], rec["deleted"],
                          rec["sprouted"], rec["blocked_by_protection"],
                          rec["test_r2_before_ops"], rec["test_r2_after_ops"],
                          rec["w1_recovery"], st.mean(rec["protected_frac"])))

    # E. hungry-set rotation
    print("\n=== E. Hungry-set rotation (cond A, Jaccard vs previous round) ===")
    for r in sorted(by.get("A", []), key=lambda x: x["seed"]):
        jac = []
        for rec in r["hist"]:
            v = rec.get("hungry_jaccard_prev")
            if v is not None:
                jac.append(round(st.mean(v), 3))
        print("A seed=%d  mean_jaccard=%.3f  series=%s" % (
            r["seed"], st.mean(jac) if jac else float("nan"), jac))

    # F. epsilon distribution / gate
    print("\n=== F. Epsilon distribution (cond A, RMS over samples) ===")
    for r in sorted(by.get("A", []), key=lambda x: x["seed"]):
        cvs = [rec["eps_cv"] for rec in r["hist"] if "eps_cv" in rec]
        ties = [rec["hungry_tie_fix"] for rec in r["hist"]
                if "hungry_tie_fix" in rec]
        cv0 = [c[0] for c in cvs]
        print("A seed=%d  eps_cv layer1: mean=%.4f min=%.4f max=%.4f  "
              "tie_fix_count=%d" % (
                  r["seed"], st.mean(cv0), min(cv0), max(cv0),
                  sum(sum(t) for t in ties)))

    # G. protection share
    print("\n=== G. Protected-edge share (cond A) ===")
    for r in sorted(by.get("A", []), key=lambda x: x["seed"]):
        pf = [rec["protected_frac"] for rec in r["hist"]
              if "protected_frac" in rec]
        m1 = [p[0] for p in pf]
        m2 = [p[1] for p in pf]
        print("A seed=%d  layer1: mean=%.3f first5=%s  layer2: mean=%.3f" % (
            r["seed"], st.mean(m1), [round(v, 3) for v in m1[:5]],
            st.mean(m2)))

    # H. hyperparameters
    print("\n=== H. Hyperparameters ===")
    a = sorted(by.get("A", []), key=lambda x: x["seed"])
    if a:
        print(json.dumps(a[0]["recipe"], indent=2))
        print("rounds=%d epochs_per_round=%d total_epochs=%d" % (
            a[0]["rounds"], a[0]["epochs_per_round"], a[0]["total_epochs"]))


if __name__ == "__main__":
    main()
