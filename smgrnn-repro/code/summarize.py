"""Aggregate every logs/**/summary.json into one table and a CSV.

Usage (from smgrnn-repro/code):
    python summarize.py --root logs
    python summarize.py --root logs/cycle2/step5_pilot_w01 --csv pilot.csv
"""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path


def _row(path: Path, root: Path) -> dict:
    d = json.loads(path.read_text(encoding="utf-8"))
    st = d.get("insertion_stats", {})
    cfg = d.get("config", {})
    return {
        "run": str(path.parent.relative_to(root)),
        "env": d.get("env"),
        "seed": d.get("seed"),
        "theta": cfg.get("theta_var"),
        "w_init": cfg.get("w_init"),
        "episodes": d.get("episodes"),
        "hidden": d.get("final_hidden_nodes"),
        "edges": d.get("final_edges"),
        "insertions": st.get("insertions"),
        "distinct_pairs": st.get("distinct_pairs"),
        "dispersion": st.get("dispersion"),
        "crit_p50": st.get("crit_ratio_p50"),
        "cand_frac_p50": st.get("cand_frac_p50"),
        "zc_frac": st.get("zc_frac_mean"),
        "survive_to_T": st.get("survive_to_T"),
        "churn": st.get("churn_ratio"),
        "late_return": d.get("late_return"),
        "conv_ep": d.get("conv_episode"),
        "sustained_ep": d.get("sustained_conv_episode"),
        "first_insert_ep": st.get("first_insert_ep"),
        "train_s": d.get("train_time_s"),
    }


def _fmt(value) -> str:
    if value is None:
        return "-"
    if isinstance(value, float):
        return f"{value:.4g}"
    return str(value)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default="logs")
    ap.add_argument("--csv", default=None,
                    help="output CSV (default: <root>/summary.csv)")
    args = ap.parse_args(argv)

    root = Path(args.root).resolve()
    paths = sorted(root.rglob("summary.json"))
    if not paths:
        raise SystemExit(f"no summary.json under {root}")

    rows = [_row(p, root) for p in paths]
    cols = list(rows[0])
    widths = {c: max(len(c), max(len(_fmt(r[c])) for r in rows)) for c in cols}

    print("  ".join(c.ljust(widths[c]) for c in cols))
    print("  ".join("-" * widths[c] for c in cols))
    for row in rows:
        print("  ".join(_fmt(row[c]).ljust(widths[c]) for c in cols))

    out = Path(args.csv) if args.csv else root / "summary.csv"
    with out.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=cols)
        writer.writeheader()
        writer.writerows(rows)
    print(f"\nwrote {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
