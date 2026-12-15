"""Dump importance results to a readable text file (terminal-safe)."""
import glob
import json
import os

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
R = os.path.join(HERE, "results_imp")
ORDER = ["act_var", "fisher", "taylor", "w_norm", "redundancy", "act_abs"]
FR = ["0", "10", "30", "50"]


def med(v):
    return float(np.median(v)) if len(v) else float("nan")


runs = []
for p in sorted(glob.glob(os.path.join(R, "seed*.json"))):
    with open(p, encoding="utf-8") as fh:
        runs.append(json.load(fh))

out = []
out.append("runs: %s" % [r["seed"] for r in runs])
for r in runs:
    out.append("seed %d  base=%.4f  fit=%.0fs"
               % (r["seed"], r["baseline_acc"], r["fit_seconds"]))
out.append("baseline median = %.4f" % med([r["baseline_acc"] for r in runs]))

out.append("\n== D. spearman (layer 0) ==")
out.append("%-12s %s   median" % ("metric", " ".join("s%d" % r["seed"] for r in runs)))
keys = [k for k in ORDER if k in runs[0]["single_delete"]["spearman"]]
for k in keys:
    v = [r["single_delete"]["spearman"][k] for r in runs]
    out.append("%-12s %s   %+.4f"
               % (k, " ".join("%+.3f" % x for x in v), med(v)))
if runs[0].get("shapley"):
    v = [r["shapley"]["spearman"] for r in runs if r.get("shapley")]
    out.append("%-12s %s   %+.4f"
               % ("shapley", " ".join("%+.3f" % x for x in v), med(v)))

out.append("\n== C. deletion curves (acc %) ==")
for l in range(3):
    out.append("-- layer %d --" % l)
    out.append("%-12s %s" % ("metric", " ".join("%6s" % (f + "%") for f in FR)))
    for k in ORDER + ["random"]:
        cells = []
        for f in FR:
            v = [100 * r["curves"]["layer%d" % l][f][k]["acc"] for r in runs]
            cells.append("%6.2f" % med(v))
        out.append("%-12s %s" % (k, " ".join(cells)))

out.append("\n== B. distributions (median over seeds) ==")
for l in range(3):
    out.append("-- layer %d --" % l)
    out.append("%-12s %12s %12s %12s" % ("metric", "min", "median", "max"))
    for k in ORDER:
        mn = med([r["distributions"][k][l]["min"] for r in runs])
        md = med([r["distributions"][k][l]["median"] for r in runs])
        mx = med([r["distributions"][k][l]["max"] for r in runs])
        out.append("%-12s %12.4g %12.4g %12.4g" % (k, mn, md, mx))

txt = "\n".join(out)
path = os.path.join(HERE, "runs", "imp_summary.txt")
with open(path, "w", encoding="utf-8") as fh:
    fh.write(txt)
print(txt)
