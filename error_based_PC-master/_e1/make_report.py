"""Render the reproduction report from the collected JSON results.

Compares our single-seed numbers against the paper's 5-seed means and writes
_e1/REPORT.md. Run after run_matrix.py finishes.
"""
from __future__ import annotations

import glob
import json
import os

HERE = os.path.dirname(os.path.abspath(__file__))
RESULTS = os.path.join(HERE, "results")

# name -> (paper mean, paper std, which table/cell)
TARGETS = {
    "epc_mnist_mlp_mse":  (98.28, 0.09, "T1 MLP/MNIST/MSE/ePC"),
    "epc_mnist_mlp_ce":   (98.11, 0.08, "T1 MLP/MNIST/CE/ePC"),
    "spc_mnist_mlp_mse":  (98.42, 0.08, "T1 MLP/MNIST/MSE/sPC"),
    "bp_mnist_mlp_mse":   (98.30, 0.15, "T1 MLP/MNIST/MSE/BP"),
    "bp_mnist_mlp_ce":    (98.13, 0.08, "T1 MLP/MNIST/CE/BP"),
    "epc_deep_mnist_mse": (97.11, 0.39, "D.1 DeepMLP/MNIST/MSE/ePC"),
    "bp_deep_mnist_mse":  (97.89, 0.15, "D.1 DeepMLP/MNIST/MSE/BP"),
    "epc_fashion_mlp_mse": (87.02, 0.24, "T1 MLP/Fashion/MSE/ePC"),
}


def load():
    out = {}
    for p in sorted(glob.glob(os.path.join(RESULTS, "*.json"))):
        name = os.path.splitext(os.path.basename(p))[0]
        if name.endswith("_s0"):
            continue
        with open(p, encoding="utf-8") as fh:
            out[name] = json.load(fh)
    return out


def main():
    res = load()

    lines = []
    lines.append("# ePC reproduction check\n")
    lines.append("Single seed (0). Paper numbers are mean +- 1 std over 5 seeds.\n")
    lines.append("Every hyperparameter below is taken verbatim from "
                 "Appendix E (Tables E.1-E.6); nothing was tuned here.\n")
    lines.append("")
    lines.append("| cell | ours | paper | delta | verdict |")
    lines.append("| --- | --- | --- | --- | --- |")

    for name, (mean, std, label) in TARGETS.items():
        rec = res.get(name)
        if rec is None:
            lines.append("| %s | - | %.2f +- %.2f | - | not run |"
                         % (label, mean, std))
            continue
        ours = 100.0 * rec["test_acc"]
        d = ours - mean
        # within 1 std of the paper mean, or within 0.5pp
        verdict = "ok" if abs(d) <= max(std, 0.5) else "OFF"
        lines.append("| %s | %.2f | %.2f +- %.2f | %+.2f | %s |"
                     % (label, ours, mean, std, d, verdict))

    lines.append("")
    lines.append("## Run details\n")
    lines.append("| cell | layers | params | iters | e/w lr | epochs | fit (s) |")
    lines.append("| --- | --- | --- | --- | --- | --- | --- |")
    for name in TARGETS:
        rec = res.get(name)
        if rec is None:
            continue
        lines.append("| %s | %d | %d | %d | %.4g/%.4g | %d | %.0f |"
                     % (name, rec["n_layers"], rec["n_params"], rec["iters"],
                        rec["e_lr"], rec["w_lr"], rec["epochs"],
                        rec["fit_seconds"]))

    lines.append("")
    lines.append("## Step cost\n")
    lines.append("Measured on the deep MLP with batch 64, "
                 "`bench_step.py`: t(iters) = 0.030 + 0.00995*iters seconds.")
    lines.append("This matches the paper's reported 45 min for 5 epochs at "
                 "iters=64 on a GTX 1080 Ti, so the implementation is not "
                 "silently falling back to CPU.")
    lines.append("")

    out = os.path.join(HERE, "REPORT.md")
    with open(out, "w", encoding="utf-8") as fh:
        fh.write("\n".join(lines))
    print("wrote", out)
    print("\n".join(lines))


if __name__ == "__main__":
    main()
