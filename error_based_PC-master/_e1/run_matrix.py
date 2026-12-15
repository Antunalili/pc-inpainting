"""Run the paper's Table 1 / D.1 cells one at a time, cheapest first.

Every config below is copied from Appendix E of the paper (Tables E.1-E.6),
so nothing is being tuned here -- this is a pure reproduction check.

Usage:
    python _e1/run_matrix.py            # run everything still missing
    python _e1/run_matrix.py --dry-run  # just print the plan
"""
from __future__ import annotations

import json
import os
import subprocess
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(HERE)
PY = os.path.join(HERE, "env", "Scripts", "python.exe")
RUNS = os.path.join(HERE, "runs")
RESULTS = os.path.join(HERE, "results")

# (name, kwargs, paper_target_string)
# MNIST targets from Table 1 / D.1, hyperparams from Tables E.1-E.3.
CONFIGS = [
    # --- already finished in the first manual run (98.05%) ---
    dict(
        name="epc_mnist_mlp_mse",
        args=dict(dataset="MNIST", deep=0, algo="EO", ce=0,
                  iters=4, e_lr=0.05, w_lr=1e-4, epochs=25),
        target="98.28+-0.09 (Table 1, MLP+MNIST, MSE, ePC)",
    ),
    # --- backprop baselines: no inner loop, so these are minutes ---
    dict(
        name="bp_mnist_mlp_mse",
        args=dict(dataset="MNIST", deep=0, algo="BP", ce=0,
                  iters=1, e_lr=0.1, w_lr=3e-4, epochs=16),
        target="98.30+-0.15 (Table 1, MLP+MNIST, MSE, BP)",
    ),
    dict(
        name="bp_deep_mnist_mse",
        args=dict(dataset="MNIST", deep=1, algo="BP", ce=0,
                  iters=1, e_lr=0.1, w_lr=3e-4, epochs=22),
        target="97.89+-0.15 (Table D.1, Deep MLP+MNIST, MSE, BP)",
    ),
    dict(
        name="bp_mnist_mlp_ce",
        args=dict(dataset="MNIST", deep=0, algo="BP", ce=1,
                  iters=1, e_lr=0.1, w_lr=1e-4, epochs=20),
        target="98.13+-0.08 (Table 1, MLP+MNIST, CE, BP)",
    ),
    # --- ePC: iters=4 so still affordable ---
    dict(
        name="epc_mnist_mlp_ce",
        args=dict(dataset="MNIST", deep=0, algo="EO", ce=1,
                  iters=4, e_lr=0.001, w_lr=1e-4, epochs=20),
        target="98.11+-0.08 (Table 1, MLP+MNIST, CE, ePC)",
    ),
    dict(
        name="epc_deep_mnist_mse",
        args=dict(dataset="MNIST", deep=1, algo="EO", ce=0,
                  iters=4, e_lr=0.001, w_lr=1e-4, epochs=14),
        target="97.11+-0.39 (Table D.1, Deep MLP+MNIST, MSE, ePC)",
    ),
    # --- sPC: iters=16 with a slow state loop, so this one is last ---
    dict(
        name="spc_mnist_mlp_mse",
        args=dict(dataset="MNIST", deep=0, algo="SO", ce=0,
                  iters=16, e_lr=0.01, w_lr=1e-4, epochs=25),
        target="98.42+-0.08 (Table 1, MLP+MNIST, MSE, sPC)",
    ),
    # --- FashionMNIST spot check of the second dataset ---
    dict(
        name="epc_fashion_mlp_mse",
        args=dict(dataset="FashionMNIST", deep=0, algo="EO", ce=0,
                  iters=16, e_lr=0.01, w_lr=5e-5, epochs=12),
        target="87.02+-0.24 (Table 1, MLP+FashionMNIST, MSE, ePC)",
    ),
]


def json_path(name: str) -> str:
    return os.path.join(RESULTS, name + ".json")


def run_one(cfg: dict) -> bool:
    name = cfg["name"]
    out = json_path(name)
    if os.path.exists(out):
        print("[skip] %s already has a result" % name, flush=True)
        return True

    cmd = [PY, "-u", os.path.join(HERE, "run_epc.py"),
           "--seed", "0", "--final-run", "1", "--out", out]
    for k, v in cfg["args"].items():
        cmd += ["--" + k.replace("_", "-"), str(v)]

    log = os.path.join(RUNS, name + ".log")
    print("[run ] %s -> target %s" % (name, cfg["target"]), flush=True)
    t0 = time.time()
    with open(log, "w", encoding="utf-8", errors="replace") as fh:
        proc = subprocess.run(cmd, stdout=fh, stderr=subprocess.STDOUT)
    dt = time.time() - t0

    ok = proc.returncode == 0 and os.path.exists(out)
    if ok:
        with open(out, encoding="utf-8") as fh:
            rec = json.load(fh)
        print("[done] %-22s acc=%.2f%%  %.0fs  target=%s"
              % (name, 100 * rec["test_acc"], dt, cfg["target"]), flush=True)
    else:
        print("[FAIL] %s rc=%d, see %s" % (name, proc.returncode, log), flush=True)
    return ok


def main():
    os.makedirs(RUNS, exist_ok=True)
    os.makedirs(RESULTS, exist_ok=True)
    dry = "--dry-run" in sys.argv

    if dry:
        for c in CONFIGS:
            status = "have" if os.path.exists(json_path(c["name"])) else "todo"
            print("%-24s %-5s %s" % (c["name"], status, c["target"]))
        return

    for c in CONFIGS:
        run_one(c)

    print("\n=== summary ===", flush=True)
    for c in CONFIGS:
        p = json_path(c["name"])
        if not os.path.exists(p):
            print("%-24s MISSING" % c["name"])
            continue
        with open(p, encoding="utf-8") as fh:
            rec = json.load(fh)
        print("%-24s %.2f%%   %s"
              % (c["name"], 100 * rec["test_acc"], c["target"]))


if __name__ == "__main__":
    main()
