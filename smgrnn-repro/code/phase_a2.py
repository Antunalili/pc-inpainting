"""Phase A/B driver: theta_var x seed, fixed cadence, fixed expert.

    python phase_a2.py --unit episode --out logs/cycle2/phaseA_ep --jobs 5
    python phase_a2.py --unit episode --no-gate --out logs/cycle2/phaseB_ep
"""

from __future__ import annotations

import argparse
import os
import shutil
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed

ENV = "CartPole-v1"
EXPERT_SRC = os.path.join("logs", "cycle2", "formal", "experts",
                          "CartPole-v1_seed0.pt")
PY = sys.executable


def run_one(job):
    theta, seed, unit, out_root, episodes, tag, no_gate = job
    run_dir = os.path.join(out_root, tag)
    edir = os.path.join(run_dir, "experts")
    os.makedirs(edir, exist_ok=True)
    dst = os.path.join(edir, f"{ENV}_seed{seed}.pt")
    if not os.path.exists(dst):
        shutil.copyfile(EXPERT_SRC, dst)
    cmd = [
        PY, "-m", "smgrnn.run",
        "--env", ENV, "--seed", str(seed), "--episodes", str(episodes),
        "--out", run_dir, "--update-unit", unit, "--spm-unit", unit,
        "--threads", "1", "--theta-var", repr(theta),
        "--log-every", str(max(50, episodes // 10)),
    ]
    if no_gate:
        cmd.append("--no-maturity-gate")
    t0 = time.time()
    p = subprocess.run(cmd, capture_output=True, text=True)
    return tag, p.returncode, time.time() - t0, p.stdout[-400:], p.stderr[-900:]


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--unit", default="step", choices=["step", "episode"])
    ap.add_argument("--episodes", type=int, default=1000)
    ap.add_argument("--seeds", type=int, default=5)
    ap.add_argument("--thetas", default="0.01,0.05,0.1,0.2,0.5")
    ap.add_argument("--out", required=True)
    ap.add_argument("--jobs", type=int, default=10)
    ap.add_argument("--prefix", default="")
    ap.add_argument("--no-gate", action="store_true")
    a = ap.parse_args(argv)

    thetas = [float(t) for t in a.thetas.split(",") if t]
    jobs = []
    for theta in thetas:
        for seed in range(a.seeds):
            tag = f"{a.prefix}t{theta:g}_s{seed}"
            jobs.append((theta, seed, a.unit, a.out, a.episodes, tag,
                         a.no_gate))

    print(f"launching {len(jobs)} runs, unit={a.unit}, "
          f"gate={'off' if a.no_gate else 'on'}, jobs={a.jobs}", flush=True)
    ok = 0
    with ThreadPoolExecutor(max_workers=a.jobs) as ex:
        futs = [ex.submit(run_one, j) for j in jobs]
        for fut in as_completed(futs):
            tag, rc, dt, out, err = fut.result()
            if rc == 0:
                ok += 1
                print(f"[ok] {tag} {dt:.0f}s", flush=True)
            else:
                print(f"[FAIL] {tag} rc={rc} {dt:.0f}s", flush=True)
                print(err, flush=True)
    print(f"done {ok}/{len(jobs)}", flush=True)
    return 0 if ok == len(jobs) else 1


if __name__ == "__main__":
    sys.exit(main())
