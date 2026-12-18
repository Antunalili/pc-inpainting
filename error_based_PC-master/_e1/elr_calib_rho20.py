"""Step-0 calibration of e_lr on the rho=0.20 sparse regression start.

Task (cycle 3, step 3, brief 1):
    rho = 0.20, network 20 -> 16 -> 16 -> 1, same S1 split (80k/20k/20k).
    e_lr in {0.001, 0.002, 0.005}, 40 epochs, 3 seeds.
    Pick the e_lr with the highest, stable (no rebound) test R^2 -> e_lr_star.

Everything else matches the S1 calibrated sparse recipe / reg_sparse.py:
    w_lr = 1e-4, iters = 4, batch = 64, Adam(lr=w_lr), weight_decay = 0,
    MSE (0.5 * sum), tanh hidden layers, linear output, fixed rho=0.20 mask
    shared by all seeds (W1 64, W2 55, W3 16).

The e_lr=0.005 / seed=1 / 40-epoch run already exists as
``results_reg_sparse/ext40_elr0.005_rho0.2_seed1.json``; this script reuses it
only if its recipe matches exactly.
"""
from __future__ import annotations

import argparse
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

import reg_sparse as rs  # noqa: E402

E_LR_GRID = [0.001, 0.002, 0.005]
RHO = 0.20
EPOCHS = 40
SEEDS = [0, 1, 2]
OUT_DIR = rs.OUT_DIR


def existing_ext40(e_lr: float, seed: int) -> str:
    return os.path.join(OUT_DIR, "ext40_elr%g_rho0.2_seed%d.json" % (e_lr, seed))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, nargs="+", default=SEEDS)
    ap.add_argument("--e-lrs", type=float, nargs="+", default=E_LR_GRID)
    ap.add_argument("--epochs", type=int, default=EPOCHS)
    ap.add_argument("--force", action="store_true")
    ap.add_argument("--shard", type=int, default=0)
    ap.add_argument("--nshards", type=int, default=1)
    args = ap.parse_args()

    masks, info = rs.make_masks_for_rho(RHO)
    conn = rs.check_connectivity(*masks)
    assert all(v for k, v in conn.items() if isinstance(v, bool)), conn
    print("rho=%.2f W1=%d W2=%d W3=%d masked=%d  conn=%s"
          % (RHO, int(masks[0].sum()), int(masks[1].sum()), rs.N_W * rs.N_OUT,
             int(masks[0].sum() + masks[1].sum()), conn), flush=True)

    cases = [(e_lr, seed) for e_lr in args.e_lrs for seed in args.seeds]
    for idx, (e_lr, seed) in enumerate(cases):
        if idx % args.nshards != args.shard:
            continue
        tag = "calib40_rho0.2_elr%g_seed%d" % (e_lr, seed)
        out_path = os.path.join(OUT_DIR, "%s.json" % tag)
        if not args.force and os.path.exists(out_path):
            print("skip existing %s" % out_path, flush=True)
            continue

        # Reuse the exact pre-existing e_lr=0.005 seed-1 40-epoch run.
        ext = existing_ext40(e_lr, seed)
        if (not args.force and e_lr == 0.005 and seed == 1
                and os.path.exists(ext)):
            with open(ext, encoding="utf-8") as fh:
                rec = json.load(fh)
            r = rec.get("recipe", {})
            ok = (abs(float(r.get("e_lr", -1)) - e_lr) < 1e-12
                  and int(r.get("epochs", -1)) == args.epochs
                  and abs(float(rec.get("rho", -1)) - RHO) < 1e-12
                  and int(rec.get("seed", -1)) == seed
                  and int(rec.get("edge_counts", {}).get("W1", -1))
                  == int(masks[0].sum())
                  and int(rec.get("edge_counts", {}).get("W2", -1))
                  == int(masks[1].sum()))
            if ok:
                rec = dict(rec)
                rec["tag"] = tag
                rec["reused_from"] = os.path.basename(ext)
                with open(out_path, "w", encoding="utf-8") as fh:
                    json.dump(rec, fh, indent=2)
                print("REUSE %s -> %s  test_r2=%.5f"
                      % (os.path.basename(ext), out_path,
                         rec["test"]["r2_pooled"]), flush=True)
                continue
            print("ext40 recipe mismatch, rerunning instead: %s" % ext,
                  flush=True)

        rs.run_one(RHO, seed, masks, epochs=args.epochs, e_lr=e_lr, tag=tag)


if __name__ == "__main__":
    main()
