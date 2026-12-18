"""40-epoch extensions for cycle-3 sparse runs whose epoch-25 loss was still decreasing.

Branch ③ of the brief: if the last-epoch loss is still going down at epoch 25,
extend to 40 epochs and report it. These extensions keep the original masks,
e_lr and all other settings unchanged; only epochs goes from 25 to 40.
"""
from __future__ import annotations

import argparse
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

import reg_sparse as rs  # noqa: E402

EPOCHS_EXT = 40


def cases() -> list[tuple[str, float, float, int]]:
    # (tag_prefix, e_lr, rho, seed), ordered so every shard starts with rho=0.30
    out: list[tuple[str, float, float, int]] = []
    for rho in (0.30, 0.15, 0.10):
        for seed in (0, 1, 2):
            out.append(("ext40_elr0.002", 0.002, rho, seed))
    for seed in (0, 1, 2):
        out.append(("ext40_elr0.005", 0.005, 0.50, seed))
    out.append(("ext40_elr0.005", 0.005, 0.20, 1))
    out.append(("ext40_elr0.005", 0.005, 0.30, 1))
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--shard", type=int, default=0)
    ap.add_argument("--nshards", type=int, default=1)
    args = ap.parse_args()

    os.makedirs(rs.OUT_DIR, exist_ok=True)
    for i, (prefix, e_lr, rho, seed) in enumerate(cases()):
        if i % args.nshards != args.shard:
            continue
        masks, _ = rs.make_masks_for_rho(rho)
        conn = rs.check_connectivity(*masks)
        assert all(v for v in conn.values() if isinstance(v, bool)), conn
        tag = "%s_rho%g_seed%d" % (prefix, rho, seed)
        path = os.path.join(rs.OUT_DIR, "%s.json" % tag)
        if os.path.exists(path):
            print("skip existing %s" % path, flush=True)
            continue
        print("RUN shard=%d %s epochs=%d e_lr=%.4g rho=%.2f seed=%d"
              % (args.shard, tag, EPOCHS_EXT, e_lr, rho, seed), flush=True)
        rs.run_one(rho, seed, masks, epochs=EPOCHS_EXT, e_lr=e_lr, tag=tag)


if __name__ == "__main__":
    main()