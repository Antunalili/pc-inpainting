"""Matched-budget null model for the prune-and-sprout experiment.

Why this exists
---------------
Condition A ends with 4,752 edges and peaks at 0.8757; condition B never moves
and ends at 0.8254 with 1,648 edges.  The tempting reading is "the score-based
structure search paid off".  But A also *has 2.9x more edges*, and A is behind
B at every round before r12.  So two explanations are still alive:

  H1  selection quality  -- A's extra edges are placed better than chance
  H2  edge count         -- any 4,752 edges trained for 40 epochs would do

This script kills one of them.  It builds a *fixed* random mask with the same
per-layer edge counts A finished with, trains it for the same 40 epochs with
no structural surgery at all, and compares the curve to A's.

  null  == 0.87  -> H2.  A's gain is parameter count, selection added nothing.
  null  <  0.87  -> H1 survives; selection put edges somewhere useful.

It also runs the same null at B's budget (1,648 edges) as a sanity check: that
must reproduce B's 0.8254, otherwise the harness is broken.
"""
from __future__ import annotations

import argparse
import glob
import json
import os
import statistics
import sys

import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

import sparse_grow as S  # noqa: E402

RESULTS = os.path.join(HERE, "results_sparse")


def grow_mask_to(masks: list[np.ndarray], target: list[int],
                 seed: int) -> list[np.ndarray]:
    """Add random missing edges until layer l reaches target[l]."""
    rng = np.random.default_rng(seed)
    out = []
    for l, (m, tgt) in enumerate(zip(masks, target)):
        m = m.copy()
        need = tgt - int(m.sum())
        if need > 0:
            flat = np.flatnonzero(~m.ravel())
            pick = rng.choice(flat, size=need, replace=False)
            m.ravel()[pick] = True
        out.append(m)
    return out


def per_layer_edges(run_json: str) -> list[int] | None:
    if not os.path.exists(run_json):
        return None
    with open(run_json, encoding="utf-8") as fh:
        d = json.load(fh)
    return d.get("final_budget", {}).get("per_layer")


def median_a_targets(results_dir: str) -> list[int] | None:
    """Per-layer median of the edge counts every A seed actually ended with.

    A's end point is seed-dependent (4,318-4,791 total), so pinning the null to
    seed 0 would hand it either more or fewer edges than A's median run.  The
    null is supposed to answer "what would this many edges do", so match the
    median budget, not one arbitrary seed.
    """
    paths = sorted(glob.glob(os.path.join(results_dir, "A_seed*.json")))
    if not paths:
        return None
    rows = []
    for p in paths:
        lay = per_layer_edges(p)
        if lay:
            rows.append(lay)
    if not rows:
        return None
    n = min(len(r) for r in rows)
    return [int(round(statistics.median(r[l] for r in rows))) for l in range(n)]


def run_null(tag: str, targets: list[int], seed: int, rounds: int,
             epochs_per_round: int, data, out_dir: str) -> dict:
    train_x, train_y, test_x, test_y = data
    print("\n=== null %s seed %d (targets %s) ===" % (tag, seed, targets),
          flush=True)

    pc = S.build(seed)
    opt = pc.configure_optimizers()
    masks = grow_mask_to(S.make_mask(), targets, seed=7000 + seed)
    sp = S.Sparse(pc, masks)
    sp.pc._opt = opt

    budget = S.edge_budget(masks)
    print("start: %d edges (%.2f%%), per layer %s"
          % (budget["total"], 100 * budget["density"], budget["per_layer"]),
          flush=True)

    hist = []
    for rnd in range(rounds):
        sp.round = rnd
        e = S.train_epoch(pc, opt, sp, train_x, train_y, rnd,
                          epochs_per_round)
        acc = S.accuracy(pc, test_x, test_y)
        hist.append({"round": rnd, "acc": acc, "e_local": e,
                     "edges": sp.add_counts()})
        print("  r%02d acc=%.4f E=%.4f edges=%d"
              % (rnd, acc, e, sum(sp.add_counts())), flush=True)

    rec = {"tag": tag, "seed": seed, "targets": targets, "hist": hist,
           "final_acc": hist[-1]["acc"], "budget": budget,
           "epochs_per_round": epochs_per_round}
    os.makedirs(out_dir, exist_ok=True)
    p = os.path.join(out_dir, "null_%s_seed%d.json" % (tag, seed))
    with open(p, "w", encoding="utf-8") as fh:
        json.dump(rec, fh)
    print("final acc=%.4f  wrote %s" % (rec["final_acc"], p), flush=True)
    return rec


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, nargs="+", default=[0])
    ap.add_argument("--rounds", type=int, default=20)
    ap.add_argument("--epochs-per-round", type=int, default=2)
    ap.add_argument("--out", default=RESULTS)
    args = ap.parse_args()

    data = S.load_data()

    # target edge counts: median of what A actually ended with, per layer
    a_targets = median_a_targets(args.out)
    if a_targets is None:
        # fall back to the observed seed-0 end point
        a_targets = [1568 + 3150, 32 + 40, 32 + 40, 16]
        print("A_seed*.json missing, using fallback targets", flush=True)
    # A grows W1, W2, W3; keep W4 at its 16.
    # NOTE: there is no B-budget null here on purpose.  B *is* a fixed random
    # mask at 1,648 edges trained with no surgery, so `grow_mask_to(make_mask(),
    # b_targets)` is a no-op and the "null at B's budget" would be a bit-exact
    # duplicate of B itself.  B's three seeds already serve as that check.

    for seed in args.seeds:
        run_null("A_budget", list(a_targets), seed, args.rounds,
                 args.epochs_per_round, data, args.out)


if __name__ == "__main__":
    main()
