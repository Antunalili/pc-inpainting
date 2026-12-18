"""Prune-and-sprout (condition A only) with per-round convergence training.

Same S1 data, network, rho=0.20 start mask, and ePC recipe as
``struct_grow_rho20.py`` (cycle 3, step 3), but each round trains until
validation convergence instead of a fixed 2 epochs:

  * train at least ``--min-epochs`` epochs (default 2)
  * afterwards, compute pooled R^2 on the full validation split after every
    epoch; improvement must exceed ``--min-delta`` (default 1e-3) relative
    to the best validation R^2 seen since the minimum-epoch point to reset
    the patience counter
  * stop and run structure ops once ``--patience`` (default 5) consecutive
    epochs fail to improve by more than min_delta
  * hard cap of ``--max-epochs`` (default 40) epochs per round; reaching it
    without meeting the patience rule is recorded as not converged (cap)
  * 20 rounds, 3 seeds, no extra total-epoch cap (upper bound 800 epochs)

The ePC core is reused untouched via ``reg_sparse`` / ``pc_e``. Structure
operations, statistics, and Sparse bookkeeping are imported from
``struct_grow_rho20`` so condition A behaves identically apart from the
longer per-round training.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time

import numpy as np
import torch

import lightning  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(HERE)
sys.path.insert(0, REPO)
sys.path.insert(0, HERE)

import reg_sparse as rs  # noqa: E402
from reg_epc import BATCH  # noqa: E402
import struct_grow_rho20 as sg  # noqa: E402

DEVICE = sg.DEVICE
N_IN, N_W, N_OUT = sg.N_IN, sg.N_W, sg.N_OUT
MASKED = sg.MASKED
OUT_DIR = os.path.join(HERE, "results_struct_conv")


class EarlyStopper:
    """Patience/min-delta stopper whose checks start after ``min_epochs``."""

    def __init__(self, min_epochs=2, patience=5, min_delta=1e-3,
                 max_epochs=40):
        if min_epochs < 1:
            raise ValueError("min_epochs must be >= 1")
        if max_epochs < min_epochs:
            raise ValueError("max_epochs must be >= min_epochs")
        self.min_epochs = int(min_epochs)
        self.patience = int(patience)
        self.min_delta = float(min_delta)
        self.max_epochs = int(max_epochs)
        self.best = None
        self.bad_epochs = 0
        self.converged = False
        self.stopped = False
        self.stop_epoch = None

    def update(self, epoch, val_r2):
        """Feed the epoch-end val R^2; return True if training should stop."""
        if self.stopped:
            return True
        if epoch < self.min_epochs:
            return False
        if self.best is None:
            # Minimum-epoch point seeds the best-so-far baseline.
            self.best = val_r2
        elif val_r2 - self.best > self.min_delta:
            self.best = val_r2
            self.bad_epochs = 0
        else:
            self.bad_epochs += 1
            if self.bad_epochs >= self.patience:
                self.converged = True
                self.stopped = True
                self.stop_epoch = epoch
                return True
        if epoch >= self.max_epochs:
            self.stopped = True
            self.stop_epoch = epoch
            return True
        return False


def load_data():
    d = np.load(sg.S1_DATA)
    tr_x = torch.from_numpy(d["x_train"]).float().to(DEVICE)
    tr_y = torch.from_numpy(d["y_train"]).float().reshape(-1, 1).to(DEVICE)
    va_x = torch.from_numpy(d["x_val"]).float().to(DEVICE)
    va_y = torch.from_numpy(d["y_val"]).float().reshape(-1, 1).to(DEVICE)
    te_x = torch.from_numpy(d["x_test"]).float().to(DEVICE)
    te_y = torch.from_numpy(d["y_test"]).float().reshape(-1, 1).to(DEVICE)
    return tr_x, tr_y, va_x, va_y, te_x, te_y


def train_epoch(pc, opt, sparse, X, Y, order_gen):
    """Train one epoch with the same shuffle order / step logic as S3."""
    n = X.shape[0]
    steps = n // BATCH
    total = 0.0
    pc.train()
    order = torch.randperm(n, generator=order_gen)
    for s in range(steps):
        idx = order[s * BATCH:(s + 1) * BATCH].to(X.device)
        loss = pc.training_step({"img": X[idx], "y": Y[idx]}, s)
        opt.zero_grad()
        loss.backward()
        opt.step()
        if sparse is not None:
            sparse.project()
        total += loss.item()
    return total / steps


def partial_record(cond, seed, e_lr, rounds, min_epochs, max_epochs,
                   patience, min_delta, limit_train, recipe, start_edges,
                   hist, final_edges, final_test_r2, final_val_r2, w1_rec,
                   elapsed, complete):
    rec = {
        "cond": cond,
        "seed": seed,
        "e_lr": e_lr,
        "rounds": rounds,
        "epochs_per_round": None,
        "epochs_per_round_list": [h["epochs"] for h in hist],
        "total_epochs": int(sum(h["epochs"] for h in hist)),
        "min_epochs": min_epochs,
        "max_epochs": max_epochs,
        "patience": patience,
        "min_delta": min_delta,
        "limit_train": limit_train,
        "recipe": recipe,
        "start_edges": start_edges,
        "final_edges": final_edges,
        "headline_r2": hist[-1]["test_r2_before_ops"] if hist else None,
        "final_test_r2": final_test_r2,
        "final_val_r2": final_val_r2,
        "w1_recovery_first": w1_rec[0] if w1_rec else None,
        "w1_recovery_last": w1_rec[-1] if w1_rec else None,
        "w1_recovery_series": w1_rec,
        "deleted_total": sum(h.get("deleted", 0) for h in hist),
        "sprouted_total": sum(h.get("sprouted", 0) for h in hist),
        "hist": hist,
        "seconds": round(elapsed, 1),
        "complete": complete,
    }
    if complete:
        rec["epochs_per_round"] = rec["epochs_per_round_list"]
    return rec


def run(seed, e_lr, rounds, min_epochs, max_epochs, patience, min_delta,
        limit_train, out_dir, force=False):
    os.makedirs(out_dir, exist_ok=True)
    final_path = os.path.join(out_dir, "A_seed%d.json" % seed)
    if os.path.exists(final_path) and not force:
        print("skip existing %s (use --force to rerun)" % final_path,
              flush=True)
        return None

    torch.manual_seed(seed)
    np.random.seed(seed)
    torch.cuda.manual_seed_all(seed)
    lightning.seed_everything(seed, workers=True)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False

    tr_x, tr_y, va_x, va_y, te_x, te_y = load_data()
    if limit_train < 1.0:
        k = max(BATCH * 4, int(tr_x.shape[0] * limit_train))
        tr_x, tr_y = tr_x[:k], tr_y[:k]
    sub_x, sub_y = sg.fixed_subset(tr_x, tr_y)

    masks, _ = rs.make_masks_for_rho(sg.RHO_START)
    pc = rs.PCE(rs.build_arch(masks), iters=sg.ITERS, e_lr=e_lr,
                w_lr=sg.W_LR).to(DEVICE)
    pc.batch_size = BATCH
    opt = pc.configure_optimizers()
    sp = sg.Sparse(pc, masks, opt)
    pc.log = sg._noop_log

    start_edges = sp.counts() + [N_W * N_OUT]
    rng = np.random.default_rng(9000 + 101 * seed + ord("A"))
    order_gen = torch.Generator().manual_seed(seed)
    recipe = {
        "e_lr": e_lr, "w_lr": sg.W_LR, "iters": sg.ITERS,
        "batch_size": BATCH,
        "optimizer": "torch.optim.Adam(pc.layers.parameters(), lr=w_lr)",
        "weight_decay": 0.0, "loss": "MSE (0.5*sum)",
        "hidden": "tanh", "output": "linear",
        "convergence_metric": "pooled R2 on full 20k validation split",
        "convergence_rule": (
            "min_epochs=2; best=val_r2@ep2; improvement>min_delta resets "
            "bad_epochs; stop when bad_epochs>=patience; cap=max_epochs"
        ),
        "min_epochs": min_epochs, "patience": patience,
        "min_delta": min_delta, "max_epochs": max_epochs,
    }
    hist = []
    w1_rec = []
    t0 = time.time()
    print("\n=== A(conv) seed %d e_lr=%.4g rounds=%d min=%d max=%d "
          "patience=%d min_delta=%.4g limit=%.3f ==="
          % (seed, e_lr, rounds, min_epochs, max_epochs, patience,
             min_delta, limit_train), flush=True)
    print("start edges W1/W2/W3=%s mask=rho0.20_shared" % start_edges,
          flush=True)

    for rnd in range(rounds):
        sp.round = rnd
        tr = time.time()
        stopper = EarlyStopper(min_epochs, patience, min_delta, max_epochs)
        epoch_log = []
        loss = float("nan")
        for ep in range(1, max_epochs + 1):
            loss = train_epoch(pc, opt, sp, tr_x, tr_y, order_gen)
            val_r2 = sg.test_r2(pc, va_x, va_y)
            epoch_log.append({
                "epoch": ep,
                "train_loss": float(loss),
                "val_r2": float(val_r2),
            })
            if stopper.update(ep, val_r2):
                break
        epochs_used = len(epoch_log)
        val_before = epoch_log[-1]["val_r2"]
        test_before = sg.test_r2(pc, te_x, te_y)
        train_secs = round(time.time() - tr, 2)

        rec = {
            "round": rnd,
            "epochs": epochs_used,
            "train_loss": float(loss),
            "val_r2_before_ops": float(val_before),
            "test_r2_before_ops": float(test_before),
            "converged": bool(stopper.converged),
            "hit_max_epochs": bool((not stopper.converged)
                                   and epochs_used >= max_epochs),
            "stop_reason": "converged" if stopper.converged else "max_epochs",
            "best_val_r2": float(stopper.best),
            "bad_epochs_at_stop": int(stopper.bad_epochs),
            "seconds": train_secs,
            "epoch_log": epoch_log,
            "edges": sp.counts() + [N_W * N_OUT],
            "edges_total": int(sum(sp.counts()) + N_W * N_OUT),
            "w1_recovery": sg.recovery_w1(sp),
        }
        w1_rec.append(rec["w1_recovery"])

        A, E = sg.collect(pc, sub_x, sub_y)
        cs, es = sg.scores(A, E)
        hungry, tie_fix = sg.hungry_sets(es)
        prot_frac = [
            float(sp.protected(l).sum()) / max(1, int(sp.mask[l].sum()))
            for l in range(MASKED)
        ]
        prev = hist[-1]["hungry_mask"] if hist else None
        cur_h = [int(sum(1 << j for j in np.flatnonzero(h)))
                 for h in hungry]
        overlap = None
        if prev is not None:
            overlap = []
            for p, c in zip(prev, cur_h):
                same = bin(p & c).count("1")
                union = bin(p | c).count("1")
                overlap.append(same / union if union else 0.0)
        rec.update({
            "hungry_mask": cur_h,
            "hungry_tie_fix": tie_fix,
            "hungry_jaccard_prev": overlap,
            "eps_rms": [[round(float(v), 6) for v in es[l]]
                        for l in range(MASKED)],
            "eps_median": [float(es[l].median()) for l in range(MASKED)],
            "eps_cv": [float(es[l].std() / es[l].mean())
                       for l in range(MASKED)],
            "protected_frac": prot_frac,
        })

        d, s, blocked, new_edges, gate = sg.apply_ops(
            sp, cs, es, hungry, rng, "A")
        r2_after = sg.test_r2(pc, te_x, te_y)
        val_after = sg.test_r2(pc, va_x, va_y)
        rec.update({
            "gate_mask": gate,
            "deleted": d,
            "sprouted": s,
            "blocked_by_protection": blocked,
            "new_edges": len(new_edges),
            "test_r2_after_ops": float(r2_after),
            "val_r2_after_ops": float(val_after),
            "edges_after_ops": sp.counts() + [N_W * N_OUT],
            "edges_total_after_ops": int(sum(sp.counts()) + N_W * N_OUT),
        })
        hist.append(rec)
        print("  r%02d ep=%2d %s loss=%.5f valR2=%.4f testR2=%.4f "
              "edges=%s -%d +%d (blocked %d) prot=%.3f testR2_after=%.4f "
              "%.1fs"
              % (rnd, epochs_used,
                 "conv" if stopper.converged else "CAP ",
                 loss, val_before, test_before, rec["edges"], d, s,
                 blocked, float(np.mean(prot_frac)), r2_after,
                 train_secs), flush=True)

        final_edges = sp.counts() + [N_W * N_OUT]
        prog = partial_record(
            "A", seed, e_lr, rounds, min_epochs, max_epochs, patience,
            min_delta, limit_train, recipe, start_edges, hist,
            final_edges, r2_after, val_after, w1_rec,
            time.time() - t0, False)
        prog_path = os.path.join(out_dir, "A_seed%d.progress.json" % seed)
        with open(prog_path, "w", encoding="utf-8") as fh:
            json.dump(prog, fh, indent=2)

    final_edges = sp.counts() + [N_W * N_OUT]
    final_test_r2 = sg.test_r2(pc, te_x, te_y)
    final_val_r2 = sg.test_r2(pc, va_x, va_y)
    rec = partial_record(
        "A", seed, e_lr, rounds, min_epochs, max_epochs, patience,
        min_delta, limit_train, recipe, start_edges, hist, final_edges,
        final_test_r2, final_val_r2, w1_rec, time.time() - t0, True)
    with open(final_path, "w", encoding="utf-8") as fh:
        json.dump(rec, fh, indent=2)
    print("FINAL A(conv) seed=%d total_epochs=%d epochs=%s "
          "headline_r2=%.5f final_r2=%.5f edges=%s %.0fs -> %s"
          % (seed, rec["total_epochs"], rec["epochs_per_round_list"],
             rec["headline_r2"], rec["final_test_r2"],
             rec["final_edges"], rec["seconds"], final_path), flush=True)
    return rec


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    ap.add_argument("--e-lr", type=float, default=0.001)
    ap.add_argument("--rounds", type=int, default=20)
    ap.add_argument("--min-epochs", type=int, default=2)
    ap.add_argument("--max-epochs", type=int, default=40)
    ap.add_argument("--patience", type=int, default=5)
    ap.add_argument("--min-delta", type=float, default=1e-3)
    ap.add_argument("--limit-train", type=float, default=1.0)
    ap.add_argument("--out", default=OUT_DIR)
    ap.add_argument("--force", action="store_true")
    args = ap.parse_args()
    for seed in args.seeds:
        run(seed, args.e_lr, args.rounds, args.min_epochs,
            args.max_epochs, args.patience, args.min_delta,
            args.limit_train, args.out, force=args.force)


if __name__ == "__main__":
    main()
