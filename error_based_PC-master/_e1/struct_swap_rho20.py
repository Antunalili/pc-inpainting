"""Edge swap (prune 1 + sprout 1, net 0) on the rho=0.20 sparse S1 start.

Protocol (cycle 3, step 7):
  * data/net/start mask/ePC core: identical to step 6 (struct_grow_conv.py)
  * 40 rounds, seed 0 only
  * each round: train >=2 epochs until convergence (val R2, P=5, min_delta 1e-3,
    max 40 epochs per round), then structure swap:
      - prune: among ALL non-hungry units across both layers, pick one j at
        random; delete its single in-edge with the lowest |w_ij|*c_ij
        (protected edges ignored; keep every unit >=1 in-edge and every input
        >=1 out-edge; skipped candidates counted)
      - sprout: among ALL hungry units across both layers, pick the one with
        the highest eps; add one random missing in-edge (|w|=1e-2, random
        sign, protected for 5 rounds)
  * net edge budget stays constant at 135 (W1 64 / W2 55 / W3 16)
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
import struct_grow_conv as gc  # noqa: E402

DEVICE = sg.DEVICE
N_IN, N_W, N_OUT = sg.N_IN, sg.N_W, sg.N_OUT
MASKED = sg.MASKED
OUT_DIR = os.path.join(HERE, "results_struct_swap")

EarlyStopper = gc.EarlyStopper
load_data = gc.load_data
train_epoch = gc.train_epoch


def apply_swap(sp, cs, es, hungry, rng):
    """Delete 1 edge (lowest |w|*c in-edge of a random non-hungry unit) and
    sprout 1 edge (random missing in-edge of the highest-eps hungry unit)."""
    info = {
        "skip_protected": 0,
        "skip_low_out": 0,
        "skip_low_in": 0,
        "delete_aborted": False,
        "sprout_aborted": False,
    }

    # --- prune: random non-hungry unit across all layers
    non_hungry = [(l, j) for l in range(MASKED) for j in range(N_W)
                  if not bool(hungry[l][j])]
    l_del, j_del = non_hungry[int(rng.integers(len(non_hungry)))]
    m = sp.mask_np(l_del)
    w = sp.w_abs(l_del)
    prot = sp.protected(l_del)
    c = cs[l_del].numpy()
    indeg = int(m[j_del].sum())
    cand = list(np.flatnonzero(m[j_del]))
    cand.sort(key=lambda i: w[j_del, i] * c[i, j_del])
    deleted = None
    if indeg <= 1:
        info["delete_aborted"] = True
    else:
        for i in cand:
            if prot[j_del, i]:
                info["skip_protected"] += 1
                continue
            if indeg <= 1:
                info["skip_low_in"] += 1
                break
            if int(m[:, i].sum()) <= 1:
                info["skip_low_out"] += 1
                continue
            score = float(w[j_del, i] * c[i, j_del])
            sp.drop(l_del, j_del, [i])
            deleted = {
                "layer": int(l_del), "src": int(i), "dst": int(j_del),
                "score": score, "w": float(w[j_del, i]),
            }
            break
        if deleted is None:
            info["delete_aborted"] = True

    # --- sprout: highest-eps hungry unit across all layers
    best = None
    for l in range(MASKED):
        for j in range(N_W):
            if bool(hungry[l][j]):
                v = float(es[l][j])
                if best is None or v > best[0]:
                    best = (v, l, j)
    sprouted = None
    if best is not None:
        v, l_spr, j_spr = best
        m2 = sp.mask_np(l_spr)
        cands = np.flatnonzero(~m2[j_spr])
        if len(cands) == 0:
            info["sprout_aborted"] = True
        else:
            i_spr = int(cands[int(rng.integers(len(cands)))])
            sp.sprout(l_spr, j_spr, [i_spr], rng)
            sprouted = {
                "layer": int(l_spr), "src": int(i_spr), "dst": int(j_spr),
                "eps": v,
            }
    return deleted, sprouted, info


def partial_record(seed, e_lr, rounds, min_epochs, max_epochs, patience,
                   min_delta, limit_train, recipe, start_edges, hist,
                   final_edges, final_test_r2, final_val_r2, w1_rec, elapsed,
                   complete):
    rec = {
        "cond": "SWAP",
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
    final_path = os.path.join(out_dir, "S_seed%d.json" % seed)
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

    tr_x, tr_y, va_x, va_y, te_x, te_y = gc.load_data()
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
    rng = np.random.default_rng(9000 + 101 * seed + ord("S"))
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
        "protocol": "swap: prune 1 (random non-hungry unit, lowest |w|*c "
                    "in-edge) + sprout 1 (highest-eps hungry unit, random "
                    "missing in-edge, w=1e-2, protect 5 rounds); net 0",
    }
    hist = []
    w1_rec = []
    t0 = time.time()
    print("\n=== SWAP seed %d e_lr=%.4g rounds=%d min=%d max=%d "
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
            "stop_reason": ("converged" if stopper.converged
                            else "max_epochs"),
            "best_val_r2": float(stopper.best),
            "bad_epochs_at_stop": int(stopper.bad_epochs),
            "seconds": train_secs,
            "epoch_log": epoch_log,
            "edges": sp.counts() + [N_W * N_OUT],
            "edges_total": int(sum(sp.counts()) + N_W * N_OUT),
            "w1_recovery_before": sg.recovery_w1(sp),
        }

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

        deleted, sprouted, swap_info = apply_swap(sp, cs, es, hungry, rng)
        r2_after = sg.test_r2(pc, te_x, te_y)
        val_after = sg.test_r2(pc, va_x, va_y)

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
            "deleted": 1 if deleted is not None else 0,
            "sprouted": 1 if sprouted is not None else 0,
            "deleted_edge": deleted,
            "sprouted_edge": sprouted,
            "swap_info": swap_info,
            "test_r2_after_ops": float(r2_after),
            "val_r2_after_ops": float(val_after),
            "edges_after_ops": sp.counts() + [N_W * N_OUT],
            "edges_total_after_ops": int(sum(sp.counts()) + N_W * N_OUT),
            "w1_recovery": sg.recovery_w1(sp),
        })
        w1_rec.append(rec["w1_recovery"])
        hist.append(rec)

        de = deleted
        se = sprouted
        de_s = ("W%d/%d->%d" % (de["layer"] + 1, de["src"], de["dst"])
                if de else "abort")
        se_s = ("W%d/%d->%d" % (se["layer"] + 1, se["src"], se["dst"])
                if se else "abort")
        print("  r%02d ep=%2d %s loss=%.5f valR2=%.4f testR2=%.4f "
              "edges=%s del=%s spr=%s prot=(%.3f,%.3f) testR2_after=%.4f "
              "%.1fs"
              % (rnd, epochs_used,
                 "conv" if stopper.converged else "CAP ",
                 loss, val_before, test_before, rec["edges"], de_s, se_s,
                 prot_frac[0], prot_frac[1], r2_after, train_secs),
              flush=True)

        final_edges = sp.counts() + [N_W * N_OUT]
        prog = partial_record(
            seed, e_lr, rounds, min_epochs, max_epochs, patience,
            min_delta, limit_train, recipe, start_edges, hist,
            final_edges, r2_after, val_after, w1_rec,
            time.time() - t0, False)
        prog_path = os.path.join(out_dir, "S_seed%d.progress.json" % seed)
        with open(prog_path, "w", encoding="utf-8") as fh:
            json.dump(prog, fh, indent=2)

    final_edges = sp.counts() + [N_W * N_OUT]
    final_test_r2 = sg.test_r2(pc, te_x, te_y)
    final_val_r2 = sg.test_r2(pc, va_x, va_y)
    rec = partial_record(
        seed, e_lr, rounds, min_epochs, max_epochs, patience, min_delta,
        limit_train, recipe, start_edges, hist, final_edges, final_test_r2,
        final_val_r2, w1_rec, time.time() - t0, True)
    with open(final_path, "w", encoding="utf-8") as fh:
        json.dump(rec, fh, indent=2)
    print("FINAL SWAP seed=%d total_epochs=%d epochs=%s "
          "headline_r2=%.5f final_r2=%.5f edges=%s %.0fs -> %s"
          % (seed, rec["total_epochs"], rec["epochs_per_round_list"],
             rec["headline_r2"], rec["final_test_r2"],
             rec["final_edges"], rec["seconds"], final_path), flush=True)
    return rec


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, nargs="+", default=[0])
    ap.add_argument("--e-lr", type=float, default=0.001)
    ap.add_argument("--rounds", type=int, default=40)
    ap.add_argument("--min-epochs", type=int, default=2)
    ap.add_argument("--max-epochs", type=int, default=40)
    ap.add_argument("--patience", type=int, default=5)
    ap.add_argument("--min-delta", type=float, default=1e-3)
    ap.add_argument("--limit-train", type=float, default=1.0)
    ap.add_argument("--out", default=OUT_DIR)
    ap.add_argument("--force", action="store_true")
    args = ap.parse_args()
    for seed in args.seeds:
        run(seed, args.e_lr, args.rounds, args.min_epochs, args.max_epochs,
            args.patience, args.min_delta, args.limit_train, args.out,
            force=args.force)


if __name__ == "__main__":
    main()
