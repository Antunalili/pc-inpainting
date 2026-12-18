"""T9 prune-and-sprout mechanism re-run with the clean CE recipe.

Only the recipe changes relative to ``sparse_grow.py``:
  * loss: cross entropy on logits
  * activation: GELU (unchanged; T9 already used GELU)
  * weight learning rate: 1e-3 (Adam)

The ePC update/inference core, masks (``make_mask``), structure operations
(``Sparse`` / ``apply_ops``), rounds (20 x 2 epochs), data split and seeds stay
the same as T9.  The zero model uses T9's A-budget random mask (4,748 edges).
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from types import MethodType

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(HERE)
sys.path.insert(0, REPO)
sys.path.insert(0, HERE)

import sparse_grow as S  # noqa: E402
from get_arch import MyLinear  # noqa: E402
from null_budget import grow_mask_to, median_a_targets  # noqa: E402
from pc_e import PCE  # noqa: E402

W_LR_CE = 1e-3
RESULTS = os.path.join(HERE, "results_epc_ce")
NULL_TARGETS = [4456, 136, 140, 16]   # T9 A-budget null, total 4,748 edges


def make_arch_ce():
    """784-16-16-16-10, GELU hidden layers, linear logits output."""
    return [
        nn.Sequential(MyLinear(S.N_IN, S.N_W), nn.GELU()),
        nn.Sequential(MyLinear(S.N_W, S.N_W), nn.GELU()),
        nn.Sequential(MyLinear(S.N_W, S.N_W), nn.GELU()),
        nn.Sequential(MyLinear(S.N_W, S.N_OUT)),   # no sigmoid for CE
    ]


def ce_class_loss(self, y_pred, y):
    return F.cross_entropy(y_pred, y, reduction="sum")


def build_ce(seed: int) -> PCE:
    torch.manual_seed(seed)
    np.random.seed(seed)
    torch.cuda.manual_seed_all(seed)
    pc = PCE(make_arch_ce(), iters=S.ITERS, e_lr=S.E_LR, w_lr=W_LR_CE).to(
        S.DEVICE)
    pc.batch_size = S.BATCH
    pc.class_loss = MethodType(ce_class_loss, pc)
    return pc


def train_epoch_logged(pc, opt, sparse, X, Y, rnd: int, n_ep: int,
                       epoch_log: list[dict]) -> float:
    """Same loop as sparse_grow.train_epoch, additionally logging epoch loss."""
    n = X.shape[0]
    steps = n // S.BATCH
    total = 0.0
    pc.train()
    for e in range(n_ep):
        g = torch.Generator(device="cpu").manual_seed(1000 + 7 * rnd + e)
        order = torch.randperm(n, generator=g)
        ep_total = 0.0
        for s in range(steps):
            idx = order[s * S.BATCH:(s + 1) * S.BATCH].to(X.device)
            loss = pc.training_step({"img": X[idx], "y": Y[idx]}, s)
            opt.zero_grad()
            loss.backward()
            opt.step()
            if sparse is not None:
                sparse.project()
            value = loss.item()
            total += value
            ep_total += value
        epoch_log.append({"epoch": rnd * n_ep + e + 1,
                          "loss": ep_total / steps})
    return total / (steps * n_ep)


def _get_null_targets() -> list[int]:
    """T9's zero-model per-layer targets; fall back to its recorded values."""
    targets = median_a_targets(S.RESULTS)
    if targets is None or sum(targets) != 4748:
        targets = list(NULL_TARGETS)
    assert sum(targets) == 4748, targets
    return list(targets)


def make_masks(cond: str, seed: int, null_targets: list[int]):
    if cond == "D":
        return [np.ones_like(m) for m in S.make_mask()]
    if cond == "null":
        return grow_mask_to(S.make_mask(), null_targets, seed=7000 + seed)
    # A/B/C all start from the same fixed T9 sparse mask.
    return S.make_mask()


def run_cond(cond: str, seed: int, rounds: int, data, out_dir: str,
             n_ep: int = S.EPOCHS_PER_ROUND) -> dict:
    train_x, train_y, test_x, test_y = data
    sub_x, sub_y = S.fixed_subset(train_x, train_y)
    null_targets = _get_null_targets()

    print("\n=== ePC+CE %s seed %d ===" % (cond, seed), flush=True)
    pc = build_ce(seed)
    opt = pc.configure_optimizers()
    masks = make_masks(cond, seed, null_targets)
    sparse = S.Sparse(pc, masks)
    sparse.pc._opt = opt
    rng = np.random.default_rng(9000 + seed)

    budget = S.edge_budget(masks)
    print("recipe: loss=CE, act=GELU, w_lr=%.0e, e_lr=%.3g, iters=%d, "
          "batch=%d, rounds=%d, epochs/round=%d"
          % (W_LR_CE, S.E_LR, S.ITERS, S.BATCH, rounds, n_ep), flush=True)
    print("start: %d edges (%.2f%%), per layer %s"
          % (budget["total"], 100 * budget["density"],
             budget["per_layer"]), flush=True)

    hist: list[dict] = []
    epoch_log: list[dict] = []
    added_log: list[list[tuple]] = []
    t_start = time.time()

    for rnd in range(rounds):
        sparse.round = rnd
        t0 = time.time()
        e_local = train_epoch_logged(pc, opt, sparse, train_x, train_y,
                                     rnd, n_ep, epoch_log)
        acc = S.accuracy(pc, test_x, test_y)
        A, E = S.collect(pc, sub_x, sub_y)
        cs, es = S.scores(A, E)

        hungry = [(es[l] >= es[l].median()).tolist()
                  for l in range(S.N_LAYERS - 1)]
        rec = {
            "round": rnd,
            "acc": acc,
            "e_local": e_local,
            "loss": e_local,
            "seconds": time.time() - t0,
            "edges": sparse.add_counts(),
            "indeg_mean": [float(sparse.mask[l].sum(1).float().mean())
                           for l in range(S.N_LAYERS)],
            "hungry": [int(sum(h)) for h in hungry],
            "eps_rms": [float(es[l].mean())
                        for l in range(S.N_LAYERS - 1)],
            "deleted": 0,
            "sprouted": 0,
            "deleted_strict_floor": 0,
        }

        if cond in ("A", "C"):
            d, strict, sprouted, new_edges = S.apply_ops(
                sparse, cs, es, hungry, rng, cond)
            added_log.append(new_edges)
            rec.update(deleted=d, sprouted=sprouted,
                       deleted_strict_floor=strict)
            print("  r%02d acc=%.4f loss=%.4f edges=%d -%d(floor=%d) +%d"
                  % (rnd, acc, e_local, sum(sparse.add_counts()), d, strict,
                     sprouted), flush=True)
        else:
            print("  r%02d acc=%.4f loss=%.4f edges=%d"
                  % (rnd, acc, e_local, sum(sparse.add_counts())), flush=True)
        hist.append(rec)

    survive = {}
    if cond in ("A", "C") and added_log:
        for r_ in range(len(added_log)):
            keep = sum(1 for (l, j, i) in added_log[r_]
                       if bool(sparse.mask[l][j, i]))
            survive[r_] = {"added": len(added_log[r_]), "alive": keep}

    final = S.accuracy(pc, test_x, test_y)
    final_budget = S.edge_budget(
        [m.bool().cpu().numpy() for m in sparse.mask])
    r20 = hist[rounds - 1]["acc"] if rounds else None
    rec = {
        "cond": cond,
        "seed": seed,
        "recipe": {
            "loss": "cross_entropy",
            "activation": "GELU",
            "w_lr": W_LR_CE,
            "e_lr": S.E_LR,
            "iters": S.ITERS,
            "batch": S.BATCH,
            "epochs_per_round": n_ep,
        },
        "rounds": rounds,
        "epochs": rounds * n_ep,
        "r20": r20,
        "hist": hist,
        "epoch_losses": epoch_log,
        "final_acc": final,
        "reached_target_at": None,
        "target": None,
        "mask_budget": budget,
        "final_budget": final_budget,
        "survival": survive,
        "seconds": time.time() - t_start,
        "widths": [S.N_IN, S.N_W, S.N_W, S.N_W, S.N_OUT],
    }
    os.makedirs(out_dir, exist_ok=True)
    if cond == "null":
        path = os.path.join(out_dir, "null_A_budget_seed%d.json" % seed)
    else:
        path = os.path.join(out_dir, "%s_seed%d.json" % (cond, seed))
    with open(path, "w", encoding="utf-8") as fh:
        json.dump(rec, fh)
    print("r20=%.4f  final=%.4f  edges=%d  %.0fs  wrote %s"
          % (r20 if r20 is not None else float("nan"), final,
             final_budget["total"], rec["seconds"], path), flush=True)
    return rec


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--cond", nargs="+", default=["A", "B", "C", "null", "D"])
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    ap.add_argument("--rounds", type=int, default=S.ROUNDS)
    ap.add_argument("--epochs-per-round", type=int, default=S.EPOCHS_PER_ROUND)
    ap.add_argument("--out", default=RESULTS)
    args = ap.parse_args()

    print("device=%s  results=%s" % (S.DEVICE, args.out), flush=True)
    data = S.load_data()
    for seed in args.seeds:
        for cond in args.cond:
            run_cond(cond, seed, args.rounds, data, args.out,
                     args.epochs_per_round)


if __name__ == "__main__":
    main()
