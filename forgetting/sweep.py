"""Multi-seed robustness check for the feasibility result.

Re-runs the A -> B pipeline across seeds to see whether the ablation
ordering (decay fastest / zero worst) is stable or just seed noise.
"""

import copy
import statistics
import torch

import feasibility as F

SEEDS = [0, 1, 2, 3, 4]
GROUPS = ["baseline", "zero", "noise", "decay", "rand_decay"]

TASK_C_OFFSET = 2 * F.N_CLASSES


def run_once(seed):
    torch.manual_seed(seed)

    base = F.build_base(seed)
    (xa_tr, ya_tr), (xa_te, ya_te) = F.build_task(base, 0, 100 + seed, F.N_TRAIN, F.N_TEST)
    (xb_tr, yb_tr), (xb_te, yb_te) = F.build_task(
        base, F.TASK_B_OFFSET, 200 + seed, F.N_TRAIN, F.N_TEST)
    (xc_tr, yc_tr), (xc_te, yc_te) = F.build_task(
        base, TASK_C_OFFSET, 300 + seed, F.N_TRAIN, F.N_TEST)

    model = F.MLP()
    F.train(model, xa_tr, ya_tr, F.EPOCHS_A)
    acc_a_after_a = F.accuracy(model, xa_te, ya_te)

    new_rates = F.profile_rates(model, xb_tr)

    row = {}
    for group in GROUPS:
        m = copy.deepcopy(model)
        touched = 0
        if group == "rand_decay":
            rep = F.apply_forgetting(m, new_rates, "decay",
                                     random_select=True, seed=seed)
            touched = sum(t[1] for t in rep)
        elif group != "baseline":
            rep = F.apply_forgetting(m, new_rates, group)
            touched = sum(t[1] for t in rep)

        curve = []
        F.train(m, xb_tr, yb_tr, F.EPOCHS_B, record_curve=curve,
                eval_sets=[(xb_te, yb_te), (xa_te, ya_te)])

        b_curve = [c[1] for c in curve]
        a_curve = [c[2] for c in curve]
        ep90 = next((c[0] for c in curve if c[1] >= 0.90), None)
        probe_c = F.transfer_probe(m, xc_tr, yc_tr, xc_te, yc_te)
        row[group] = dict(
            b_final=b_curve[-1],
            b_auc=sum(b_curve) / len(b_curve),
            ep90=ep90 if ep90 is not None else F.EPOCHS_B + 1,
            a_after_b=a_curve[-1],
            forgetting=acc_a_after_a - a_curve[-1],
            touched=touched,
            probe_c=probe_c,
        )
    return row, acc_a_after_a


def main():
    print(f"seeds = {SEEDS}")
    agg = {g: {"b_final": [], "b_auc": [], "ep90": [], "forget": [], "probe_c": []}
           for g in GROUPS}

    for s in SEEDS:
        row, a0 = run_once(s)
        line = [f"seed {s} (A0={a0:.3f})"]
        for g in GROUPS:
            r = row[g]
            agg[g]["b_final"].append(r["b_final"])
            agg[g]["b_auc"].append(r["b_auc"])
            agg[g]["ep90"].append(r["ep90"])
            agg[g]["forget"].append(r["forgetting"])
            agg[g]["probe_c"].append(r["probe_c"])
            line.append(f"{g}:{r['b_final']:.3f}/{r['ep90']}ep")
        print("  " + "  ".join(line))

    print("\n================ AGGREGATE (mean +- std) ================")
    print(f"{'group':10s} {'B_final':>16s} {'B_auc':>16s} {'ep_to_90':>16s} "
          f"{'forget':>16s} {'probe_C':>16s}")
    for g in GROUPS:
        vals = agg[g]
        m = lambda k: statistics.mean(vals[k])
        sd = lambda k: statistics.pstdev(vals[k])
        print(f"{g:10s} {m('b_final'):7.3f}+-{sd('b_final'):.3f}  "
              f"{m('b_auc'):7.3f}+-{sd('b_auc'):.3f}  "
              f"{m('ep90'):7.2f}+-{sd('ep90'):.2f}  "
              f"{m('forget'):7.3f}+-{sd('forget'):.3f}  "
              f"{m('probe_c'):7.3f}+-{sd('probe_c'):.3f}")

    base_f = statistics.mean(agg["baseline"]["b_final"])
    print("\n[delta vs baseline] B_final:")
    for g in GROUPS:
        d = statistics.mean(agg[g]["b_final"]) - base_f
        print(f"  {g:10s} {d:+.3f}")

    # consistency: does decay beat baseline on B_final in most seeds?
    wins = sum(1 for s in range(len(SEEDS))
               if agg["decay"]["b_final"][s] > agg["baseline"]["b_final"][s])
    print(f"\n[consistency] decay > baseline on B_final in {wins}/{len(SEEDS)} seeds")
    print("[feasible] effect is stable" if wins >= 4 else
          "[feasible] effect is NOT consistent -> needs stronger mechanism")

    # ---- the decisive control: selective (decay) vs random (rand_decay)
    d_sel = statistics.mean(agg["decay"]["b_final"])
    d_rnd = statistics.mean(agg["rand_decay"]["b_final"])
    p_sel = statistics.mean(agg["decay"]["probe_c"])
    p_rnd = statistics.mean(agg["rand_decay"]["probe_c"])
    p_base = statistics.mean(agg["baseline"]["probe_c"])
    print("\n[decisive control] selective vs random forgetting")
    print(f"  B_final : decay {d_sel:.3f} vs rand_decay {d_rnd:.3f} "
          f"(diff {d_sel - d_rnd:+.3f})")
    print(f"  probe_C : baseline {p_base:.3f} | decay {p_sel:.3f} | "
          f"rand_decay {p_rnd:.3f}")
    if d_sel - d_rnd > 0.01:
        print("  -> SELECTIVITY MATTERS: dormancy-based choice beats random.")
    else:
        print("  -> selectivity adds nothing: gain is generic regularization.")


if __name__ == "__main__":
    main()
