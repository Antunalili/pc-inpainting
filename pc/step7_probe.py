"""Diagnostics for the K=1 net that step7 adaptive (seed 0) produced.

The adaptive run in step7_width.py does not persist weights, so this script
re-runs it deterministically (same seeds, same data split) and checks that
the final R^2 matches the saved step7_adaptive_s0.json before measuring
hidden-unit statistics.

Measures, per the requested saturation checklist:
    std(h), mean(|h|), mean(h), activation rate of relu(z1)
    std(w_in), mean(|w_in|), max(|w_in|)   (initialisation gives ~0.316)
    |w_out| per unit, and the test-R^2 cost of removing the unit

Run: .venv\Scripts\python.exe -u pc\step7_probe.py
"""

import json
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

import step7_width as W


def act_stats(net, x, y, name, xe=None, ye=None):
    with torch.no_grad():
        z1 = x @ net.W1.T + net.b1
        h = F.relu(z1)
        h_inf, _, _, _ = net.infer(x, y.view(-1, 1))
        val_r2 = float(W.R.r2_torch(net.forward(x), y.view(-1)))
    zn = z1.double().numpy()
    hn = h.double().numpy()
    hin = h_inf.double().numpy()
    w1 = net.W1.double().numpy()
    w2 = net.W2[0].double().numpy()

    d = dict(
        name=name, k=net.k, val_r2=val_r2,
        h_std_global=float(hn.std()),
        h_mean_abs=float(np.abs(hn).mean()),
        h_mean=float(hn.mean()),
        act_rate=float((zn > 0).mean()),
        z1_std=float(zn.std()),
        h_relaxed_std=float(hin.std()),
        h_relaxed_minus_ff_maxabs=float(np.abs(hin - hn).max()),
        w_in_std=float(w1.std()) if net.k else 0.0,
        w_in_abs_mean=float(np.abs(w1).mean()) if net.k else 0.0,
        w_in_abs_max=float(np.abs(w1).max()) if net.k else 0.0,
        w_skip_std=float(net.ws.double().std()),
        w_skip_abs_mean=float(net.ws.double().abs().mean()),
        w_out=[float(v) for v in w2],
        per_unit=[],
    )

    if xe is not None:
        with torch.no_grad():
            base = float(W.R.r2_torch(net.forward(xe), ye.view(-1)))
            d["test_r2"] = base
            if net.k:
                keep = net.W2.clone()
                drops = []
                for i in range(net.k):
                    net.W2 = keep.clone()
                    net.W2[0, i] = 0.0
                    drops.append(base - float(W.R.r2_torch(net.forward(xe), ye.view(-1))))
                net.W2 = keep
                d["delta_test_r2_removed"] = drops
                d["delta_test_r2_removed_sum"] = float(np.sum(drops))

    for i in range(net.k):
        d["per_unit"].append(dict(
            i=i,
            h_std=float(hn[:, i].std()),
            h_mean=float(hn[:, i].mean()),
            h_mean_abs=float(np.abs(hn[:, i]).mean()),
            act_rate=float((zn[:, i] > 0).mean()),
            w_in_std=float(w1[i].std()),
            w_in_norm=float(np.linalg.norm(w1[i])),
            w_out=float(w2[i]),
        ))
    return d


def show(d):
    print("")
    print("--- %s ---" % d["name"])
    print("  K=%d   val R2=%+.4f   test R2=%s"
          % (d["k"], d["val_r2"],
             ("%+.4f" % d["test_r2"]) if "test_r2" in d else "n/a"))
    print("  hidden activation over validation set:")
    print("    std(h)          = %.6f      %s"
          % (d["h_std_global"],
             "SATURATED (<0.01)" if d["h_std_global"] < 0.01 else "ok"))
    print("    mean(|h|)       = %.6f" % d["h_mean_abs"])
    print("    mean(h)         = %+.6f     %s"
          % (d["h_mean"],
             "BIASED (>0.9)" if abs(d["h_mean"]) > 0.9 else "ok"))
    print("    relu act rate   = %.4f      (fraction of samples with z1>0)"
          % d["act_rate"])
    print("    std(z1)         = %.6f" % d["z1_std"])
    print("    PC-relaxed std(h) = %.6f   max|h_relaxed - h_ff| = %.6f"
          % (d["h_relaxed_std"], d["h_relaxed_minus_ff_maxabs"]))
    print("  input weights:")
    print("    std(w_in)       = %.6f   mean(|w_in|)=%.6f   max(|w_in|)=%.6f"
          % (d["w_in_std"], d["w_in_abs_mean"], d["w_in_abs_max"]))
    print("    (init scale sqrt(2/20) = %.6f)" % (2.0 / 20.0) ** 0.5)
    print("  skip weights std = %.6f" % d["w_skip_std"])
    if d["k"]:
        print("  output weights  : %s" % "  ".join("%+.4f" % v for v in d["w_out"]))
        print("  |w_out|         : %s" % "  ".join("%.4f" % abs(v) for v in d["w_out"]))
    if "delta_test_r2_removed" in d:
        print("  test R2 drop when removing each unit: %s  (sum %+.4f)"
              % ("  ".join("%+.4f" % v for v in d["delta_test_r2_removed"]),
                 d["delta_test_r2_removed_sum"]))
    for u in d["per_unit"]:
        print("    unit %d: std(h)=%.5f mean(h)=%+.5f mean|h|=%.5f act=%.3f"
              " std(w_in)=%.4f |w_in|=%.3f w_out=%+.4f"
              % (u["i"], u["h_std"], u["h_mean"], u["h_mean_abs"],
                 u["act_rate"], u["w_in_std"], u["w_in_norm"], u["w_out"]))


def main():
    torch.set_num_threads(8)
    out = W.OUT

    # 1) reproduce the adaptive run exactly
    print("=== reproducing adaptive seed=0 steps=8000 (deterministic) ===")
    res, rows, bayes, net, actions = W.run("adaptive", 0, 8000, tag="probe")
    saved = json.load(open(out / "step7_adaptive_s0.json", encoding="utf-8"))
    print("  reproduced: steps=%d stop=%s K=%d valR2=%+.6f testR2=%+.6f"
          % (res["steps_run"], res["stop_reason"], res["final_k"],
             res["final_val_r2"], res["final_test_r2"]))
    print("  saved     : steps=%d stop=%s K=%d valR2=%+.6f testR2=%+.6f"
          % (saved["steps_run"], saved["stop_reason"], saved["final_k"],
             saved["final_val_r2"], saved["final_test_r2"]))
    same = (abs(res["final_val_r2"] - saved["final_val_r2"]) < 1e-9
            and abs(res["final_test_r2"] - saved["final_test_r2"]) < 1e-9
            and res["steps_run"] == saved["steps_run"])
    print("  MATCH: %s" % same)
    print("  actions: %s" % json.dumps(actions, ensure_ascii=False))

    split = W.build_split(0)
    xv, yv = split["xva"], split["yva"]
    xe, ye = split["xte"], split["yte"]

    # 2) the K=1 net that the adaptive run ended on
    d_k1 = act_stats(net, xv, yv, "adaptive seed0, final net (K=1)", xe, ye)
    show(d_k1)

    # 3) reference nets from the same code path
    print("")
    print("=== reference nets, same split / same optimiser ===")
    refs = []
    for k in (1, 20):
        torch.manual_seed(0)
        n = W.Net(k, 0)
        opt = W.Adam(W.LR)
        gen = torch.Generator().manual_seed(0 + 1000)
        steps = 3000 if k == 20 else 8000
        for _ in range(steps):
            idx = torch.randint(0, split["xtr"].shape[0], (W.BS,), generator=gen)
            opt.step(n.params(),
                     n.grads(split["xtr"][idx], split["ytr"][idx].view(-1, 1)))
        d = act_stats(n, xv, yv, "control K=%d from init, %d steps" % (k, steps), xe, ye)
        show(d)
        refs.append(d)

    # 4) verdict
    print("")
    print("=== saturation checklist applied to the K=1 adaptive net ===")
    print("  std(h) < 0.01          : %-5s  (%.6f)"
          % (d_k1["h_std_global"] < 0.01, d_k1["h_std_global"]))
    print("  |mean(h)| > 0.9        : %-5s  (%.6f)"
          % (abs(d_k1["h_mean"]) > 0.9, d_k1["h_mean"]))
    print("  std(w_in) >= O(1)      : %-5s  (%.6f)"
          % (d_k1["w_in_std"] >= 1.0, d_k1["w_in_std"]))

    blob = dict(adaptive_k1=d_k1,
                refs=dict(("k%d" % d["k"], d) for d in refs),
                reproduced_match=same)
    with open(out / "step7_probe.json", "w", encoding="utf-8") as f:
        json.dump(blob, f, indent=2)
    print("")
    print("saved -> %s" % (out / "step7_probe.json"))


if __name__ == "__main__":
    main()
