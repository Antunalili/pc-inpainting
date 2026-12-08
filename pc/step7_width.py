"""Cycle 2 / step 7: does the hidden width stop by itself?

Pre-registered protocol (no threshold tuning, no test-set decisions):

    net: 20 -> K -> 1 plus a direct linear skip 20 -> 1, so K=0 is the
         "direct connection only" baseline (a plain linear model).
    PC inference T=200, ilr=0.02; Adam 1e-2 on the PC energy gradients.
    split: train 16000 / val 4000 / test 5000 (disjoint seeds).
    grow:  val loss relative improvement over the last 200 steps < 0.2%
           -> add 1 unit, train 200 steps, delta = A - B, keep if >= 0.002
    sleep: every 500 steps, U_flux = mean(|h_i|) * |w_out_i|, sleep the
           smallest (K > 3), train 100 steps, revive if dR2 < -0.01.
    K_max=40, K_min=1, stop at 5000 steps or 1000 steps without an action.

test R^2 is recorded every 100 steps but never used for a decision.
"""

from __future__ import annotations

import argparse
import copy
import csv
import json
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

import reg_pc_sweep as R

SIGMA = 0.2
DIN = 20
K_MAX = 40
K_MIN = 1
T_INFER = 200
ILR = 0.02
LR = 1e-2
BS = 128
MAX_STEPS = 5000
GROW_WINDOW = 200
GROW_REL = 2e-3
GROW_DELTA = 2e-3
SLEEP_EVERY = 500
SLEEP_STEPS = 100
SLEEP_REVIVE = -0.01
STALL_STEPS = 1000
N_TRAIN, N_VAL, N_TEST = 16000, 4000, 5000

OUT = R.OUT
OUT.mkdir(parents=True, exist_ok=True)


def log(msg=""):
    print(msg, flush=True)


# --------------------------------------------------------------------------
# data
# --------------------------------------------------------------------------
def build_split(seed):
    R.SIGMA = SIGMA
    xtr_raw, ytr_raw = R.make_data(N_TRAIN, seed)
    xva_raw, yva_raw = R.make_data(N_VAL, seed + 1)
    xte_raw, yte_raw = R.make_data(N_TEST, seed + 2)
    mu = xtr_raw.mean(0, keepdims=True)
    sd = xtr_raw.std(0, keepdims=True)
    sd[sd < 1e-8] = 1.0
    ym = float(ytr_raw.mean())
    ys = float(ytr_raw.std()) or 1.0

    def tfx(a):
        return ((a - mu) / sd).astype(np.float32)

    def tfy(a):
        return ((a - ym) / ys).astype(np.float32)

    yte = tfy(yte_raw)
    bte = R.bayes_r2(xte_raw, yte.astype(np.float64), ym, ys)
    return dict(
        xtr=torch.from_numpy(tfx(xtr_raw)),
        ytr=torch.from_numpy(tfy(ytr_raw)),
        xva=torch.from_numpy(tfx(xva_raw)),
        yva=torch.from_numpy(tfy(yva_raw)),
        xte=torch.from_numpy(tfx(xte_raw)),
        yte=torch.from_numpy(yte),
        bayes=bte,
    )


# --------------------------------------------------------------------------
# network: 20 -> K -> 1 with a direct linear skip
# --------------------------------------------------------------------------
class Net:
    def __init__(self, k, seed):
        g = torch.Generator().manual_seed(seed + 7000)
        self.W1 = torch.randn(k, DIN, generator=g) * (2.0 / DIN) ** 0.5
        self.b1 = torch.zeros(k)
        self.W2 = torch.randn(1, k, generator=g) * ((2.0 / k) ** 0.5 if k else 0.0)
        self.b2 = torch.zeros(1)
        self.ws = torch.randn(DIN, 1, generator=g) * (2.0 / DIN) ** 0.5
        self.bs = torch.zeros(1)
        self.k = k
        self.mask = torch.ones(k, dtype=torch.bool)

    def params(self):
        return dict(W1=self.W1, b1=self.b1, W2=self.W2, b2=self.b2,
                    ws=self.ws, bs=self.bs)

    def forward(self, x):
        h = F.relu(x @ self.W1.T + self.b1)
        return h @ self.W2.T + self.b2 + x @ self.ws + self.bs

    def infer(self, x, y, T=T_INFER, ilr=ILR):
        # y: (n, 1) target, clamped at the top layer.
        z1 = x @ self.W1.T + self.b1
        h = F.relu(z1)
        for _ in range(T):
            z1 = x @ self.W1.T + self.b1
            z2 = h @ self.W2.T + self.b2 + x @ self.ws + self.bs
            e1 = h - F.relu(z1)
            e2 = y - z2
            h = h - 2.0 * ilr * (e1 - e2 @ self.W2)
        z1 = x @ self.W1.T + self.b1
        z2 = h @ self.W2.T + self.b2 + x @ self.ws + self.bs
        e1 = h - F.relu(z1)
        e2 = y - z2
        return h, z1, e1, e2

    def grads(self, x, y):
        # Gradients of the PC energy w.r.t. weights (ascent direction,
        # identical to reg_four_signals.pc_grads).
        h, z1, e1, e2 = self.infer(x, y)
        d1 = e1 * (z1 > 0).float()
        n = x.shape[0]
        return dict(
            W1=2.0 * (d1.T @ x) / n,
            b1=2.0 * d1.mean(0),
            W2=2.0 * (e2.T @ h) / n,
            b2=2.0 * e2.mean(0),
            ws=2.0 * (x.T @ e2) / n,
            bs=2.0 * e2.mean(0),
        )

    def grow(self, gen):
        kk = self.k + 1
        w1 = torch.randn(1, DIN, generator=gen) * (2.0 / DIN) ** 0.5
        w2 = torch.randn(1, 1, generator=gen) * (2.0 / kk) ** 0.5
        self.W1 = torch.cat([self.W1, w1], 0)
        self.b1 = torch.cat([self.b1, torch.zeros(1)], 0)
        self.W2 = torch.cat([self.W2, w2], 1)
        self.mask = torch.cat([self.mask, torch.ones(1, dtype=torch.bool)])
        self.k = kk


class Adam:
    def __init__(self, lr):
        self.lr = lr
        self.m = {}
        self.v = {}
        self.t = 0

    def step(self, params, grads, frozen=None):
        self.t += 1
        b1, b2, eps = 0.9, 0.999, 1e-8
        for name, p in params.items():
            g = grads[name]
            m = self.m.get(name)
            if m is None or m.shape != p.shape:
                m = torch.zeros_like(p)
                v = torch.zeros_like(p)
            else:
                v = self.v[name]
            m.mul_(b1).add_(g, alpha=1.0 - b1)
            v.mul_(b2).addcmul_(g, g, value=1.0 - b2)
            fr = frozen.get(name) if frozen else None
            if fr is not None:
                m[:, fr] = 0.0
                v[:, fr] = 0.0
            upd = (m / (1.0 - b1 ** self.t)) / (
                (v / (1.0 - b2 ** self.t)).sqrt() + eps)
            if fr is not None:
                upd[:, fr] = 0.0
            p.add_(upd, alpha=self.lr)
            self.m[name] = m
            self.v[name] = v


@torch.no_grad()
def mse_loss(net, x, y):
    return float(F.mse_loss(net.forward(x), y.view(-1, 1)))


@torch.no_grad()
def r2(net, x, y):
    return float(R.r2_torch(net.forward(x), y.view(-1)))


# --------------------------------------------------------------------------
# one run
# --------------------------------------------------------------------------
def run(mode, seed, steps, fixed_k=0, tag=""):
    split = build_split(seed)
    xt, yt = split["xtr"], split["ytr"]
    xv, yv = split["xva"], split["yva"]
    xe, ye = split["xte"], split["yte"]

    torch.manual_seed(seed)
    net = Net(0 if mode != "control" else fixed_k, seed)
    opt = Adam(LR)
    gen = torch.Generator().manual_seed(seed + 1000)
    grow_gen = torch.Generator().manual_seed(seed + 2000)

    step = 0
    val_hist = [mse_loss(net, xv, yv)]
    rows = []
    actions = []
    last_action = 0
    next_growth = GROW_WINDOW
    next_sleep = SLEEP_EVERY
    capacity_enough = False
    sleep_stopped = False
    revivals = 0
    un_sleepable = set()
    stop = "steps"
    t0 = time.time()

    def train_one():
        idx = torch.randint(0, xt.shape[0], (BS,), generator=gen)
        xb, yb = xt[idx], yt[idx].view(-1, 1)
        opt.step(net.params(), net.grads(xb, yb),
                 frozen={"W2": ~net.mask})

    def log_row(action=""):
        if net.k > 0:
            nk = int(net.mask.sum())
            kd = net.k - nk
        else:
            nk, kd = 0, 0
        with torch.no_grad():
            h, z1, e1, e2 = net.infer(xv[:1000], yv[:1000].view(-1, 1))
            ne1 = float(e1.norm(dim=1).mean())
            ne2 = float(e2.norm(dim=1).mean())
        rows.append(dict(
            step=step,
            train_loss=mse_loss(net, xt, yt),
            val_r2=r2(net, xv, yv),
            test_r2=r2(net, xe, ye),
            k_active=nk,
            k_dormant=kd,
            e1=ne1,
            e2=ne2,
            action=action,
        ))
        log("step %4d  train %.5f  valR2 %+.4f  testR2 %+.4f  K %d+%d  "
            "|e1| %.4f |e2| %.4f  %s"
            % (step, rows[-1]["train_loss"], rows[-1]["val_r2"],
               rows[-1]["test_r2"], nk, kd, ne1, ne2, action))

    def advance(n):
        nonlocal step
        for _ in range(n):
            train_one()
            step += 1
            val_hist.append(mse_loss(net, xv, yv))
            if step % 100 == 0:
                log_row()

    def snapshot():
        return dict(
            W1=net.W1.clone(), b1=net.b1.clone(), W2=net.W2.clone(),
            b2=net.b2.clone(), ws=net.ws.clone(), bs=net.bs.clone(),
            mask=net.mask.clone(), k=net.k,
            m=copy.deepcopy(opt.m), v=copy.deepcopy(opt.v), t=opt.t,
        )

    def restore(s):
        net.W1, net.b1 = s["W1"].clone(), s["b1"].clone()
        net.W2, net.b2 = s["W2"].clone(), s["b2"].clone()
        net.ws, net.bs = s["ws"].clone(), s["bs"].clone()
        net.mask, net.k = s["mask"].clone(), s["k"]
        opt.m = copy.deepcopy(s["m"])
        opt.v = copy.deepcopy(s["v"])
        opt.t = s["t"]

    def do_growth(B):
        nonlocal capacity_enough, next_growth, last_action
        snap = snapshot()
        net.grow(grow_gen)
        before = val_hist[-1]
        advance(GROW_WINDOW)
        A = before - val_hist[-1]
        delta = A - B
        kept = delta >= GROW_DELTA
        if kept:
            act = "grow keep"
        else:
            restore(snap)
            capacity_enough = True
            act = "grow undo"
        actions.append(dict(kind="grow", step=step, k_total=net.k,
                            band_before=B, a_after=A, delta=delta,
                            kept=kept))
        log("  >> %s  K=%d  B=%.5f A=%.5f delta=%+.5f"
            % (act, net.k, B, A, delta))
        next_growth = step + GROW_WINDOW
        last_action = step

    def do_sleep():
        nonlocal revivals, sleep_stopped, last_action
        nk = int(net.mask.sum())
        with torch.no_grad():
            h = F.relu(xt[:2048] @ net.W1.T + net.b1)
            mean_abs = h.abs().mean(0)
        flux = mean_abs * net.W2[0].abs()
        cand = [i for i in range(net.k)
                if net.mask[i] and i not in un_sleepable]
        if not cand:
            return
        i = min(cand, key=lambda j: float(flux[j]))
        snap = snapshot()
        r2_before = r2(net, xv, yv)
        net.mask[i] = False
        net.W2[0, i] = 0.0
        advance(SLEEP_STEPS)
        d = r2(net, xv, yv) - r2_before
        if d < SLEEP_REVIVE:
            restore(snap)
            un_sleepable.add(i)
            revivals += 1
            act = "sleep revive"
            if revivals >= 2:
                sleep_stopped = True
        else:
            revivals = 0
            act = "sleep keep"
        actions.append(dict(kind="sleep", step=step, unit=i,
                            d_r2=d, kept=(act == "sleep keep")))
        log("  >> %s  unit=%d  dR2=%+.4f  K=%d"
            % (act, i, d, int(net.mask.sum())))
        last_action = step

    if mode == "control":
        while step < steps:
            advance(1)
        stop = "steps"
    else:
        while step < steps:
            if net.k >= K_MAX:
                stop = "hit K_max"
                break
            if step - last_action >= STALL_STEPS:
                stop = "stalled 1000 steps"
                break
            if step >= next_sleep:
                if int(net.mask.sum()) > 3 and not sleep_stopped:
                    do_sleep()
                next_sleep += SLEEP_EVERY
                continue
            advance(1)
            if (not capacity_enough and net.k < K_MAX
                    and step >= GROW_WINDOW and step >= next_growth):
                B = val_hist[step - GROW_WINDOW] - val_hist[step]
                rel = B / max(val_hist[step - GROW_WINDOW], 1e-12)
                if rel < GROW_REL:
                    do_growth(B)

    elapsed = time.time() - t0
    res = dict(
        mode=mode, seed=seed, steps_run=step, stop_reason=stop,
        fixed_k=(fixed_k if mode == "control" else None),
        final_k=net.k, final_k_active=int(net.mask.sum()),
        final_val_r2=r2(net, xv, yv), final_test_r2=r2(net, xe, ye),
        bayes=split["bayes"], elapsed_s=elapsed,
        n_grow=sum(1 for a in actions if a["kind"] == "grow"),
        n_grow_kept=sum(1 for a in actions
                        if a["kind"] == "grow" and a["kept"]),
        n_sleep=sum(1 for a in actions if a["kind"] == "sleep"),
        n_revive=sum(1 for a in actions
                     if a["kind"] == "sleep" and not a["kept"]),
        actions=actions,
    )
    res["tag"] = tag
    return res, rows, split["bayes"], net, actions


def write_csv(path, rows):
    if not rows:
        return
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        for row in rows:
            w.writerow({k: ("%.10g" % v if isinstance(v, float) else v)
                        for k, v in row.items()})


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", default="adaptive",
                    choices=["adaptive", "control", "pilot"])
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--steps", type=int, default=MAX_STEPS)
    ap.add_argument("--k", type=int, default=0)
    ap.add_argument("--tag", default="")
    args = ap.parse_args()
    torch.set_num_threads(8)

    steps = args.steps
    mode = args.mode
    if mode == "pilot":
        steps = min(steps, 300)
    tag = args.tag or ("%s_s%d" % (mode if mode != "control" else "k%d" % args.k,
                                   args.seed))
    log("=== step7 %s seed=%d steps=%d sigma=%.2f ==="
        % (mode, args.seed, steps, SIGMA))

    res, rows, bayes, net, actions = run(mode, args.seed, steps,
                                         fixed_k=args.k, tag=tag)
    log("Bayes test R^2 = %.4f" % bayes)
    log("RESULT  %s" % json.dumps({k: v for k, v in res.items()
                                   if k != "actions"}, ensure_ascii=False))

    csv_path = OUT / ("step7_%s.csv" % tag)
    json_path = OUT / ("step7_%s.json" % tag)
    write_csv(csv_path, rows)
    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(res, f, indent=2)
    log("saved -> %s" % csv_path)
    log("saved -> %s" % json_path)

    if mode == "pilot":
        log("")
        log("PILOT CHECKS")
        log("  1) growth triggered >= 1 : %s  (n=%d)"
            % (res["n_grow"] >= 1, res["n_grow"]))
        deltas = [a["delta"] for a in actions if a["kind"] == "grow"]
        ok2 = bool(deltas) and all(np.isfinite(d) and abs(d) > 0 for d in deltas)
        log("  2) delta finite & non-zero : %s  %s"
            % (ok2, ["%+.5f" % d for d in deltas]))
        log("  3) 300-step wall time      : %.1f s" % res["elapsed_s"])
        grown = [a for a in actions if a["kind"] == "grow"]
        if grown:
            gstep = grown[0]["step"]
            seg = [r for r in rows if gstep - 100 <= r["step"] <= gstep + 200]
            ok4 = all(np.isfinite(r["e1"]) and np.isfinite(r["e2"]) for r in seg)
            log("  4) PC settles after 1st growth : energies finite=%s; "
                "valR2 %s"
                % (ok4, ["%.4f" % r["val_r2"] for r in seg]))
        else:
            log("  4) PC settles after 1st growth : n/a (no growth)")


if __name__ == "__main__":
    main()
