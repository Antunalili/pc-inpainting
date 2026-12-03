"""
Minimal feasibility check for the "active forgetting" idea.

Scenario:
  Task A: 10-class synthetic clusters (basis rows 0..9)
  Task B: 10-class synthetic clusters (basis rows 10..19)
  Same MLP backbone, same head. Task B fine-tunes on top of Task A.

Groups (ablation):
  baseline : no forgetting, plain fine-tune
  zero     : zero out inactive neurons' incoming/outgoing weights
  noise    : add gaussian noise to inactive neurons' weights
  decay    : multiply inactive neurons' weights by (1 - alpha)

Reported metrics:
  - JS divergence between task-A and task-B activation profiles (trigger signal)
  - acc on A after A, acc on A after B (forgetting amount)
  - B accuracy curve + epochs to reach 90%
  - fraction of neurons touched
"""

import copy
import time
import torch
import torch.nn as nn
import torch.nn.functional as F

DEVICE = "cpu"
torch.set_num_threads(4)

DIM = 128
N_CLASSES = 10
HIDDEN = (32, 32)
KWTA = 6            # active units kept per hidden layer per sample
NOISE = 0.35
N_TRAIN = 2000
N_TEST = 1000

EPOCHS_A = 18
EPOCHS_B = 12
LR = 1e-3
BS = 128

TAU = 0.10          # drift trigger threshold
BETA = 0.28         # activation-rate ceiling for a dormant candidate
BUDGET = 0.40       # max fraction of units touched per layer
SIGMA = 0.05        # noise scale
ALPHA = 0.6         # decay factor

TASK_B_OFFSET = N_CLASSES


# ---------------------------------------------------------------- data

def build_base(seed=0):
    g = torch.Generator().manual_seed(seed)
    return torch.linalg.qr(torch.randn(DIM, DIM, generator=g))[0]


def build_task(base, offset, seed, n_train, n_test):
    g = torch.Generator().manual_seed(seed)
    centers = base[offset:offset + N_CLASSES] * 2.0

    def sample(n):
        y = torch.randint(0, N_CLASSES, (n,), generator=g)
        x = centers[y] + NOISE * torch.randn(n, DIM, generator=g)
        return x, y

    return sample(n_train), sample(n_test)


# ---------------------------------------------------------------- model

class MLP(nn.Module):
    def __init__(self):
        super().__init__()
        self.fc1 = nn.Linear(DIM, HIDDEN[0])
        self.fc2 = nn.Linear(HIDDEN[0], HIDDEN[1])
        self.fc3 = nn.Linear(HIDDEN[1], N_CLASSES)

    def forward(self, x, record=False):
        a1 = self._kwta(F.relu(self.fc1(x)))
        a2 = self._kwta(F.relu(self.fc2(a1)))
        out = self.fc3(a2)
        if record:
            return out, [a1, a2]
        return out

    @staticmethod
    def _kwta(a, k=KWTA):
        """Keep only the k largest activations per sample; zero the rest."""
        if a.size(1) <= k:
            return a
        thr = a.topk(k, dim=1).values[:, -1:]
        return a * (a >= thr).float()


class ActivationStats:
    """EMA of per-neuron activation rate, used as the 'activation profile'."""

    def __init__(self, momentum=0.9):
        self.ema = [torch.zeros(HIDDEN[0]), torch.zeros(HIDDEN[1])]
        self.ready = [False, False]
        self.momentum = momentum

    def update(self, acts):
        for i, a in enumerate(acts):
            rate = (a > 0).float().mean(0)
            if not self.ready[i]:
                self.ema[i] = rate
                self.ready[i] = True
            else:
                self.ema[i] = self.momentum * self.ema[i] + (1 - self.momentum) * rate


# ---------------------------------------------------------------- helpers

@torch.no_grad()
def accuracy(model, x, y):
    model.eval()
    return (model(x).argmax(1) == y).float().mean().item()


@torch.no_grad()
def profile_rates(model, x, n_batches=24):
    """Evaluate-time activation rate per neuron on a new distribution."""
    model.eval()
    acc = [torch.zeros(HIDDEN[0]), torch.zeros(HIDDEN[1])]
    count = 0
    for i in range(0, x.size(0), BS):
        _, acts = model(x[i:i + BS], record=True)
        for j, a in enumerate(acts):
            acc[j] += (a > 0).float().mean(0)
        count += 1
        if count >= n_batches:
            break
    return [a / count for a in acc]


def profile_distance(old_rates, new_rates):
    """Per-neuron activation-profile drift: cosine distance + mean abs change.

    JS over the rate distribution was misleading: both tasks spread activation
    across the same neurons, so the distribution shape barely moves while the
    individual neurons flip. Compare the per-neuron vectors directly instead.
    """
    cos = 1 - F.cosine_similarity(old_rates.unsqueeze(0),
                                  new_rates.unsqueeze(0)).item()
    l1 = (old_rates - new_rates).abs().mean().item()
    # l1 is much more sensitive than cosine here; scale it into a usable range
    return cos, l1, cos + 5 * l1


def train(model, x, y, epochs, stats=None, record_curve=None, eval_sets=None):
    opt = torch.optim.Adam(model.parameters(), lr=LR)
    n = x.size(0)
    for ep in range(epochs):
        model.train()
        perm = torch.randperm(n)
        for i in range(0, n, BS):
            idx = perm[i:i + BS]
            opt.zero_grad()
            loss = F.cross_entropy(model(x[idx]), y[idx])
            loss.backward()
            opt.step()
            if stats is not None:
                with torch.no_grad():
                    _, acts = model(x[idx], record=True)
                stats.update(acts)
        if record_curve is not None and eval_sets is not None:
            record_curve.append(
                (ep + 1, accuracy(model, eval_sets[0][0], eval_sets[0][1]),
                 accuracy(model, eval_sets[1][0], eval_sets[1][1]))
            )


# ---------------------------------------------------------------- forgetting

@torch.no_grad()
def features(model, x):
    """Penultimate features (layer-2 activations) for transfer probing."""
    model.eval()
    a1 = model._kwta(F.relu(model.fc1(x)))
    a2 = model._kwta(F.relu(model.fc2(a1)))
    return a2


def transfer_probe(model, xc_tr, yc_tr, xc_te, yc_te, steps=200, lr=1e-2):
    """Freeze the backbone, fit a fresh linear head on task C.

    Higher held-out accuracy = backbone features are more reusable
    ("global feature fusion"), independent of raw capacity.
    """
    torch.manual_seed(1234)
    head = nn.Linear(HIDDEN[1], N_CLASSES).to(next(model.parameters()).device)
    opt = torch.optim.Adam(head.parameters(), lr=lr)
    for _ in range(steps):
        idx = torch.randint(0, xc_tr.size(0), (BS,))
        feats = features(model, xc_tr[idx]).detach()
        opt.zero_grad()
        F.cross_entropy(head(feats), yc_tr[idx]).backward()
        opt.step()
    with torch.no_grad():
        feats = features(model, xc_te)
        return (head(feats).argmax(1) == yc_te).float().mean().item()


def apply_forgetting(model, new_rates, mode, random_select=False, seed=0):
    """Touch units that are dormant under the new task, per `mode`.

    random_select=True touches the same NUMBER of units per layer but picks
    them at random instead of by dormancy. This is the critical control:
    if random_selection matches dormancy-based selection, the gain is just
    generic regularization, not "selective forgetting".
    """
    report = []
    gen = torch.Generator().manual_seed(seed)
    layers = [(model.fc1, model.fc2, 0), (model.fc2, model.fc3, 1)]
    with torch.no_grad():
        for l, (prev, nxt, idx) in enumerate(layers):
            rate = new_rates[idx]
            n_units = prev.out_features
            k = max(1, int(BUDGET * n_units))
            if random_select:
                cand = torch.randperm(n_units, generator=gen)[:k]
            else:
                cand = torch.argsort(rate)[:k]
                cand = cand[rate[cand] < BETA]
            for u in cand.tolist():
                if mode == "zero":
                    prev.weight[u].zero_()
                    prev.bias[u].zero_()
                    nxt.weight[:, u].zero_()
                elif mode == "noise":
                    prev.weight[u] += SIGMA * torch.randn_like(prev.weight[u])
                    nxt.weight[:, u] += SIGMA * torch.randn_like(nxt.weight[:, u])
                elif mode == "decay":
                    prev.weight[u] *= (1 - ALPHA)
                    nxt.weight[:, u] *= (1 - ALPHA)
            mean_rate = float(rate[cand].mean()) if len(cand) else -1.0
            report.append((l, len(cand), n_units, mean_rate))
    return report


# ---------------------------------------------------------------- main

def main():
    t0 = time.time()
    torch.manual_seed(0)

    base = build_base(0)
    (xa_tr, ya_tr), (xa_te, ya_te) = build_task(base, 0, 1, N_TRAIN, N_TEST)
    (xb_tr, yb_tr), (xb_te, yb_te) = build_task(base, TASK_B_OFFSET, 2, N_TRAIN, N_TEST)
    print(f"[data] task A train {tuple(xa_tr.shape)}, task B train {tuple(xb_tr.shape)}")

    model = MLP()
    stats_a = ActivationStats()
    print("[train] task A ...")
    train(model, xa_tr, ya_tr, EPOCHS_A, stats=stats_a)
    acc_a_after_a = accuracy(model, xa_te, ya_te)
    acc_b_untrained = accuracy(model, xb_te, yb_te)
    print(f"[task A] acc_A={acc_a_after_a:.4f}  acc_B(untrained)={acc_b_untrained:.4f}")

    new_rates = profile_rates(model, xb_tr)
    per_layer = [profile_distance(stats_a.ema[i], new_rates[i]) for i in range(2)]
    cos = sum(v[0] for v in per_layer) / len(per_layer)
    l1 = sum(v[1] for v in per_layer) / len(per_layer)
    drift = sum(v[2] for v in per_layer) / len(per_layer)
    triggered = drift > TAU
    print(f"[trigger] cos={cos:.4f}  l1={l1:.4f}  drift={drift:.4f}  "
          f"tau={TAU}  triggered={triggered}")
    dormant = [(new_rates[i] < BETA).sum().item() for i in range(2)]
    print(f"[dormant] units below beta per layer: {dormant}/{list(HIDDEN)}")

    results = {}
    for group in ["baseline", "zero", "noise", "decay"]:
        m = copy.deepcopy(model)
        rep = None
        if triggered and group != "baseline":
            rep = apply_forgetting(m, new_rates, group)

        stats_b = ActivationStats()
        curve = []
        train(m, xb_tr, yb_tr, EPOCHS_B, stats=stats_b, record_curve=curve,
              eval_sets=[(xb_te, yb_te), (xa_te, ya_te)])

        acc_b_curve = [c[1] for c in curve]
        acc_a_curve = [c[2] for c in curve]
        ep_to_90 = next((c[0] for c in curve if c[1] >= 0.90), None)

        results[group] = dict(
            acc_a_after_a=acc_a_after_a,
            acc_a_after_b=acc_a_curve[-1],
            forgetting=acc_a_after_a - acc_a_curve[-1],
            acc_b_final=acc_b_curve[-1],
            epochs_to_90=ep_to_90,
            b_curve=acc_b_curve,
            a_curve=acc_a_curve,
            touched=rep,
        )

    # ---- report
    print("\n================ RESULTS ================")
    print(f"triggered={triggered}  drift={drift:.4f}  (tau={TAU})")
    print(f"{'group':10s} {'B_final':>8s} {'ep2_90%':>8s} {'ep1_B':>7s} {'ep1_A':>7s} "
          f"{'A_after_B':>10s} {'forget':>7s} {'touched':>8s}")
    for g, r in results.items():
        touched = "0" if r["touched"] is None else ",".join(str(t[1]) for t in r["touched"])
        ep90 = "-" if r["epochs_to_90"] is None else str(r["epochs_to_90"])
        print(f"{g:10s} {r['acc_b_final']:8.4f} {ep90:>8s} {r['b_curve'][0]:7.4f} "
              f"{r['a_curve'][0]:7.4f} {r['acc_a_after_b']:10.4f} {r['forgetting']:7.4f} {touched:>8s}")

    print("\nB accuracy curve (per epoch):")
    for g, r in results.items():
        print(f"  {g:10s}", " ".join(f"{v:.3f}" for v in r["b_curve"]))
    print("A accuracy curve (per epoch, during B training):")
    for g, r in results.items():
        print(f"  {g:10s}", " ".join(f"{v:.3f}" for v in r["a_curve"]))

    print(f"\n[done] total {time.time() - t0:.1f}s")

    spread_b = max(r["acc_b_final"] for r in results.values()) - min(r["acc_b_final"] for r in results.values())
    spread_f = max(r["forgetting"] for r in results.values()) - min(r["forgetting"] for r in results.values())
    print(f"[signal] spread in B_final = {spread_b:.4f}   spread in forgetting = {spread_f:.4f}")
    print("[verdict] groups are distinguishable" if (spread_b > 0.01 or spread_f > 0.01)
          else "[verdict] NO measurable difference -> scenario too easy or trigger too weak")


if __name__ == "__main__":
    main()
