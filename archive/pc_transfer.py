"""
Key question:
  Does a predictive-coding (PC) network's converged representation
  transfer better to UNSEEN factor combinations than a backprop (BP)
  network trained to the same task and width?

Task (compositional, rule-based):
  factors a, b, c each in {0,1,2,3}
  label = (a + c) % 4         (b is a distractor)
  train on 12 of 16 (a,c) pairs, HOLD OUT 4 pairs
  held-out accuracy measures rule transfer, not memorization.

Models (identical width 12->32->32->4):
  BP : standard MLP, cross-entropy, Adam
  PC : predictive coding, local error x state updates, iterative inference

Extra probe:
  freeze penultimate features, train a fresh linear head on seen pairs,
  test on held-out pairs. This isolates representational transfer.
"""

import time
import statistics
import torch
import torch.nn as nn
import torch.nn.functional as F

torch.set_num_threads(4)

NF = 4
DIM = 3 * NF
NOISE = 0.05
N_CLASSES = 4
H1, H2 = 32, 32
N_TRAIN = 4000
N_TEST = 2000

HELD = [(0, 1), (1, 2), (2, 3), (3, 0)]
TRAIN_PAIRS = [(a, c) for a in range(NF) for c in range(NF) if (a, c) not in HELD]


def onehot(v, n=NF):
    t = torch.zeros(len(v), n)
    t[torch.arange(len(v)), v] = 1.0
    return t


def make_batch(pairs, n, g):
    idx = torch.randint(0, len(pairs), (n,), generator=g)
    pa = torch.tensor([pairs[i][0] for i in idx.tolist()])
    pc = torch.tensor([pairs[i][1] for i in idx.tolist()])
    pb = torch.randint(0, NF, (n,), generator=g)
    x = torch.cat([onehot(pa), onehot(pb), onehot(pc)], dim=1)
    x = x + NOISE * torch.randn(x.shape, generator=g)
    y = (pa + pc) % N_CLASSES
    return x, y


# ---------------------------------------------------------------- BP model

class BPMLP(nn.Module):
    def __init__(self):
        super().__init__()
        self.fc1 = nn.Linear(DIM, H1)
        self.fc2 = nn.Linear(H1, H2)
        self.fc3 = nn.Linear(H2, N_CLASSES)

    def feats(self, x):
        return F.relu(self.fc2(F.relu(self.fc1(x))))

    def forward(self, x):
        return self.fc3(self.feats(x))


def train_bp(seed, epochs=30, lr=1e-3, bs=128):
    torch.manual_seed(seed)
    g = torch.Generator().manual_seed(seed + 1000)
    model = BPMLP()
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    for _ in range(epochs):
        for _ in range(N_TRAIN // bs):
            x, y = make_batch(TRAIN_PAIRS, bs, g)
            opt.zero_grad()
            F.cross_entropy(model(x), y).backward()
            opt.step()
    return model


# ---------------------------------------------------------------- PC model

class PCNet:
    def __init__(self, seed):
        torch.manual_seed(seed)
        g = torch.Generator().manual_seed(seed + 7000)
        self.W1 = (torch.randn(H1, DIM, generator=g) * (2.0 / DIM) ** 0.5).requires_grad_(False)
        self.b1 = torch.zeros(H1); self.b1.requires_grad_(False)
        self.W2 = (torch.randn(H2, H1, generator=g) * (2.0 / H1) ** 0.5).requires_grad_(False)
        self.b2 = torch.zeros(H2); self.b2.requires_grad_(False)
        self.W3 = (torch.randn(N_CLASSES, H2, generator=g) * (2.0 / H2) ** 0.5).requires_grad_(False)
        self.b3 = torch.zeros(N_CLASSES); self.b3.requires_grad_(False)

    @staticmethod
    def relu_deriv(z):
        return (z > 0).float()

    def infer(self, x, y=None, T=24, lr=0.15):
        r0 = x
        r1 = F.relu(x @ self.W1.T + self.b1)
        r2 = F.relu(r1 @ self.W2.T + self.b2)
        r3 = r2 @ self.W3.T + self.b3
        for _ in range(T):
            z1 = r0 @ self.W1.T + self.b1
            z2 = r1 @ self.W2.T + self.b2
            e1 = r1 - F.relu(z1)
            e2 = r2 - F.relu(z2)
            if y is None:
                r3 = r2 @ self.W3.T + self.b3
            else:
                r3 = y
            e3 = r3 - (r2 @ self.W3.T + self.b3)
            g1 = e1 - (self.relu_deriv(z2) * e2) @ self.W2
            g2 = e2 - e3 @ self.W3
            r1 = r1 - 2 * lr * g1
            r2 = r2 - 2 * lr * g2
        z1 = r0 @ self.W1.T + self.b1
        z2 = r1 @ self.W2.T + self.b2
        e1 = r1 - F.relu(z1)
        e2 = r2 - F.relu(z2)
        if y is None:
            r3 = r2 @ self.W3.T + self.b3
        else:
            r3 = y
        e3 = r3 - (r2 @ self.W3.T + self.b3)
        return r1, r2, r3, (e1, e2, e3), (z1, z2)

    def learn(self, x, y, lr_w=0.02):
        r1, r2, r3, (e1, e2, e3), (z1, z2) = self.infer(x, y)
        d1 = (e1 * self.relu_deriv(z1))
        d2 = (e2 * self.relu_deriv(z2))
        self.W1 += lr_w * 2 * (d1.T @ x) / x.size(0)
        self.b1 += lr_w * 2 * d1.mean(0)
        self.W2 += lr_w * 2 * (d2.T @ r1) / x.size(0)
        self.b2 += lr_w * 2 * d2.mean(0)
        self.W3 += lr_w * 2 * (e3.T @ r2) / x.size(0)
        self.b3 += lr_w * 2 * e3.mean(0)

    def predict(self, x):
        _, _, r3, _, _ = self.infer(x, None)
        return r3

    def feats(self, x):
        _, r2, _, _, _ = self.infer(x, None)
        return r2


def train_pc(seed, epochs=30, bs=128):
    net = PCNet(seed)
    g = torch.Generator().manual_seed(seed + 1000)
    for _ in range(epochs):
        for _ in range(N_TRAIN // bs):
            x, y = make_batch(TRAIN_PAIRS, bs, g)
            net.learn(x, F.one_hot(y, N_CLASSES).float())
    return net


def linear_probe(feat_fn, seed):
    """Fit linear head on SEEN pairs, test on HELD-OUT pairs."""
    torch.manual_seed(seed + 9000)
    g = torch.Generator().manual_seed(seed + 1000)
    head = nn.Linear(H2, N_CLASSES)
    opt = torch.optim.Adam(head.parameters(), lr=1e-2)
    for _ in range(300):
        x, y = make_batch(TRAIN_PAIRS, 256, g)
        with torch.no_grad():
            f = feat_fn(x).detach()
        opt.zero_grad()
        F.cross_entropy(head(f), y).backward()
        opt.step()
    g2 = torch.Generator().manual_seed(seed + 6000)
    xh, yh = make_batch(HELD, 2000, g2)
    with torch.no_grad():
        with torch.no_grad():
            fh = feat_fn(xh)
        return (head(fh).argmax(1) == yh).float().mean().item()


def acc_on(predict_fn, pairs, seed):
    g = torch.Generator().manual_seed(seed + 6000)
    x, y = make_batch(pairs, N_TEST, g)
    with torch.no_grad():
        return (predict_fn(x).argmax(1) == y).float().mean().item()


# ---------------------------------------------------------------- main

def main():
    t0 = time.time()
    seeds = [0, 1, 2, 3, 4]
    res = {k: [] for k in ["bp_seen", "bp_held", "bp_probe",
                           "pc_seen", "pc_held", "pc_probe"]}

    for s in seeds:
        bp = train_bp(s)
        bp_seen = acc_on(bp, TRAIN_PAIRS, s)
        bp_held = acc_on(bp, HELD, s)
        bp_probe = linear_probe(bp.feats, s)

        pc = train_pc(s)
        pc_seen = acc_on(pc.predict, TRAIN_PAIRS, s)
        pc_held = acc_on(pc.predict, HELD, s)
        pc_probe = linear_probe(pc.feats, s)

        for k, v in [("bp_seen", bp_seen), ("bp_held", bp_held),
                     ("bp_probe", bp_probe), ("pc_seen", pc_seen),
                     ("pc_held", pc_held), ("pc_probe", pc_probe)]:
            res[k].append(v)
        print(f"seed {s}: BP held={bp_held:.3f} probe={bp_probe:.3f} | "
              f"PC held={pc_held:.3f} probe={pc_probe:.3f}  ({time.time()-t0:.0f}s)")

    print("\n================ AGGREGATE (mean +- std) ================")
    for k in res:
        print(f"{k:10s} {statistics.mean(res[k]):.3f} +- {statistics.pstdev(res[k]):.3f}")

    d_held = statistics.mean(res["pc_held"]) - statistics.mean(res["bp_held"])
    d_probe = statistics.mean(res["pc_probe"]) - statistics.mean(res["bp_probe"])
    print(f"\n[delta PC - BP] held-out acc = {d_held:+.3f} | probe = {d_probe:+.3f}")
    wins = sum(1 for i in range(len(seeds)) if res["pc_held"][i] > res["bp_held"][i])
    print(f"[consistency] PC > BP on held-out in {wins}/{len(seeds)} seeds")
    if d_probe > 0.02 and d_held > 0.02:
        print("[verdict] PC representation transfers BETTER -> hypothesis supported")
    elif d_probe < -0.02 or d_held < -0.02:
        print("[verdict] PC representation transfers WORSE -> hypothesis rejected")
    else:
        print("[verdict] no meaningful difference -> PC adds nothing on transfer")
    print(f"[done] {time.time()-t0:.1f}s")


if __name__ == "__main__":
    main()
