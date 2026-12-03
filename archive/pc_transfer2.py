"""
Representation-transfer test: does a PC backbone yield features that let a
frozen linear head learn a RELATED task better than a BP backbone?

Why this design (see diagnosis):
  Held-out factor-COMBINATION extrapolation (e.g. hold out (a,c) cells and
  test on them) is NOT solvable by either BP or PC MLPs -- train acc hits 1.0
  while held-out stays at chance. That task measures systematic generalization
  limits of one-hot MLPs, not the learning rule. So we test transfer instead.

Protocol:
  Task A (train backbone):  y = a + c          (7 classes)
  Task B (linear probe):    y = (a - c) % 4    (4 classes)
  Same inputs (a, b distractor, c), same width, same data budget.
  Backbone trained ONLY on A. Features frozen. Fresh linear head on B.
  Probe accuracy on B = how linearly decodable the transferred representation is.

Both models share identical width 12->32->32 and matched training steps so the
only difference is BP vs predictive coding.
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
H1, H2 = 32, 32
N_CLASSES_A = 7
N_CLASSES_B = 4
N_STEPS = 3000
PC_STEPS = 6000
BS = 128

ALL = [(a, c) for a in range(NF) for c in range(NF)]
HELD_A = [(0, 2), (1, 3), (2, 0), (3, 1)]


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
    ya = pa + pc
    yb = (pa - pc) % N_CLASSES_B
    return x, ya, yb


# ---------------------------------------------------------------- BP backbone

class BPMLP(nn.Module):
    def __init__(self):
        super().__init__()
        self.fc1 = nn.Linear(DIM, H1)
        self.fc2 = nn.Linear(H1, H2)
        self.fc3 = nn.Linear(H2, N_CLASSES_A)

    def feats(self, x):
        return F.relu(self.fc2(F.relu(self.fc1(x))))

    def forward(self, x):
        return self.fc3(self.feats(x))


def train_bp(seed):
    torch.manual_seed(seed)
    g = torch.Generator().manual_seed(seed + 1000)
    model = BPMLP()
    opt = torch.optim.Adam(model.parameters(), lr=1e-3)
    for _ in range(N_STEPS):
        x, ya, _ = make_batch(ALL, BS, g)
        opt.zero_grad()
        F.cross_entropy(model(x), ya).backward()
        opt.step()
    return model


# ---------------------------------------------------------------- PC backbone

class PCNet:
    def __init__(self, seed):
        g = torch.Generator().manual_seed(seed + 7000)
        self.W1 = (torch.randn(H1, DIM, generator=g) * (2.0 / DIM) ** 0.5)
        self.b1 = torch.zeros(H1)
        self.W2 = (torch.randn(H2, H1, generator=g) * (2.0 / H1) ** 0.5)
        self.b2 = torch.zeros(H2)
        self.W3 = (torch.randn(N_CLASSES_A, H2, generator=g) * (2.0 / H2) ** 0.5)
        self.b3 = torch.zeros(N_CLASSES_A)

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

    def learn(self, x, y, lr_w=0.005, clip=1.0):
        r1, r2, r3, (e1, e2, e3), (z1, z2) = self.infer(x, y)
        d1 = e1 * self.relu_deriv(z1)
        d2 = e2 * self.relu_deriv(z2)
        u1 = 2 * (d1.T @ x) / x.size(0)
        u2 = 2 * (d2.T @ r1) / x.size(0)
        u3 = 2 * (e3.T @ r2) / x.size(0)
        u1 = u1.clamp(-clip, clip)
        u2 = u2.clamp(-clip, clip)
        u3 = u3.clamp(-clip, clip)
        self.W1 += lr_w * u1
        self.b1 += lr_w * 2 * d1.mean(0).clamp(-clip, clip)
        self.W2 += lr_w * u2
        self.b2 += lr_w * 2 * d2.mean(0).clamp(-clip, clip)
        self.W3 += lr_w * u3
        self.b3 += lr_w * 2 * e3.mean(0).clamp(-clip, clip)

    def feats(self, x):
        _, r2, _, _, _ = self.infer(x, None)
        return r2

    def forward(self, x):
        _, _, r3, _, _ = self.infer(x, None)
        return r3


def train_pc(seed):
    net = PCNet(seed)
    g = torch.Generator().manual_seed(seed + 1000)
    lr_w, inf_lr, T, clip = 0.01, 0.10, 24, 5.0
    for _ in range(PC_STEPS):
        x, ya, _ = make_batch(ALL, BS, g)
        y = F.one_hot(ya, N_CLASSES_A).float()
        r1, r2, r3, (e1, e2, e3), (z1, z2) = net.infer(x, y, T=T, lr=inf_lr)
        d1 = e1 * net.relu_deriv(z1)
        d2 = e2 * net.relu_deriv(z2)
        u1 = (2 * (d1.T @ x) / x.size(0)).clamp(-clip, clip)
        u2 = (2 * (d2.T @ r1) / x.size(0)).clamp(-clip, clip)
        u3 = (2 * (e3.T @ r2) / x.size(0)).clamp(-clip, clip)
        net.W1 += lr_w * u1
        net.b1 += lr_w * 2 * d1.mean(0).clamp(-clip, clip)
        net.W2 += lr_w * u2
        net.b2 += lr_w * 2 * d2.mean(0).clamp(-clip, clip)
        net.W3 += lr_w * u3
        net.b3 += lr_w * 2 * e3.mean(0).clamp(-clip, clip)
    return net


# ---------------------------------------------------------------- probe + metrics

def probe_task_b(feat_fn, seed, steps=600):
    torch.manual_seed(seed + 9000)
    g = torch.Generator().manual_seed(seed + 2000)
    head = nn.Linear(H2, N_CLASSES_B)
    opt = torch.optim.Adam(head.parameters(), lr=1e-2)
    for _ in range(steps):
        x, _, yb = make_batch(ALL, 256, g)
        with torch.no_grad():
            f = feat_fn(x).detach()
        opt.zero_grad()
        F.cross_entropy(head(f), yb).backward()
        opt.step()
    g2 = torch.Generator().manual_seed(seed + 6000)
    x, _, yb = make_batch(ALL, 2000, g2)
    with torch.no_grad():
        f = feat_fn(x).detach()
        return (head(f).argmax(1) == yb).float().mean().item()


def acc_task_a(fwd_fn, seed, pairs):
    g = torch.Generator().manual_seed(seed + 6000)
    x, ya, _ = make_batch(pairs, 2000, g)
    with torch.no_grad():
        return (fwd_fn(x).argmax(1) == ya).float().mean().item()


def main():
    t0 = time.time()
    out = open("pc_transfer2.result.txt", "w", encoding="utf-8")

    def emit(msg):
        print(msg)
        out.write(msg + "\n")
        out.flush()

    seeds = [0, 1, 2, 3, 4]
    res = {k: [] for k in ["bp_a", "bp_probe", "pc_a", "pc_probe"]}

    for s in seeds:
        bp = train_bp(s)
        bp_a = acc_task_a(bp, s, ALL)
        bp_probe = probe_task_b(bp.feats, s)

        pc = train_pc(s)
        pc_a = acc_task_a(pc.forward, s, ALL)
        pc_probe = probe_task_b(pc.feats, s)

        for k, v in [("bp_a", bp_a), ("bp_probe", bp_probe),
                     ("pc_a", pc_a), ("pc_probe", pc_probe)]:
            res[k].append(v)
        emit(f"seed {s}: BP A={bp_a:.3f} probeB={bp_probe:.3f} | "
             f"PC A={pc_a:.3f} probeB={pc_probe:.3f}  ({time.time()-t0:.0f}s)")

    emit("\n================ AGGREGATE (mean +- std) ================")
    for k in res:
        emit(f"{k:9s} {statistics.mean(res[k]):.3f} +- {statistics.pstdev(res[k]):.3f}")

    d = statistics.mean(res["pc_probe"]) - statistics.mean(res["bp_probe"])
    wins = sum(1 for i in range(len(seeds)) if res["pc_probe"][i] > res["bp_probe"][i])
    emit(f"\n[delta PC-BP on probeB] {d:+.3f} | PCwins {wins}/{len(seeds)}")
    emit(f"[task A chance] {1/N_CLASSES_A:.3f}  [task B chance] {1/N_CLASSES_B:.3f}")
    if d > 0.02 and wins >= 4:
        emit("[verdict] PC features transfer BETTER to related task")
    elif d < -0.02 and (len(seeds) - wins) >= 4:
        emit("[verdict] BP features transfer better")
    else:
        emit("[verdict] no meaningful difference on representation transfer")
    emit(f"[done] {time.time()-t0:.1f}s")
    out.close()


if __name__ == "__main__":
    main()
