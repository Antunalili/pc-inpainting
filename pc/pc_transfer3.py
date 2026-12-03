"""Fair representation-transfer test with TWO fixes over pc_transfer2:

  Fix 1 (conflicting probe tasks):
    Task A: y = a + c            (7 classes)  -- backbone sees ONLY this
    Probe tasks that A does NOT determine:
      cmp    : (a > c)           (2 classes)  -- ordering, orthogonal to sum
      prod3  : (a * c) % 3       (3 classes)  -- multiplicative structure
      sum    : a + c             (7 classes)  -- SANITY, == task A, ceiling
    If a backbone compresses to "just the sum", cmp/prod3 must collapse.

  Fix 2 (narrow bottleneck):
    Penultimate width H2 in {4, 8, 32}. 4/8 dims leave little slack for a
    7-class task, so the representation is forced to choose what to keep.
    32 is kept as a control to show the ceiling effect the critique describes.

Probes: BOTH a linear head and a 1-hidden-layer MLP head are fitted on the
FROZEN features, so we can separate "info absent" from "info nonlinearly coded".
A raw-input probe is also reported as the "learnable from inputs" reference.
"""

import time
import statistics
import torch
import torch.nn as nn
import torch.nn.functional as F

NF = 4
DIM = 3 * NF
NOISE = 0.05
H1 = 32
N_CLASSES_A = 7
BS = 128
BP_STEPS = 3000
PC_STEPS = 6000

ALL = [(a, c) for a in range(NF) for c in range(NF)]

TASKS = {
    "cmp":   (2, lambda a, c: (a > c).long()),
    "prod3": (3, lambda a, c: (a * c) % 3),
    "sum":   (7, lambda a, c: a + c),
}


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
    return x, pa, pc


class BPMLP(nn.Module):
    def __init__(self, h2):
        super().__init__()
        self.fc1 = nn.Linear(DIM, H1)
        self.fc2 = nn.Linear(H1, h2)
        self.fc3 = nn.Linear(h2, N_CLASSES_A)

    def feats(self, x):
        return F.relu(self.fc2(F.relu(self.fc1(x))))

    def forward(self, x):
        return self.fc3(self.feats(x))


def train_bp(seed, h2):
    torch.manual_seed(seed)
    g = torch.Generator().manual_seed(seed + 1000)
    model = BPMLP(h2)
    opt = torch.optim.Adam(model.parameters(), lr=1e-3)
    for _ in range(BP_STEPS):
        x, pa, pc = make_batch(ALL, BS, g)
        opt.zero_grad()
        F.cross_entropy(model(x), pa + pc).backward()
        opt.step()
    return model


class PCNet:
    def __init__(self, seed, h2):
        g = torch.Generator().manual_seed(seed + 7000)
        self.h2 = h2
        self.W1 = torch.randn(H1, DIM, generator=g) * (2.0 / DIM) ** 0.5
        self.b1 = torch.zeros(H1)
        self.W2 = torch.randn(h2, H1, generator=g) * (2.0 / H1) ** 0.5
        self.b2 = torch.zeros(h2)
        self.W3 = torch.randn(N_CLASSES_A, h2, generator=g) * (2.0 / h2) ** 0.5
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

    def learn(self, x, y, lr_w=0.01, inf_lr=0.10, T=24, clip=5.0):
        r1, r2, r3, (e1, e2, e3), (z1, z2) = self.infer(x, y, T=T, lr=inf_lr)
        d1 = e1 * self.relu_deriv(z1)
        d2 = e2 * self.relu_deriv(z2)
        u1 = (2 * (d1.T @ x) / x.size(0)).clamp(-clip, clip)
        u2 = (2 * (d2.T @ r1) / x.size(0)).clamp(-clip, clip)
        u3 = (2 * (e3.T @ r2) / x.size(0)).clamp(-clip, clip)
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


def train_pc(seed, h2):
    net = PCNet(seed, h2)
    g = torch.Generator().manual_seed(seed + 1000)
    for _ in range(PC_STEPS):
        x, pa, pc = make_batch(ALL, BS, g)
        net.learn(x, F.one_hot(pa + pc, N_CLASSES_A).float())
    return net


def eval_acc(fwd_fn, seed, label_fn, n=4000):
    g = torch.Generator().manual_seed(seed + 6000)
    x, pa, pc = make_batch(ALL, n, g)
    with torch.no_grad():
        return (fwd_fn(x).argmax(1) == label_fn(pa, pc)).float().mean().item()


def probe(feat_fn, seed, n_classes, label_fn, kind="linear", steps=600):
    torch.manual_seed(seed + 9000)
    g = torch.Generator().manual_seed(seed + 2000)
    h2 = feat_fn(torch.zeros(2, DIM)).shape[1]
    if kind == "linear":
        head = nn.Sequential(nn.Linear(h2, n_classes))
    else:
        head = nn.Sequential(nn.Linear(h2, 32), nn.ReLU(), nn.Linear(32, n_classes))
    opt = torch.optim.Adam(head.parameters(), lr=1e-2)
    for _ in range(steps):
        x, pa, pc = make_batch(ALL, 256, g)
        with torch.no_grad():
            f = feat_fn(x).detach()
        opt.zero_grad()
        F.cross_entropy(head(f), label_fn(pa, pc)).backward()
        opt.step()
    g2 = torch.Generator().manual_seed(seed + 6100)
    x, pa, pc = make_batch(ALL, 4000, g2)
    with torch.no_grad():
        f = feat_fn(x).detach()
        return (head(f).argmax(1) == label_fn(pa, pc)).float().mean().item()


def main():
    torch.set_num_threads(4)
    LOG = "pc3.log"
    open(LOG, "w", encoding="utf-8").close()

    def log(msg=""):
        print(msg)
        with open(LOG, "a", encoding="utf-8") as f:
            f.write(str(msg) + "\n")
            f.flush()

    seeds = [0, 1, 2]
    widths = [4, 8, 32]

    raw_feat = lambda x: x
    log("[reference] probe on RAW input features (12-dim one-hot):")
    for name, (nc, lf) in TASKS.items():
        accs = [probe(raw_feat, s, nc, lf, "linear") for s in seeds]
        log(f"  raw->{name:6s} linear={statistics.mean(accs):.3f}")

    for h2 in widths:
        log("")
        log("=" * 78)
        log(f"BOTTLENECK H2 = {h2}")
        log("=" * 78)
        log(f"{'model':4s} {'A_acc':>6s} | " +
            " | ".join(f"{n+' lin/mlp':>16s}" for n in TASKS))
        agg = {("bp", n, k): [] for n in TASKS for k in ("linear", "mlp")}
        agg.update({("pc", n, k): [] for n in TASKS for k in ("linear", "mlp")})
        a_accs = {"bp": [], "pc": []}

        for s in seeds:
            bp = train_bp(s, h2)
            pc = train_pc(s, h2)
            a_accs["bp"].append(eval_acc(bp.forward, s, lambda a, c: a + c))
            a_accs["pc"].append(eval_acc(pc.forward, s, lambda a, c: a + c))
            for tag, net in (("bp", bp), ("pc", pc)):
                for n, (nc, lf) in TASKS.items():
                    for k in ("linear", "mlp"):
                        agg[(tag, n, k)].append(
                            probe(net.feats, s, nc, lf, k))

        for tag in ("bp", "pc"):
            cells = []
            for n in TASKS:
                lin = statistics.mean(agg[(tag, n, "linear")])
                mlp = statistics.mean(agg[(tag, n, "mlp")])
                cells.append(f"{lin:.3f}/{mlp:.3f}")
            log(f"{tag:4s} {statistics.mean(a_accs[tag]):6.3f} | " +
                " | ".join(f"{c:>16s}" for c in cells))

        log("")
        for n, (nc, lf) in TASKS.items():
            for k in ("linear", "mlp"):
                b = statistics.mean(agg[("bp", n, k)])
                p = statistics.mean(agg[("pc", n, k)])
                log(f"  delta PC-BP  {n:6s} {k:6s} = {p-b:+.3f}")

    log("")
    log("[done]")


if __name__ == "__main__":
    main()
