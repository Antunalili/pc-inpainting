"""MNIST reconstruction with a Predictive Coding autoencoder.

Top layer is a reconstruction of the input; both ends are clamped to the
image, hidden activity is inferred by energy descent, weights move on the
local prediction errors only (no backprop through the graph).

Run:  .venv/Scripts/python.exe pc/pc_gen.py
"""

import time
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image
from torchvision import datasets, transforms

ROOT = Path(__file__).resolve().parents[1]
OUT = Path(__file__).resolve().parent / "results"
OUT.mkdir(exist_ok=True)

DIN = 28 * 28
H = 256
BS = 64
STEPS = 600
T = 12
INF_LR = 0.10
LR = 1e-3
SEED = 0


def load_mnist():
    tf = transforms.ToTensor()
    tr = datasets.MNIST(str(ROOT / "data"), train=True, download=True, transform=tf)
    te = datasets.MNIST(str(ROOT / "data"), train=False, download=True, transform=tf)
    return tr, te


class PCAutoencoder:
    def __init__(self, h=H, seed=SEED):
        g = torch.Generator().manual_seed(seed)
        self.W1 = nn.Parameter(torch.randn(h, DIN, generator=g) * (2.0 / DIN) ** 0.5)
        self.b1 = nn.Parameter(torch.zeros(h))
        self.W2 = nn.Parameter(torch.randn(DIN, h, generator=g) * (2.0 / h) ** 0.5)
        self.b2 = nn.Parameter(torch.zeros(DIN))
        self.params = [self.W1, self.b1, self.W2, self.b2]

    @torch.no_grad()
    def infer(self, x, T=T, lr=INF_LR):
        r1 = F.relu(x @ self.W1.T + self.b1)
        for _ in range(T):
            z1 = x @ self.W1.T + self.b1
            z2 = r1 @ self.W2.T + self.b2
            r2 = torch.sigmoid(z2)
            e1 = r1 - F.relu(z1)
            e2 = x - r2
            g1 = e1 - (e2 * r2 * (1 - r2)) @ self.W2
            r1 = r1 - 2 * lr * g1
        z1 = x @ self.W1.T + self.b1
        z2 = r1 @ self.W2.T + self.b2
        r2 = torch.sigmoid(z2)
        e1 = r1 - F.relu(z1)
        e2 = x - r2
        return r1, r2, e1, e2, z1, z2

    def learn(self, x, opt):
        r1, r2, e1, e2, z1, z2 = self.infer(x)
        n = x.size(0)
        d1 = e1 * (z1 > 0).float()
        d2 = e2 * r2 * (1 - r2)
        self.W1.grad = -(2 * (d1.T @ x) / n)
        self.b1.grad = -(2 * d1.mean(0))
        self.W2.grad = -(2 * (d2.T @ r1) / n)
        self.b2.grad = -(2 * d2.mean(0))
        opt.step()
        opt.zero_grad()

    @torch.no_grad()
    def reconstruct(self, x):
        _, r2, _, _, _, _ = self.infer(x)
        return r2


def eval_mse(net, ds, n=2000):
    x = torch.stack([ds[i][0].view(-1) for i in range(n)])
    r = net.reconstruct(x)
    return F.mse_loss(r, x).item()


def save_grid(orig, recon, path):
    n = len(orig)
    img = Image.new("L", (n * 30, 62), color=0)
    for i in range(n):
        a = (orig[i].view(28, 28) * 255).clamp(0, 255).to(torch.uint8).numpy()
        b = (recon[i].view(28, 28) * 255).clamp(0, 255).to(torch.uint8).numpy()
        img.paste(Image.fromarray(a, mode="L"), (i * 30, 0))
        img.paste(Image.fromarray(b, mode="L"), (i * 30, 34))
    img.save(path)


def main():
    torch.manual_seed(SEED)
    logf = open(OUT / "pc_gen.log", "w", encoding="utf-8")

    def log(msg):
        print(msg)
        logf.write(str(msg) + "\n")
        logf.flush()

    tr, te = load_mnist()
    log(f"mnist: train={len(tr)} test={len(te)}")

    net = PCAutoencoder()
    opt = torch.optim.Adam(net.params, lr=LR)
    g = torch.Generator().manual_seed(SEED + 1234)

    t0 = time.time()
    for step in range(STEPS):
        idx = torch.randint(0, len(tr), (BS,), generator=g)
        x = torch.stack([tr[i][0].view(-1) for i in idx.tolist()])
        net.learn(x, opt)
        if (step + 1) % 100 == 0:
            mse = eval_mse(net, tr)
            log(f"step {step+1:4d}  train_mse={mse:.4f}  elapsed={time.time()-t0:5.1f}s")

    log(f"train_mse={eval_mse(net, tr):.4f}  test_mse={eval_mse(net, te):.4f}")

    # unseen images: one of each label 0..7 from the test set
    picked, labels = [], []
    for i in range(len(te)):
        _, y = te[i]
        if y not in labels:
            labels.append(y)
            picked.append(te[i][0].view(-1))
        if len(labels) == 8:
            break
    x = torch.stack(picked)
    r = net.reconstruct(x)

    save_grid(x, r, OUT / "mnist_recon.png")
    for k in range(4):
        Image.fromarray(
            (r[k].view(28, 28) * 255).clamp(0, 255).to(torch.uint8).numpy(), mode="L"
        ).save(OUT / f"recon_{labels[k]}.png")
    log(f"labels: {labels}")
    log(f"saved -> {OUT / 'mnist_recon.png'}")
    logf.close()


if __name__ == "__main__":
    main()
