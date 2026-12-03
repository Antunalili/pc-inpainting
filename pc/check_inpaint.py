"""Quantitative check for PC occlusion completion.

A plain BP classifier (no PC, no masking tricks) is trained on MNIST once.
We then feed it three inputs at each occlusion level:
  visible   : only the visible pixels, missing set to 0
  completion: visible pixels + PC-settled predictions for the missing ones
If the completion is a real digit, the classifier's accuracy should recover
most of the gap between visible-only and the original image.

Run: .venv/Scripts/python.exe pc/check_inpaint.py
"""

import time

import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image

from pc_gen import load_mnist, SEED, OUT
from pc_inpaint import train_net, infer_masked, KEEP_RATIOS

N_EVAL = 300
N_SHOW = 8


def train_clf(tr, epochs=2, bs=128, lr=1e-3):
    m = nn.Sequential(nn.Linear(784, 256), nn.ReLU(), nn.Linear(256, 10))
    opt = torch.optim.Adam(m.parameters(), lr=lr)
    g = torch.Generator().manual_seed(7)
    x = torch.stack([tr[i][0].view(-1) for i in range(len(tr))])
    y = torch.tensor([tr[i][1] for i in range(len(tr))])
    for _ in range(epochs):
        perm = torch.randperm(len(x), generator=g)
        for s in range(0, len(x), bs):
            idx = perm[s:s + bs]
            opt.zero_grad()
            F.cross_entropy(m(x[idx]), y[idx]).backward()
            opt.step()
    return m


@torch.no_grad()
def acc_of(m, x, y):
    return (m(x).argmax(1) == y).float().mean().item()


def save_pairs(orig, comp, path):
    n = len(orig)
    img = Image.new("L", (n * 30, 62), color=0)
    for i in range(n):
        a = (orig[i].view(28, 28) * 255).clamp(0, 255).to(torch.uint8).numpy()
        b = (comp[i].view(28, 28) * 255).clamp(0, 255).to(torch.uint8).numpy()
        img.paste(Image.fromarray(a, mode="L"), (i * 30, 0))
        img.paste(Image.fromarray(b, mode="L"), (i * 30, 34))
    img.save(path)


def main():
    logf = open(OUT / "check_inpaint.log", "w", encoding="utf-8")

    def log(msg):
        print(msg)
        logf.write(str(msg) + "\n")
        logf.flush()

    tr, te = load_mnist()
    net, secs = train_net(tr)
    log(f"AE trained in {secs:.1f}s")

    t0 = time.time()
    clf = train_clf(tr)
    log(f"classifier trained in {time.time()-t0:.1f}s")

    xt = torch.stack([te[i][0].view(-1) for i in range(2000)])
    yt = torch.tensor([te[i][1] for i in range(2000)])
    log(f"classifier clean test acc = {acc_of(clf, xt, yt):.4f}")

    x = xt[:N_EVAL]
    y = yt[:N_EVAL]
    log("")
    log("keep   acc_visible   acc_completion   miss_mse   zero_mse")
    for ratio in KEEP_RATIOS:
        g = torch.Generator().manual_seed(SEED + int(ratio * 100))
        mask = (torch.rand(x.shape, generator=g) < ratio).float()
        visible, comp = infer_masked(net, x, mask)
        miss = 1 - mask
        n_miss = miss.sum().clamp(min=1)
        mse_c = (miss * (comp - x) ** 2).sum() / n_miss
        mse_z = (miss * x ** 2).sum() / n_miss
        log(
            f"{ratio:.2f}   {acc_of(clf, visible, y):.4f}        "
            f"{acc_of(clf, comp, y):.4f}           {mse_c:.4f}   {mse_z:.4f}"
        )

    picked, labels = [], []
    for i in range(len(te)):
        _, lab = te[i]
        if lab not in labels:
            labels.append(int(lab))
            picked.append(te[i][0].view(-1))
        if len(labels) == N_SHOW:
            break
    xs = torch.stack(picked)
    for ratio in KEEP_RATIOS:
        g = torch.Generator().manual_seed(SEED + int(ratio * 100))
        mask = (torch.rand(xs.shape, generator=g) < ratio).float()
        _, comp = infer_masked(net, xs, mask)
        tag = int(ratio * 100)
        save_pairs(xs, comp, OUT / f"inpaint_pairs_{tag}.png")
        log(f"saved -> {OUT / f'inpaint_pairs_{tag}.png'}")

    logf.close()


if __name__ == "__main__":
    main()
