"""BP baselines vs PC free settling for occlusion completion.

Four ways to get a classifier to read an occluded digit:

  bp_zero   : plain BP classifier, missing pixels left at 0   (no extra work)
  bp_masked : BP classifier retrained on masked inputs        (extra training)
  bp_tta    : plain BP classifier + gradient descent on the missing pixels
              at test time, minimising predictive entropy     (extra inference)
  pc        : plain PC autoencoder, clamp the visible pixels, let the rest
              settle by energy descent                       (no extra work)

Same classifier architecture for every BP variant, same test set, same masks.
Run: .venv/Scripts/python.exe pc/check_inpaint_bp.py
"""

import time

import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image

from pc_gen import PCAutoencoder, load_mnist, BS, STEPS, LR, SEED, OUT
from pc_inpaint import infer_masked, KEEP_RATIOS

N_EVAL = 500
N_SHOW = 8
TTA_STEPS = 300
TTA_LR = 0.1
LONG_STEPS = 3000


def make_clf():
    return nn.Sequential(nn.Linear(784, 256), nn.ReLU(), nn.Linear(256, 10))


def masker(ratio, seed):
    g = torch.Generator().manual_seed(seed)

    def gen(shape):
        return (torch.rand(shape, generator=g) < ratio).float()

    return gen


def train_pc(tr, steps):
    torch.manual_seed(SEED)
    net = PCAutoencoder()
    opt = torch.optim.Adam(net.params, lr=LR)
    g = torch.Generator().manual_seed(SEED + 1234)
    t0 = time.time()
    for _ in range(steps):
        idx = torch.randint(0, len(tr), (BS,), generator=g)
        x = torch.stack([tr[i][0].view(-1) for i in idx.tolist()])
        net.learn(x, opt)
    return net, time.time() - t0


def train_clf(tr, mask_gen=None, epochs=2, bs=128, lr=1e-3):
    m = make_clf()
    opt = torch.optim.Adam(m.parameters(), lr=lr)
    g = torch.Generator().manual_seed(7)
    x = torch.stack([tr[i][0].view(-1) for i in range(len(tr))])
    y = torch.tensor([tr[i][1] for i in range(len(tr))])
    for _ in range(epochs):
        perm = torch.randperm(len(x), generator=g)
        for s in range(0, len(x), bs):
            idx = perm[s:s + bs]
            xb = x[idx]
            if mask_gen is not None:
                xb = xb * mask_gen(xb.shape)
            opt.zero_grad()
            F.cross_entropy(m(xb), y[idx]).backward()
            opt.step()
    return m


@torch.no_grad()
def acc_of(m, x, y):
    return (m(x).argmax(1) == y).float().mean().item()


def tta_fill(clf, visible, mask, steps=TTA_STEPS, lr=TTA_LR):
    """Label-free test-time descent on the missing pixels.

    Entropy minimisation only: no ground-truth label is ever used.
    """
    miss = 1.0 - mask
    delta = torch.zeros_like(visible, requires_grad=True)
    opt = torch.optim.Adam([delta], lr=lr)
    for _ in range(steps):
        xin = visible + miss * delta
        p = clf(xin).softmax(1).clamp_min(1e-9)
        loss = -(p * p.log()).sum(1).mean()
        opt.zero_grad()
        loss.backward()
        opt.step()
    with torch.no_grad():
        return (visible + miss * delta).clamp(0, 1)


def save_compare(orig, visible, tta, comp, path):
    rows = (orig, visible, tta, comp)
    n = len(orig)
    img = Image.new("L", (n * 30, len(rows) * 34), color=0)
    for i in range(n):
        for r, t in enumerate(rows):
            a = (t[i].view(28, 28) * 255).clamp(0, 255).to(torch.uint8).numpy()
            img.paste(Image.fromarray(a, mode="L"), (i * 30, r * 34))
    img.save(path)


def main():
    logf = open(OUT / "check_inpaint_bp.log", "w", encoding="utf-8")

    def log(msg):
        print(msg)
        logf.write(str(msg) + "\n")
        logf.flush()

    tr, te = load_mnist()

    net, secs = train_pc(tr, STEPS)
    log(f"PC autoencoder trained {STEPS} steps in {secs:.1f}s (clean targets, no masks)")

    net_long, secs = train_pc(tr, LONG_STEPS)
    log(f"PC autoencoder trained {LONG_STEPS} steps in {secs:.1f}s (same recipe)")

    t0 = time.time()
    clf = train_clf(tr)
    log(f"plain BP classifier trained in {time.time()-t0:.1f}s")

    xt = torch.stack([te[i][0].view(-1) for i in range(2000)])
    yt = torch.tensor([te[i][1] for i in range(2000)])
    log(f"clean test acc = {acc_of(clf, xt, yt):.4f}")

    x = xt[:N_EVAL]
    y = yt[:N_EVAL]

    # Control: the same classifier reading the PC round-trip with nothing missing.
    # Any gap here is the reader's dislike of the AE's blur, not lost information.
    for name, n_ in (("600", net), ("3000", net_long)):
        _, rt = infer_masked(n_, x, torch.ones_like(x))
        log(f"PC round-trip ({name} steps) acc = {acc_of(clf, rt, y):.4f}  "
            f"mse = {F.mse_loss(rt, x).item():.5f}")

    masked = {}
    for ratio in KEEP_RATIOS:
        t0 = time.time()
        masked[ratio] = train_clf(tr, masker(ratio, SEED + 900 + int(ratio * 100)))
        log(
            f"BP retrained on keep={ratio:.2f} masks in "
            f"{time.time()-t0:.1f}s (extra training, 2 epochs)"
        )

    log("")
    log("keep  bp_zero  bp_masked  bp_tta  pc600  pc3000 | "
        "mse_zero  mse_tta  mse_pc600  mse_pc3000")
    for ratio in KEEP_RATIOS:
        g = torch.Generator().manual_seed(SEED + int(ratio * 100))
        mask = (torch.rand(x.shape, generator=g) < ratio).float()
        visible, comp = infer_masked(net, x, mask)
        _, comp_long = infer_masked(net_long, x, mask)
        miss = 1.0 - mask
        n_miss = miss.sum().clamp(min=1)

        t0 = time.time()
        tta = tta_fill(clf, visible, mask)
        tta_secs = time.time() - t0

        def mse(t):
            return ((miss * (t - x) ** 2).sum() / n_miss).item()

        log(
            f"{ratio:.2f}  {acc_of(clf, visible, y):.4f}    "
            f"{acc_of(masked[ratio], visible, y):.4f}     "
            f"{acc_of(clf, tta, y):.4f}  {acc_of(clf, comp, y):.4f}  "
            f"{acc_of(clf, comp_long, y):.4f}   | "
            f"{mse(visible):.4f}    {mse(tta):.4f}    {mse(comp):.4f}     {mse(comp_long):.4f}"
        )
        log(
            f"      bp_tta cost {tta_secs:.1f}s / {N_EVAL} imgs "
            f"({1000 * tta_secs / N_EVAL:.1f} ms each); pc cost 0 extra"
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
        visible, comp = infer_masked(net_long, xs, mask)
        tta = tta_fill(clf, visible, mask)
        tag = int(ratio * 100)
        path = OUT / f"compare_bp_pc_{tag}.png"
        save_compare(xs, visible, tta, comp, path)
        log(f"saved -> {path}  (rows: original | visible | bp_tta | pc)")

    logf.close()


if __name__ == "__main__":
    main()
