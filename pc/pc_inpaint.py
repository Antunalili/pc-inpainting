"""Occlusion completion with the PC autoencoder.

Train ONCE as a plain autoencoder (same recipe as pc_gen.py). At test time we
clamp only the visible pixels at the top layer and let the hidden activities
settle by the usual energy descent. Missing pixels are never clamped and never
enter the loss at test time; they are just not corrected, so their value is the
network's own prediction.

No masked retraining. No test-time gradient descent on an objective.

Run: .venv/Scripts/python.exe pc/pc_inpaint.py
"""

import time
from pathlib import Path

import torch
import torch.nn.functional as F
from PIL import Image

from pc_gen import PCAutoencoder, load_mnist, BS, STEPS, LR, SEED, OUT

KEEP_RATIOS = (0.30, 0.50)
N_SAMPLES = 8
T_INFER = 30
INF_LR = 0.10
ASCII = " .:-=+*#%@"


def train_net(tr):
    torch.manual_seed(SEED)
    net = PCAutoencoder()
    opt = torch.optim.Adam(net.params, lr=LR)
    g = torch.Generator().manual_seed(SEED + 1234)
    t0 = time.time()
    for _ in range(STEPS):
        idx = torch.randint(0, len(tr), (BS,), generator=g)
        x = torch.stack([tr[i][0].view(-1) for i in idx.tolist()])
        net.learn(x, opt)
    return net, time.time() - t0


@torch.no_grad()
def infer_masked(net, x, mask, T=T_INFER, lr=INF_LR):
    """mask: 1.0 = visible, 0.0 = missing. Returns (visible_only, completion)."""
    xm = x * mask
    r1 = F.relu(xm @ net.W1.T + net.b1)
    for _ in range(T):
        z1 = xm @ net.W1.T + net.b1
        z2 = r1 @ net.W2.T + net.b2
        r2 = torch.sigmoid(z2)
        e1 = r1 - F.relu(z1)
        e2 = (x - r2) * mask
        g1 = e1 - (e2 * r2 * (1 - r2)) @ net.W2
        r1 = r1 - 2 * lr * g1
    z2 = r1 @ net.W2.T + net.b2
    r2 = torch.sigmoid(z2)
    return xm, xm + r2 * (1 - mask)


def save_triptych(orig, visible, comp, path):
    n = len(orig)
    img = Image.new("L", (n * 30, 96), color=0)
    for i in range(n):
        for row, t in enumerate((orig, visible, comp)):
            a = (t[i].view(28, 28) * 255).clamp(0, 255).to(torch.uint8).numpy()
            img.paste(Image.fromarray(a, mode="L"), (i * 30, row * 34))
    img.save(path)


def ascii_triplet(orig, visible, comp, k):
    lines = [f"--- sample {k} ---  original | visible | completion"]
    for y in range(28):
        parts = []
        for t in (orig, visible, comp):
            row = t[k].view(28, 28)[y]
            parts.append("".join(ASCII[min(9, int(v * 10))] for v in row.tolist()))
        lines.append(parts[0] + " | " + parts[1] + " | " + parts[2])
    return lines


def main():
    logf = open(OUT / "pc_inpaint.log", "w", encoding="utf-8")

    def log(msg):
        print(msg)
        logf.write(str(msg) + "\n")
        logf.flush()

    tr, te = load_mnist()
    net, secs = train_net(tr)
    log(f"trained {STEPS} steps on {len(tr)} images in {secs:.1f}s")

    picked, labels = [], []
    for i in range(len(te)):
        _, y = te[i]
        if y not in labels:
            labels.append(int(y))
            picked.append(te[i][0].view(-1))
        if len(labels) == N_SAMPLES:
            break
    x = torch.stack(picked)
    log(f"test labels: {labels}")

    for ratio in KEEP_RATIOS:
        g = torch.Generator().manual_seed(SEED + int(ratio * 100))
        mask = (torch.rand(x.shape, generator=g) < ratio).float()
        visible, comp = infer_masked(net, x, mask)

        miss = 1 - mask
        n_miss = miss.sum().clamp(min=1)
        mse_pred = (miss * (comp - x) ** 2).sum() / n_miss
        mse_zero = (miss * x ** 2).sum() / n_miss
        log(
            f"keep={ratio:.2f}  missing_mse={mse_pred:.4f}  "
            f"zero_fill_mse={mse_zero:.4f}"
        )

        tag = int(ratio * 100)
        save_triptych(x, visible, comp, OUT / f"inpaint_{tag}.png")
        for line in ascii_triplet(x, visible, comp, 0):
            log(line)
        log(f"saved -> {OUT / f'inpaint_{tag}.png'}")

    logf.close()


if __name__ == "__main__":
    main()
