"""Does the 30% completion improve if the PC net is actually trained?

Same recipe, same clean targets, no masks anywhere at any point -- only 3000
steps instead of 600 (still ~45s, still a single plain autoencoder). If the
completion sharpens, the weak 30% number was an undertrained generator, not a
limit of free settling.

Run: .venv/Scripts/python.exe pc/check_inpaint_long.py
"""

import time

import torch
import torch.nn.functional as F

from pc_gen import PCAutoencoder, load_mnist, BS, LR, SEED, OUT
from pc_inpaint import infer_masked, save_triptych, KEEP_RATIOS
from check_inpaint_bp import train_clf, acc_of

LONG_STEPS = 3000
N_EVAL = 500
N_SHOW = 8


def train_long(tr, steps=LONG_STEPS):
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


def main():
    logf = open(OUT / "check_inpaint_long.log", "w", encoding="utf-8")

    def log(msg):
        print(msg)
        logf.write(str(msg) + "\n")
        logf.flush()

    tr, te = load_mnist()
    net, secs = train_long(tr)
    log(f"PC autoencoder trained {LONG_STEPS} steps in {secs:.1f}s (clean targets, no masks)")

    clf = train_clf(tr)

    xt = torch.stack([te[i][0].view(-1) for i in range(2000)])
    yt = torch.tensor([te[i][1] for i in range(2000)])
    x, y = xt[:N_EVAL], yt[:N_EVAL]

    _, rt = infer_masked(net, x, torch.ones_like(x))
    log(
        f"round-trip (0% missing) acc = {acc_of(clf, rt, y):.4f}  "
        f"mse = {F.mse_loss(rt, x).item():.5f}"
    )

    log("")
    log("keep  pc_acc  miss_mse  zero_mse")
    for ratio in KEEP_RATIOS:
        g = torch.Generator().manual_seed(SEED + int(ratio * 100))
        mask = (torch.rand(x.shape, generator=g) < ratio).float()
        visible, comp = infer_masked(net, x, mask)
        miss = 1.0 - mask
        n_miss = miss.sum().clamp(min=1)
        mse_c = ((miss * (comp - x) ** 2).sum() / n_miss).item()
        mse_z = ((miss * x ** 2).sum() / n_miss).item()
        log(f"{ratio:.2f}  {acc_of(clf, comp, y):.4f}   {mse_c:.4f}    {mse_z:.4f}")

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
        visible, comp = infer_masked(net, xs, mask)
        tag = int(ratio * 100)
        save_triptych(xs, visible, comp, OUT / f"inpaint_long_{tag}.png")
        log(f"saved -> {OUT / f'inpaint_long_{tag}.png'}")

    logf.close()


if __name__ == "__main__":
    main()
