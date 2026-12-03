"""Block occlusion, re-scored by readers that were not tuned against PC.

The block-occlusion result (check_inpaint_block.py) used one MLP reader that
I trained myself. If that reader happens to like the PC autoencoder's blur,
the comparison is contaminated. This script re-scores the exact same candidate
images with two independent readers:

  knn5 : 5-nearest-neighbour on raw pixels. No gradient training at all,
         so it cannot have a learned preference for PC.
  cnn  : a fresh conv net, different seed/optimiser/architecture from the MLP.

It also reports each reader's clean accuracy and its 0%-missing round-trip
accuracy. Favoritism is measurable: if round-trip > clean, the reader likes
the PC reconstruction even when no information is missing.

Candidates scored per mask (same folds/seeds as check_inpaint_block.py):
  visible (zero fill) | bp_tta | pc600 | pc3000

Run: .venv/Scripts/python.exe pc/check_inpaint_block_readers.py
"""

import time

import torch
import torch.nn as nn
import torch.nn.functional as F

from pc_gen import load_mnist, STEPS, SEED, OUT
from pc_inpaint import infer_masked
from check_inpaint_bp import train_pc, train_clf, acc_of, tta_fill
from check_inpaint_block import (
    make_mask,
    MASK_KINDS,
    N_FOLD,
    FOLDS,
    N_POOL,
    LONG_STEPS,
)

KNN_REFS = 10000
KNN_K = 5


def build_knn(tr, n_ref=KNN_REFS, seed=SEED + 991):
    g = torch.Generator().manual_seed(seed)
    idx = torch.randperm(len(tr), generator=g)[:n_ref]
    xr = torch.stack([tr[i][0].view(-1) for i in idx.tolist()])
    yr = torch.tensor([tr[i][1] for i in idx.tolist()])
    return xr, (xr ** 2).sum(1), yr


@torch.no_grad()
def knn_acc(xr, xr2, yr, x, y, k=KNN_K, batch=250):
    correct = 0
    for s in range(0, len(x), batch):
        xb = x[s:s + batch]
        d = (xb ** 2).sum(1, keepdim=True) + xr2[None, :] - 2.0 * xb @ xr.T
        idx = d.topk(k, largest=False).indices
        pred = torch.mode(yr[idx], dim=1).values
        correct += (pred == y[s:s + batch]).sum().item()
    return correct / len(x)


class CNN(nn.Module):
    def __init__(self):
        super().__init__()
        self.fe = nn.Sequential(
            nn.Conv2d(1, 16, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2),
            nn.Conv2d(16, 32, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2),
        )
        self.fc = nn.Sequential(
            nn.Flatten(), nn.Linear(32 * 7 * 7, 128), nn.ReLU(), nn.Linear(128, 10)
        )

    def forward(self, z):
        return self.fc(self.fe(z))


def train_cnn(tr, epochs=2, bs=128, lr=1e-3, seed=SEED + 2027):
    torch.manual_seed(seed)
    m = CNN()
    opt = torch.optim.Adam(m.parameters(), lr=lr)
    x = torch.stack([tr[i][0] for i in range(len(tr))]).view(-1, 1, 28, 28)
    y = torch.tensor([tr[i][1] for i in range(len(tr))])
    g = torch.Generator().manual_seed(seed + 1)
    for _ in range(epochs):
        perm = torch.randperm(len(x), generator=g)
        for s in range(0, len(x), bs):
            j = perm[s:s + bs]
            opt.zero_grad()
            F.cross_entropy(m(x[j]), y[j]).backward()
            opt.step()
    return m


@torch.no_grad()
def cnn_acc(m, x, y, bs=500):
    preds = []
    for s in range(0, len(x), bs):
        preds.append(m(x[s:s + bs].view(-1, 1, 28, 28)).argmax(1))
    return (torch.cat(preds) == y).float().mean().item()


def fmt(mean, std):
    return f"{mean:.3f}+-{std:.3f}"


def main():
    logf = open(OUT / "check_inpaint_block_readers.log", "w", encoding="utf-8")

    def log(msg):
        print(msg)
        logf.write(str(msg) + "\n")
        logf.flush()

    tr, te = load_mnist()

    net600, secs = train_pc(tr, STEPS)
    log(f"PC trained {STEPS} steps in {secs:.1f}s")
    net3k, secs = train_pc(tr, LONG_STEPS)
    log(f"PC trained {LONG_STEPS} steps in {secs:.1f}s")

    xt = torch.stack([te[i][0].view(-1) for i in range(N_POOL)])
    yt = torch.tensor([te[i][1] for i in range(N_POOL)])

    t0 = time.time()
    clf = train_clf(tr)
    log(f"MLP reader trained in {time.time()-t0:.1f}s")

    t0 = time.time()
    xr, xr2, yr = build_knn(tr)
    log(f"kNN refs = {KNN_REFS} (k={KNN_K}), built in {time.time()-t0:.1f}s (no training)")

    t0 = time.time()
    cnn = train_cnn(tr)
    log(f"CNN reader trained 2 epochs in {time.time()-t0:.1f}s (seed {SEED + 2027})")

    readers = {
        "mlp": lambda x, y: acc_of(clf, x, y),
        "knn5": lambda x, y: knn_acc(xr, xr2, yr, x, y),
        "cnn": lambda x, y: cnn_acc(cnn, x, y),
    }

    log("")
    log("=== reader sanity: clean vs 0%-missing round-trip (favoritism) ===")
    log("reader   clean_acc   roundtrip_acc   delta(rt-clean)")
    _, rt = infer_masked(net3k, xt[:N_FOLD], torch.ones(N_FOLD, 784))
    for name, fn in readers.items():
        clean = fn(xt[:N_FOLD], yt[:N_FOLD])
        rtn = fn(rt, yt[:N_FOLD])
        log(f"{name:7s}  {clean:.4f}      {rtn:.4f}          {rtn-clean:+.4f}")

    for kind in MASK_KINDS:
        mask1 = make_mask(kind, (1, 784))
        miss_frac = (1.0 - mask1).mean().item()
        log("")
        log(f"=== {kind}  (missing {100*miss_frac:.1f}%) ===")
        log("candidate   mlp                knn5               cnn")

        cands = ("visible", "bp_tta", "pc600", "pc3000")
        accs = {c: {r: [] for r in readers} for c in cands}

        for fold in FOLDS:
            g = torch.Generator().manual_seed(SEED + 5000 + fold)
            idx = torch.randperm(N_POOL, generator=g)[:N_FOLD]
            x, y = xt[idx], yt[idx]
            mask = mask1.expand(N_FOLD, -1).clone()

            visible, comp600 = infer_masked(net600, x, mask)
            _, comp3k = infer_masked(net3k, x, mask)
            tta = tta_fill(clf, visible, mask)
            imgs = {"visible": visible, "bp_tta": tta, "pc600": comp600, "pc3000": comp3k}

            for c, im in imgs.items():
                for r, fn in readers.items():
                    accs[c][r].append(fn(im, y))

        for c in cands:
            cells = []
            for r in readers:
                a = torch.tensor(accs[c][r])
                cells.append(fmt(a.mean().item(), a.std().item()))
            log(f"{c:9s}  {cells[0]}   {cells[1]}   {cells[2]}")

    log("")
    log("Note: bp_masked predicts on the zero-filled input, so a third-party")
    log("reader cannot re-score it; it is MLP-only and stays in the old table.")
    logf.close()


if __name__ == "__main__":
    main()
