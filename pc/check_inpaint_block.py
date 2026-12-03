"""Block occlusion: does PC still complete when the hole is a solid patch?

Random per-pixel masking is a soft task -- zero filling already keeps 50-70%
of the structure, so a classifier barely needs to reconstruct anything. Here we
remove a contiguous patch, which cannot be worked around by ignoring pixels.

Mask types (1 = visible, 0 = missing, identical for every image):
  center10   : 10x10 patch in the middle          (100/784 = 12.8% missing)
  center14   : 14x14 patch in the middle          (196/784 = 25.0% missing)
  right_half : columns 14..27 removed            (392/784 = 50.0% missing)

Readers, same as check_inpaint_bp.py:
  bp_zero   : plain BP classifier, hole left at 0
  bp_masked : BP classifier retrained on that exact mask (extra training)
  bp_tta    : plain BP classifier + label-free entropy descent on the hole
  pc600/3000: plain PC autoencoder, clamp visible, settle the rest

Each mask type is evaluated on 3 folds of 500 test images; mean +- std reported.
Run: .venv/Scripts/python.exe pc/check_inpaint_block.py
"""

import time

import torch
import torch.nn.functional as F
from PIL import Image

from pc_gen import load_mnist, STEPS, SEED, OUT
from pc_inpaint import infer_masked
from check_inpaint_bp import train_pc, train_clf, acc_of, tta_fill, N_SHOW

LONG_STEPS = 3000
N_FOLD = 500
FOLDS = (0, 1, 2)
N_POOL = 2000
MASK_KINDS = ("center10", "center14", "right_half")


def make_mask(kind, shape):
    mask = torch.ones(shape)
    m = mask.view(-1, 28, 28)
    if kind == "center10":
        m[:, 9:19, 9:19] = 0.0
    elif kind == "center14":
        m[:, 7:21, 7:21] = 0.0
    elif kind == "right_half":
        m[:, :, 14:] = 0.0
    else:
        raise ValueError(kind)
    return mask.view(shape)


def save_rows(orig, visible, tta, comp, path):
    rows = (orig, visible, tta, comp)
    n = len(orig)
    img = Image.new("L", (n * 30, len(rows) * 34), color=0)
    for i in range(n):
        for r, t in enumerate(rows):
            a = (t[i].view(28, 28) * 255).clamp(0, 255).to(torch.uint8).numpy()
            img.paste(Image.fromarray(a, mode="L"), (i * 30, r * 34))
    img.save(path)


def fmt(mean, std):
    return f"{mean:.3f}+-{std:.3f}"


def main():
    logf = open(OUT / "check_inpaint_block.log", "w", encoding="utf-8")

    def log(msg):
        print(msg)
        logf.write(str(msg) + "\n")
        logf.flush()

    tr, te = load_mnist()

    net600, secs = train_pc(tr, STEPS)
    log(f"PC trained {STEPS} steps in {secs:.1f}s (clean only, no masks)")
    net3k, secs = train_pc(tr, LONG_STEPS)
    log(f"PC trained {LONG_STEPS} steps in {secs:.1f}s (clean only, no masks)")

    clf = train_clf(tr)

    xt = torch.stack([te[i][0].view(-1) for i in range(N_POOL)])
    yt = torch.tensor([te[i][1] for i in range(N_POOL)])
    log(f"clean test acc ({N_POOL} imgs) = {acc_of(clf, xt, yt):.4f}")

    _, rt = infer_masked(net3k, xt[:N_FOLD], torch.ones(N_FOLD, 784))
    log(f"round-trip control (0% missing) acc = {acc_of(clf, rt, yt[:N_FOLD]):.4f}")

    # One masked-retrained BP per mask type: it gets the exact test mask for free,
    # so any PC advantage below is against a BP that already knows the hole shape.
    masked = {}
    for kind in MASK_KINDS:
        t0 = time.time()
        fixed = make_mask(kind, (1, 784))

        def gen(shape, fixed=fixed):
            return fixed.expand(shape[0], -1)

        masked[kind] = train_clf(tr, gen)
        log(f"BP retrained on {kind} in {time.time()-t0:.1f}s (extra training)")

    picks, labels = [], []
    for i in range(len(te)):
        _, lab = te[i]
        if lab not in labels:
            labels.append(int(lab))
            picks.append(te[i][0].view(-1))
        if len(labels) == N_SHOW:
            break
    xs = torch.stack(picks)

    for kind in MASK_KINDS:
        mask1 = make_mask(kind, (1, 784))
        miss_frac = (1.0 - mask1).mean().item()
        log("")
        log(f"=== {kind}  (missing {100*miss_frac:.1f}%) ===")
        log("reader    acc(mean+-std, 3x500)      miss_mse")

        accs = {k: [] for k in ("zero", "masked", "tta", "pc600", "pc3000")}
        mses = {k: [] for k in accs}
        tta_secs = 0.0

        for fold in FOLDS:
            g = torch.Generator().manual_seed(SEED + 5000 + fold)
            idx = torch.randperm(N_POOL, generator=g)[:N_FOLD]
            x, y = xt[idx], yt[idx]
            mask = mask1.expand(N_FOLD, -1).clone()
            miss = 1.0 - mask
            n_miss = miss.sum().clamp(min=1)

            visible, comp600 = infer_masked(net600, x, mask)
            _, comp3k = infer_masked(net3k, x, mask)

            t0 = time.time()
            tta = tta_fill(clf, visible, mask)
            tta_secs += time.time() - t0

            def mse(t):
                return ((miss * (t - x) ** 2).sum() / n_miss).item()

            accs["zero"].append(acc_of(clf, visible, y))
            accs["masked"].append(acc_of(masked[kind], visible, y))
            accs["tta"].append(acc_of(clf, tta, y))
            accs["pc600"].append(acc_of(clf, comp600, y))
            accs["pc3000"].append(acc_of(clf, comp3k, y))
            # Error of leaving the hole black, i.e. the baseline every filler must beat.
            mses["zero"].append(((miss * x ** 2).sum() / n_miss).item())
            mses["tta"].append(mse(tta))
            mses["pc600"].append(mse(comp600))
            mses["pc3000"].append(mse(comp3k))

        names = {
            "zero": "bp_zero",
            "masked": "bp_masked",
            "tta": "bp_tta",
            "pc600": "pc600",
            "pc3000": "pc3000",
        }
        for k, label in names.items():
            a = torch.tensor(accs[k])
            acc_s = fmt(a.mean().item(), a.std().item())
            if k in ("zero", "masked"):
                # Zero fill for both: bp_masked predicts on the same zeroed input.
                mse_s = f"{torch.tensor(mses['zero']).mean().item():.4f}" if k == "zero" \
                    else "(zero fill)"
            else:
                mse_s = f"{torch.tensor(mses[k]).mean().item():.4f}"
            log(f"{label:10s} {acc_s}            {mse_s}")
        log(f"bp_tta cost {tta_secs:.2f}s / {len(FOLDS)*N_FOLD} imgs "
            f"({1000*tta_secs/(len(FOLDS)*N_FOLD):.1f} ms each); pc 0 extra")

        visible, comp = infer_masked(net3k, xs, mask1.expand(N_SHOW, -1).clone())
        tta = tta_fill(clf, visible, mask1.expand(N_SHOW, -1).clone())
        path = OUT / f"block_{kind}.png"
        save_rows(xs, visible, tta, comp, path)
        log(f"saved -> {path}  (rows: original | visible | bp_tta | pc3000)")

    logf.close()


if __name__ == "__main__":
    main()
