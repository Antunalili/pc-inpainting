"""Step-by-step walkthrough of the frozen-feature + linear-probe experiment.
Prints concrete numbers at every stage so the mechanics are visible.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F

from pc_transfer2 import (
    BPMLP, train_bp, make_batch, acc_task_a,
    ALL, H2, N_CLASSES_A, N_CLASSES_B, NF,
)

LOG = "probe_demo.log"


def log(msg=""):
    with open(LOG, "a", encoding="utf-8") as f:
        f.write(str(msg) + "\n")
        f.flush()


def main():
    torch.set_num_threads(4)
    open(LOG, "w", encoding="utf-8").close()
    seed = 0

    log("=" * 60)
    log("STEP 0: train the backbone on TASK A only (y = a + c)")
    log("=" * 60)
    bp = train_bp(seed)
    a_acc = acc_task_a(bp, seed, ALL)
    log(f"backbone task-A accuracy = {a_acc:.3f}")
    log("The backbone has NEVER seen task B labels.\n")

    # ---- build one fixed evaluation set of 8 samples
    g = torch.Generator().manual_seed(1234)
    idx = torch.tensor([0, 1, 2, 3, 4, 5, 6, 7])
    pairs = [ALL[i] for i in idx.tolist()]
    pa = torch.tensor([p[0] for p in pairs])
    pc_ = torch.tensor([p[1] for p in pairs])
    pb = torch.zeros_like(pa)  # set distractor to 0 for clarity
    x = torch.cat([
        F.one_hot(pa, NF).float(),
        F.one_hot(pb, NF).float(),
        F.one_hot(pc_, NF).float(),
    ], dim=1)
    ya = pa + pc_
    yb = (pa - pc_) % N_CLASSES_B

    log("=" * 60)
    log("STEP 1: 8 concrete input samples (a, b, c) with both labels")
    log("=" * 60)
    log(f"{'#':>2} {'a':>2} {'b':>2} {'c':>2} | {'x (12-dim onehot)':<24} | "
        f"{'yA=a+c':>7} {'yB=(a-c)%4':>10}")
    for i in range(8):
        a_, c_ = int(pa[i]), int(pc_[i])
        xstr = ("a" + "".join(str(int(v)) for v in F.one_hot(pa[i], NF))
                + " b" + "".join(str(int(v)) for v in F.one_hot(pb[i], NF))
                + " c" + "".join(str(int(v)) for v in F.one_hot(pc_[i], NF)))
        log(f"{i:>2} {a_:>2} {int(pb[i]):>2} {c_:>2} | {xstr:<24} | "
            f"{int(ya[i]):>7} {int(yb[i]):>10}")

    # ---- extract features
    log("")
    log("=" * 60)
    log("STEP 2: freeze backbone, extract 32-dim features (last hidden layer)")
    log("=" * 60)
    with torch.no_grad():
        f = bp.feats(x).detach()
    log(f"feature matrix shape = {tuple(f.shape)}  (8 samples x 32 dims)")
    log("first 8 of the 32 feature numbers for each sample:")
    for i in range(8):
        vals = " ".join(f"{v:+.3f}" for v in f[i, :8].tolist())
        log(f"  sample {i}: [{vals} ...]")

    # ---- train the linear probe on task B
    log("")
    log("=" * 60)
    log("STEP 3: attach a fresh linear head  32 -> 4  and train it on TASK B")
    log("=" * 60)
    torch.manual_seed(seed + 9000)
    head = nn.Linear(H2, N_CLASSES_B)
    opt = torch.optim.Adam(head.parameters(), lr=1e-2)
    log(f"probe has {sum(p.numel() for p in head.parameters())} params "
        f"(32*4 weights + 4 biases)")
    log("training 600 steps on task B, reading ONLY the frozen features...")
    gtr = torch.Generator().manual_seed(seed + 2000)
    for step in range(600):
        xb, _, ybb = make_batch(ALL, 256, gtr)
        with torch.no_grad():
            fb = bp.feats(xb).detach()
        opt.zero_grad()
        F.cross_entropy(head(fb), ybb).backward()
        opt.step()
    log("done.\n")

    # ---- show the logits and the prediction for our 8 samples
    log("=" * 60)
    log("STEP 4: what the probe outputs for those 8 samples")
    log("=" * 60)
    with torch.no_grad():
        logits = head(f)
        pred = logits.argmax(1)
    log(f"{'#':>2} {'trueB':>5} | {'logits (4 scores)':<32} | {'pred':>4} {'ok?':>3}")
    for i in range(8):
        lg = " ".join(f"{v:+.2f}" for v in logits[i].tolist())
        ok = "OK" if int(pred[i]) == int(yb[i]) else "x"
        log(f"{i:>2} {int(yb[i]):>5} | {lg:<32} | {int(pred[i]):>4} {ok:>3}")
    log("\nnote: pred = argmax(logits). The 'score' on the full test set is")
    log("just the fraction of samples where argmax == trueB.\n")

    # ---- final score on a big fresh set
    log("=" * 60)
    log("STEP 5: the reported probeB number = accuracy on 2000 fresh samples")
    log("=" * 60)
    g2 = torch.Generator().manual_seed(6000)
    xt, _, ybt = make_batch(ALL, 2000, g2)
    with torch.no_grad():
        ft = bp.feats(xt).detach()
        pt = head(ft).argmax(1)
    correct = (pt == ybt).sum().item()
    log(f"correct = {correct} / 2000  =>  probeB = {correct/2000:.3f}")
    log(f"random guessing would give 1/4 = 0.250")

    # ---- sanity: how well can it read A from the same features?
    log("")
    log("=" * 60)
    log("SANITY: a probe on TASK A from the SAME features should be high")
    log("=" * 60)
    headA = nn.Linear(H2, N_CLASSES_A)
    optA = torch.optim.Adam(headA.parameters(), lr=1e-2)
    g3 = torch.Generator().manual_seed(4321)
    for _ in range(600):
        xb, yab, _ = make_batch(ALL, 256, g3)
        with torch.no_grad():
            fb = bp.feats(xb).detach()
        optA.zero_grad()
        F.cross_entropy(headA(fb), yab).backward()
        optA.step()
    with torch.no_grad():
        pa_ = headA(ft).argmax(1)
        ya_t = (xt[:, :NF].argmax(1) + xt[:, 2 * NF:].argmax(1))
    log(f"probe on A from same features = {(pa_ == ya_t).float().mean().item():.3f}")


if __name__ == "__main__":
    main()
