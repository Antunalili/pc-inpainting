"""How many settling steps does the PC completion actually need?

Everything is fixed (same trained net, same masks, same classifier); only the
number of energy-descent steps at test time changes. If accuracy is still
climbing at T=30, the earlier 30% number was under-settled, not a limit of PC.

Run: .venv/Scripts/python.exe pc/t_sweep.py
"""

import torch
import torch.nn.functional as F

from pc_gen import load_mnist, SEED, OUT
from pc_inpaint import train_net, infer_masked, KEEP_RATIOS
from check_inpaint_bp import train_clf, acc_of

N_EVAL = 500
T_LIST = (30, 60, 120, 240)


def main():
    logf = open(OUT / "t_sweep.log", "w", encoding="utf-8")

    def log(msg):
        print(msg)
        logf.write(str(msg) + "\n")
        logf.flush()

    tr, te = load_mnist()
    net, _ = train_net(tr)
    clf = train_clf(tr)

    xt = torch.stack([te[i][0].view(-1) for i in range(2000)])
    yt = torch.tensor([te[i][1] for i in range(2000)])
    x, y = xt[:N_EVAL], yt[:N_EVAL]

    log("keep    T    acc_completion   miss_mse")
    for ratio in KEEP_RATIOS:
        g = torch.Generator().manual_seed(SEED + int(ratio * 100))
        mask = (torch.rand(x.shape, generator=g) < ratio).float()
        miss = 1.0 - mask
        n_miss = miss.sum().clamp(min=1)
        for T in T_LIST:
            _, comp = infer_masked(net, x, mask, T=T)
            mse = ((miss * (comp - x) ** 2).sum() / n_miss).item()
            log(f"{ratio:.2f}  {T:4d}    {acc_of(clf, comp, y):.4f}          {mse:.4f}")

    logf.close()


if __name__ == "__main__":
    main()
