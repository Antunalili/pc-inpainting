"""How high can the fixed sparse mask go given more epochs? (ceiling probe)

This is NOT part of the A/B main experiment.  It answers one question that
the brief presumes but never checks: is 98.1% even reachable in 20 epochs
from a 12.5%-density start?
"""
import sys

sys.argv = ["x"]
sys.path.insert(0, r"C:\Users\86134\Desktop\code\forget project\error_based_PC-master\_e1")

import torch
import torch.nn.functional as F

import sparse_grow as S

train, test = S.get_splits()
tx, ty = [], []
for i in range(len(test)):
    a, b = test[i]
    tx.append(a)
    ty.append(torch.as_tensor(b))
TX = torch.stack(tx).to(S.DEVICE)
TY = F.one_hot(torch.stack(ty).long(), 10).float().to(S.DEVICE)

for tag, density in (("sparse12.5", None), ("dense", "dense")):
    pc = S.build(0)
    opt = pc.configure_optimizers()
    if density == "dense":
        sp = S.Sparse(pc, [torch.ones_like(m) for m in
                           [torch.as_tensor(x) for x in S.make_mask()]])
    else:
        sp = S.Sparse(pc, S.make_mask())
    sp.pc._opt = opt
    sp.mask = [torch.ones_like(m) if density == "dense" else m
               for m in sp.mask]
    with torch.no_grad():
        for l in range(S.N_LAYERS):
            sp._w(l).mul_(sp.mask[l].to(sp._w(l).dtype))
    print("=== %s ===" % tag, flush=True)
    for r in range(30):
        e = S.train_epoch(pc, opt, sp, train, 0, r)
        if r % 3 == 2 or r == 29:
            a = S.accuracy(pc, TX, TY)
            print("  ep%02d acc=%.4f E=%.4f" % (r + 1, a, e), flush=True)
