"""Quick diagnostic: how fast can this sparse net learn with no structure ops?"""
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

pc = S.build(0)
opt = pc.configure_optimizers()
ms = S.make_mask()
sp = S.Sparse(pc, ms)
sp.pc._opt = opt

print("init acc", S.accuracy(pc, TX, TY))
print("W1 indeg", sp.mask[0].sum(0).cpu().numpy().tolist())
print("W2 indeg", sp.mask[1].sum(0).cpu().numpy().tolist())
print("W3 indeg", sp.mask[2].sum(0).cpu().numpy().tolist())

for r in range(6):
    e = S.train_epoch(pc, opt, sp, train, 0, r)
    a = S.accuracy(pc, TX, TY)
    A, E = S.collect(pc, *S.fixed_subset(train, 500))
    cs, es = S.scores(A, E)
    print("r%d acc=%.4f E=%.4f  e_rms=%s  min_e=%s"
          % (r, a, e,
             ["%.5f" % float(x.mean()) for x in es],
             ["%.6f" % float(x.min()) for x in es]), flush=True)
