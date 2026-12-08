'''Deterministic replay of the crashed run up to step 7000.

The crashed run saved CSV/JSON but no weights, so the 'network at the end of
training' has to be regenerated: same seeds, same batch stream, same
protocol (lr 3e-3, T=400, BS=128). Every 100-step eval point is compared
with the recorded CSV; the replay is accepted only if all three recorded
quantities match to <1e-6.

Writes results/two_layer_T400_s0_step7000.pt
'''
import csv
import json
import time
from pathlib import Path

import torch

import two_layer_pc as M

SEED, STEPS, T, LR = 0, 7000, 400, 3e-3
OUT = Path(__file__).resolve().parent / 'results'
REF = OUT / 'two_layer_T400_s0.csv'
CKPT = OUT / 'two_layer_T400_s0_step7000.pt'


def main():
    torch.set_num_threads(8)  # must match the original run
    ref = {}
    with open(REF, newline='', encoding='utf-8') as f:
        for r in csv.DictReader(f):
            ref[int(r['step'])] = r

    xt, yt, xv, yv, xe, ye, bayes = M.pick_split()
    torch.manual_seed(SEED)
    net = M.Net2(SEED)
    opt = M.Adam(LR)
    gen = torch.Generator().manual_seed(SEED + 1000)
    px, py = xv[:256], yv[:256].view(-1, 1)

    worst = {'train_r2': 0.0, 'test_r2': 0.0, 'energy': 0.0}
    t0 = time.time()
    for step in range(1, STEPS + 1):
        idx = torch.randint(0, xt.shape[0], (M.BS,), generator=gen)
        opt.step(net.params(), net.grads(xt[idx], yt[idx].view(-1, 1), T))
        if step % 100 == 0 and step in ref:
            r = M.evaluate(net, xt, yt, xe, ye, px, py, T)
            for k in worst:
                worst[k] = max(worst[k], abs(r[k] - float(ref[step][k])))
            if step % 1000 == 0 or step == STEPS:
                print('step %4d  train %+.4f  test %+.4f  E %.3e  %.0fs'
                      % (step, r['train_r2'], r['test_r2'], r['energy'],
                         time.time() - t0), flush=True)

    ok = all(v < 1e-6 for v in worst.values())
    print('replay vs csv worst |diff|: ' + json.dumps(worst))
    print('REPLAY ' + ('OK' if ok else 'MISMATCH'))

    torch.save({'params': {k: v.detach().clone()
                           for k, v in net.params().items()},
                'step': STEPS, 'T': T, 'lr': LR, 'seed': SEED,
                'worst_diff': worst, 'verified': ok}, CKPT)
    print('checkpoint -> ' + str(CKPT))
    if not ok:
        raise SystemExit(1)


if __name__ == '__main__':
    main()
