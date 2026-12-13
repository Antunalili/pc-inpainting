"""Run the P8 grid as parallel shards.

Scheduling is longest-processing-time-first on a hand-set cost model, because a
deep64 B cell costs roughly eight times a shallow16 A cell.
"""
import json
import os
import subprocess
import sys

PY = r'C:\Users\86134\Desktop\code\forget project\.venv\Scripts\python.exe'
HERE = os.path.dirname(os.path.abspath(__file__))

# seconds per seed at 30000 steps.  A: measured in the controls stage.
# B: measured in the bench stage (500 steps x 60), which is a lower bound
# because the settling cost is the same but the loss backward is not.
COST = {
    ('shallow16', 'A'): 31, ('deep16', 'A'): 57,
    ('shallow64', 'A'): 120, ('deep64', 'A'): 200,
    ('shallow16', 'B'): 250, ('deep16', 'B'): 330,
    ('shallow64', 'B'): 215, ('deep64', 'B'): 480,
}


def plan(arm, seeds, n_shards):
    cells = []
    for d in ('shallow16', 'deep16', 'shallow64', 'deep64'):
        for c in ('A', 'B'):
            if arm == 'spec' and c == 'A':
                continue          # A is independent of the loss range
            for e in (0.01, 0.2):
                cells.append((d, c, e))
    cells.sort(key=lambda t: -COST[(t[0], t[1])])
    bins = [([], 0.0) for _ in range(n_shards)]
    for cell in cells:
        k = min(range(n_shards), key=lambda i: bins[i][1])
        bins[k][0].append(cell)
        bins[k] = (bins[k][0], bins[k][1] + COST[(cell[0], cell[1])])
    return [b[0] for b in bins if b[0]]


def spawn(arm, shard_cells, idx, seeds):
    loss_out = '1' if arm == 'fix' else '0'
    spec = ','.join('%s:%s:%s' % (d, c, ('%.2f' % e)) for d, c, e in shard_cells)
    out = '_p8_grid_%s_%d.json' % (arm, idx)
    log = '_p8_grid_%s_%d.log' % (arm, idx)
    cmd = [PY, 'pc_meta_pcn.py', '--stage', 'shard', '--cells', spec,
           '--out', out, '--loss-out', loss_out,
           '--seeds', ','.join(str(s) for s in seeds)]
    fh = open(os.path.join(HERE, log), 'w', encoding='utf-8')
    return subprocess.Popen(cmd, cwd=HERE, stdout=fh,
                            stderr=subprocess.STDOUT), fh, out


def main():
    arm = sys.argv[1] if len(sys.argv) > 1 else 'fix'
    n_shards = int(sys.argv[2]) if len(sys.argv) > 2 else 6
    seeds = tuple(int(x) for x in (sys.argv[3].split(',')
                                   if len(sys.argv) > 3 else ['0', '1', '2']))
    bins = plan(arm, seeds, n_shards)
    print('arm %s  %d shards' % (arm, len(bins)))
    for i, b in enumerate(bins):
        print('  shard %d  %s' % (i, ' , '.join('%s:%s:%.2f' % c for c in b)))

    procs = []
    for i, b in enumerate(bins):
        p, fh, out = spawn(arm, b, i, seeds)
        procs.append((p, fh, out))
    for p, fh, out in procs:
        rc = p.wait()
        fh.close()
        print('  %s rc=%d' % (out, rc), flush=True)
    print('done %s' % arm)


if __name__ == '__main__':
    main()
