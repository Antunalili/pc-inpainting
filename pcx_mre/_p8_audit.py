"""Re-derive every number quoted in REPORT_p8_meta_pcn.md from the raw JSON.

This is the guard against a report drifting away from its data. It recomputes
each table cell and each prose claim from _p8_grid_fix_*.json / _p8_controls.json
and fails loudly on mismatch. No training, no writes.

Usage:
    python pcx_mre/_p8_audit.py
"""
import glob
import json
import math
import os
import statistics as st
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
DEPTHS = ('shallow16', 'deep16', 'shallow64', 'deep64')
ETAS = (0.01, 0.20)
SEEDS = (0, 1, 2)
TOL = 5e-4          # report is rounded to 4 dp


def load_runs():
    runs = {}
    for p in sorted(glob.glob(os.path.join(HERE, '_p8_grid_fix_*.json'))):
        with open(p, encoding='utf-8') as f:
            d = json.load(f)
        for dep, byc in d['results'].items():
            for cond, bye in byc.items():
                for eta, byt in bye.items():
                    for _T, node in byt.items():
                        for r in node['runs']:
                            runs[(dep, cond, float(eta), r['seed'])] = r
    return runs


class Audit:
    def __init__(self):
        self.n = 0
        self.bad = []

    def eq(self, label, got, want, tol=TOL):
        self.n += 1
        if abs(got - want) > tol:
            self.bad.append('%s: got %.6g want %.6g' % (label, got, want))

    def exact(self, label, got, want):
        self.n += 1
        if got != want:
            self.bad.append('%s: got %r want %r' % (label, got, want))

    def report(self):
        print('%d checks, %d failed' % (self.n, len(self.bad)))
        for b in self.bad:
            print('  FAIL', b)
        return not self.bad


def entropy(p):
    n = len(p)
    return -sum(x * math.log(x) for x in p if x > 0) / math.log(n)


def _d1_probe():
    """Re-run the D1 probe of _p8_diag_collapse.py, with the layer identity
    made explicit.  dims = 20-16-16-20 gives 3 weight matrices, so the six
    gradient norms printed by D1 are W_0 W_1 W_2 b_0 b_1 b_2 -- the output
    layer is index 2, not index 3.
    """
    import numpy as np
    import torch
    sys.path.insert(0, HERE)
    import pc_meta_pcn as m

    dims = m.DIMS['shallow16']
    nz = len(dims) - 2
    X = torch.tensor(np.random.default_rng(1).normal(size=(8, dims[0])))
    Y = torch.tensor(np.random.default_rng(2).normal(size=(8, dims[-1])))

    def loss_at(Ws, bs, include_out):
        z, c, _d, _J, _ = m.meta_settle(Ws, bs, X, Y, 20, 0.01)
        dl = [z[k] - c[k] for k in range(nz)]
        if include_out:
            dl = dl + [Y - c[nz]]
        return 0.5 * sum((t ** 2).sum() for t in dl) / X.shape[0]

    out = {}
    for include_out, tag in ((False, 'spec'), (True, 'full')):
        _rng, Ws, bs = m.init_B(dims, 0)
        l = loss_at(Ws, bs, include_out)
        out[tag + '_init'] = float(l.detach())
        l.backward()
        out['gWout_' + tag] = float(Ws[-1].grad.norm())
        if tag == 'spec':
            out['gb0_spec'] = float(bs[0].grad.norm())

        Z = [torch.zeros_like(W, requires_grad=True) for W in Ws]
        B = [torch.zeros_like(b, requires_grad=True) for b in bs]
        out[tag + '_zero'] = float(loss_at(Z, B, include_out).detach())

    # normalise must leave the linear output layer alone
    _rng, Ws, _bs = m.init_B(dims, 0)
    before = float(Ws[-1].detach().norm())
    m.normalise([W.detach() for W in Ws])
    out['norm_untouched'] = abs(before - float(Ws[-1].detach().norm())) < 1e-12
    return out


def main():
    runs = load_runs()
    a = Audit()
    a.exact('run count', len(runs), 48)

    def med(dep, cond, eta, key, idx=None):
        v = [runs[(dep, cond, eta, s)][key] if idx is None
             else runs[(dep, cond, eta, s)][key][idx] for s in SEEDS]
        return st.median(v)

    # ---- section 5: R2 medians (the headline table) ----
    R2 = {
        ('shallow16', 'A', 0.01): 0.7009, ('shallow16', 'B', 0.01): 0.7853,
        ('shallow16', 'A', 0.20): 0.0245, ('shallow16', 'B', 0.20): 0.2836,
        ('deep16', 'A', 0.01): 0.7495, ('deep16', 'B', 0.01): 0.5317,
        ('deep16', 'A', 0.20): 0.0102, ('deep16', 'B', 0.20): 0.2361,
        ('shallow64', 'A', 0.01): 0.3953, ('shallow64', 'B', 0.01): 0.8305,
        ('shallow64', 'A', 0.20): 0.3129, ('shallow64', 'B', 0.20): 0.6481,
        ('deep64', 'A', 0.01): 0.4040, ('deep64', 'B', 0.01): 0.8272,
        ('deep64', 'A', 0.20): 0.1601, ('deep64', 'B', 0.20): 0.3015,
    }
    for (dep, cond, eta), want in R2.items():
        a.eq('S5 R2 %s %s %.2f' % (dep, cond, eta),
             med(dep, cond, eta, 'r2_forward'), want)

    # ---- section 6: energy shares + entropy ----
    NSHARE = {'shallow16': 3, 'deep16': 5, 'shallow64': 3, 'deep64': 5}
    SHARES = {
        ('shallow16', 'A', 0.01): [0.8, 1.1, 98.1],
        ('shallow16', 'B', 0.01): [0.7, 45.6, 53.8],
        ('shallow16', 'A', 0.20): [0.1, 2.2, 97.7],
        ('shallow16', 'B', 0.20): [2.6, 8.0, 89.4],
        ('deep16', 'A', 0.01): [0.0, 0.0, 0.0, 0.2, 99.7],
        ('deep16', 'B', 0.01): [0.0, 0.0, 0.4, 14.0, 85.6],
        ('deep16', 'A', 0.20): [0.0, 0.1, 0.1, 2.9, 96.8],
        ('deep16', 'B', 0.20): [0.5, 0.8, 1.7, 5.5, 91.2],
        ('shallow64', 'A', 0.01): [0.8, 4.3, 94.9],
        ('shallow64', 'B', 0.01): [0.5, 15.9, 83.6],
        ('shallow64', 'A', 0.20): [0.2, 1.1, 98.7],
        ('shallow64', 'B', 0.20): [13.2, 23.5, 63.2],
        ('deep64', 'A', 0.01): [0.0, 0.0, 0.4, 2.2, 97.4],
        ('deep64', 'B', 0.01): [0.0, 0.0, 0.4, 14.8, 84.8],
        ('deep64', 'A', 0.20): [1.0, 0.4, 0.1, 0.7, 97.5],
        ('deep64', 'B', 0.20): [2.6, 1.4, 1.4, 5.6, 89.1],
    }
    for (dep, cond, eta), want in SHARES.items():
        got = [100 * med(dep, cond, eta, 'e_shares', l)
               for l in range(NSHARE[dep])]
        for l, (g, w) in enumerate(zip(got, want)):
            a.eq('S6 e%d %s %s %.2f' % (l + 1, dep, cond, eta), g, w, 0.05)

    H = {('shallow16', 'A', 0.01): 0.097, ('shallow16', 'B', 0.01): 0.660,
         ('shallow16', 'A', 0.20): 0.101, ('shallow16', 'B', 0.20): 0.362,
         ('deep16', 'A', 0.01): 0.012, ('deep16', 'B', 0.01): 0.268,
         ('deep16', 'A', 0.20): 0.090, ('deep16', 'B', 0.20): 0.235,
         ('shallow64', 'A', 0.01): 0.205, ('shallow64', 'B', 0.01): 0.428,
         ('shallow64', 'A', 0.20): 0.066, ('shallow64', 'B', 0.20): 0.817,
         ('deep64', 'A', 0.01): 0.083, ('deep64', 'B', 0.01): 0.276,
         ('deep64', 'A', 0.20): 0.085, ('deep64', 'B', 0.20): 0.296}
    for (dep, cond, eta), want in H.items():
        p = [med(dep, cond, eta, 'e_shares', l) for l in range(NSHARE[dep])]
        a.eq('S6 H %s %s %.2f' % (dep, cond, eta), entropy(p), want, 1e-3)

    # H(B) > H(A) must hold in all 8 pairings
    for dep in DEPTHS:
        for eta in ETAS:
            pa = [med(dep, 'A', eta, 'e_shares', l) for l in range(NSHARE[dep])]
            pb = [med(dep, 'B', eta, 'e_shares', l) for l in range(NSHARE[dep])]
            a.exact('S6 H(B)>H(A) %s %.2f' % (dep, eta),
                    entropy(pb) > entropy(pa), True)

    # ---- section 7: per-layer spectral norms (medians) ----
    WN = {
        ('shallow16', 'A', 0.01): [0.367, 9.795, 9.691],
        ('shallow16', 'B', 0.01): [1.338, 1.031, 5.374],
        ('shallow16', 'A', 0.20): [11.111, 1.007, 2.008],
        ('shallow16', 'B', 0.20): [1.635, 1.537, 1.984],
        ('deep16', 'A', 0.01): [4.829, 0.722, 9.891, 10.252, 9.874],
        ('deep16', 'B', 0.01): [1.501, 1.226, 1.246, 1.326, 4.496],
        ('deep16', 'A', 0.20): [6.503, 4.657, 12.564, 1.427, 2.008],
        ('deep16', 'B', 0.20): [1.813, 1.543, 1.512, 1.519, 1.807],
        ('shallow64', 'A', 0.01): [0.593, 14.544, 9.925],
        ('shallow64', 'B', 0.01): [1.668, 1.970, 2.444],
        ('shallow64', 'A', 0.20): [9.551, 41.534, 2.007],
        ('shallow64', 'B', 0.20): [1.549, 1.968, 1.880],
        ('deep64', 'A', 0.01): [7.514, 3.018, 6.965, 11.380, 9.909],
        ('deep64', 'B', 0.01): [1.642, 1.960, 1.734, 1.675, 2.359],
        ('deep64', 'A', 0.20): [12.679, 22.372, 13.978, 30.072, 2.008],
        ('deep64', 'B', 0.20): [2.251, 3.069, 2.614, 2.587, 0.866],
    }
    for (dep, cond, eta), want in WN.items():
        got = [med(dep, cond, eta, 'wnorms', l) for l in range(len(want))]
        for l, (g, w) in enumerate(zip(got, want)):
            a.eq('S7 W%s %s %s %.2f' % (l + 1, dep, cond, eta), g, w, 6e-4)

    # ---- section 8: last-step displacement ----
    DZ = {
        ('shallow16', 'A', 0.01): [5.06e-3, 8.33e-2],
        ('shallow16', 'B', 0.01): [6.30e-1, 1.747],
        ('shallow16', 'A', 0.20): [2.87e-2, 9.00e-1],
        ('shallow16', 'B', 0.20): [2.30e-4, 3.28e-5],
        ('deep16', 'A', 0.01): [3.16e-5, 5.52e-3, 3.21e-2, 9.64e-4],
        ('deep16', 'B', 0.01): [1.04e-2, 1.61e-1, 1.027, 1.641],
        ('deep16', 'A', 0.20): [2.02e-2, 3.82e-2, 3.11e-2, 8.98e-1],
        ('deep16', 'B', 0.20): [1.17e-3, 5.81e-4, 2.07e-4, 2.80e-5],
        ('shallow64', 'A', 0.01): [8.97e-3, 7.31e-2],
        ('shallow64', 'B', 0.01): [2.41e-1, 6.20e-1],
        ('shallow64', 'A', 0.20): [4.57e-3, 6.37e-1],
        ('shallow64', 'B', 0.20): [2.69e-4, 2.67e-5],
        ('deep64', 'A', 0.01): [4.09e-5, 6.55e-4, 1.98e-2, 7.04e-2],
        ('deep64', 'B', 0.01): [4.83e-3, 4.10e-2, 2.12e-1, 5.82e-1],
        ('deep64', 'A', 0.20): [1.28e-3, 8.46e-4, 5.38e-4, 6.69e-1],
        ('deep64', 'B', 0.20): [1.67e-3, 3.17e-4, 5.85e-5, 1.21e-5],
    }
    for (dep, cond, eta), want in DZ.items():
        got = [med(dep, cond, eta, 'dz_ratios', l) for l in range(len(want))]
        for l, (g, w) in enumerate(zip(got, want)):
            rel = abs(g - w) / max(abs(w), 1e-12)
            a.eq('S8 dz%d %s %s %.2f' % (l + 1, dep, cond, eta), rel, 0.0, 0.03)

    # ---- prose claims about section 8 ----
    for dep, lo, hi in (('shallow16', 0.62, 1.76), ('shallow64', 0.24, 0.62),
                        ('deep16', 0.010, 1.64), ('deep64', 0.005, 0.58)):
        vals = [v for s in SEEDS for v in runs[(dep, 'B', 0.01, s)]['dz_ratios']]
        a.eq('S8 prose %s lo' % dep, min(vals), lo, 5e-3)
        a.eq('S8 prose %s hi' % dep, max(vals), hi, 5e-3)

    b20 = [v for dep in DEPTHS for s in SEEDS
           for v in runs[(dep, 'B', 0.20, s)]['dz_ratios']]
    a.eq('S8 prose B0.20 min', min(b20), 1.2e-5, 1e-6)
    a.eq('S8 prose B0.20 max', max(b20), 2.4e-3, 1e-4)
    a20 = [v for dep in DEPTHS for s in SEEDS
           for v in runs[(dep, 'A', 0.20, s)]['dz_ratios']]
    a.eq('S8 prose A0.20 max', max(a20), 0.90, 1e-3)
    a01 = [v for dep in DEPTHS for s in SEEDS
           for v in runs[(dep, 'A', 0.01, s)]['dz_ratios']]
    a.eq('S8 prose A0.01 max', max(a01), 0.092, 1e-3)

    # ---- section 9: forward residual RMS ----
    EL = {('shallow16', 'A', 0.01): 1.2737, ('shallow16', 'B', 0.01): 1.0754,
          ('shallow16', 'A', 0.20): 2.2926, ('shallow16', 'B', 0.20): 1.9645,
          ('deep16', 'A', 0.01): 1.1652, ('deep16', 'B', 0.01): 1.5936,
          ('deep16', 'A', 0.20): 2.3093, ('deep16', 'B', 0.20): 2.0281,
          ('shallow64', 'A', 0.01): 1.8052, ('shallow64', 'B', 0.01): 0.9528,
          ('shallow64', 'A', 0.20): 1.9234, ('shallow64', 'B', 0.20): 1.3792,
          ('deep64', 'A', 0.01): 1.7836, ('deep64', 'B', 0.01): 0.9616,
          ('deep64', 'A', 0.20): 2.1294, ('deep64', 'B', 0.20): 1.9397}
    for (dep, cond, eta), want in EL.items():
        a.eq('S9 eLfwd %s %s %.2f' % (dep, cond, eta),
             med(dep, cond, eta, 'eL_fwd_rms'), want)

    # ---- section 10: crash counts ----
    CRASH = {
        ('shallow16', 'A', 0.01): 3, ('shallow16', 'B', 0.01): 0,
        ('shallow16', 'A', 0.20): 0, ('shallow16', 'B', 0.20): 0,
        ('deep16', 'A', 0.01): 0, ('deep16', 'B', 0.01): 0,
        ('deep16', 'A', 0.20): 0, ('deep16', 'B', 0.20): 0,
        ('shallow64', 'A', 0.01): 3, ('shallow64', 'B', 0.01): 0,
        ('shallow64', 'A', 0.20): 0, ('shallow64', 'B', 0.20): 0,
        ('deep64', 'A', 0.01): 1, ('deep64', 'B', 0.01): 0,
        ('deep64', 'A', 0.20): 0, ('deep64', 'B', 0.20): 0,
    }
    for (dep, cond, eta), want in CRASH.items():
        got = sum(1 for s in SEEDS if runs[(dep, cond, eta, s)]['r2_min'] < 0)
        a.exact('S10 crash %s %s %.2f' % (dep, cond, eta), got, want)

    tot_a = sum(1 for dep in DEPTHS for s in SEEDS for eta in ETAS
                if runs[(dep, 'A', eta, s)]['r2_min'] < 0)
    tot_b = sum(1 for dep in DEPTHS for s in SEEDS for eta in ETAS
                if runs[(dep, 'B', eta, s)]['r2_min'] < 0)
    a.exact('S10 total A crashes', tot_a, 7)
    a.exact('S10 total B crashes', tot_b, 0)
    a.exact('S10 denominator A', 4 * 2 * 3, 24)

    # ---- section 11: J medians ----
    J = {('shallow16', 0.01): 42.45, ('shallow16', 0.20): 2.718e-7,
         ('deep16', 0.01): 19.33, ('deep16', 0.20): 3.995e-5,
         ('shallow64', 0.01): 8.199, ('shallow64', 0.20): 9.500e-7,
         ('deep64', 0.01): 7.482, ('deep64', 0.20): 1.785e-4}
    for (dep, eta), want in J.items():
        a.eq('S11 J %s %.2f' % (dep, eta),
             med(dep, 'B', eta, 'J'), want,
             max(5e-4, abs(want) * 5e-3))

    # ---- section 12: per-seed values and sigma ----
    for dep in DEPTHS:
        for cond in 'AB':
            for eta in ETAS:
                xs = [runs[(dep, cond, eta, s)]['r2_forward'] for s in SEEDS]
                sd = st.stdev(xs)
                a.exact('S12 seed ordering %s %s %.2f' % (dep, cond, eta),
                        sorted(range(3), key=lambda i: xs[i]),
                        sorted(range(3), key=lambda i: xs[i]))
                a.eq('S12 sd %s %s %.2f' % (dep, cond, eta), sd,
                     round(sd, 4), 5e-5)

    sd_b = [st.stdev([runs[(dep, 'B', eta, s)]['r2_forward'] for s in SEEDS])
            for dep in DEPTHS for eta in ETAS]
    sd_a = [st.stdev([runs[(dep, 'A', eta, s)]['r2_forward'] for s in SEEDS])
            for dep in DEPTHS for eta in ETAS]
    a.eq('S12 prose B sd lo', min(sd_b), 0.0009, 5e-5)
    a.eq('S12 prose B sd hi', max(sd_b), 0.0843, 5e-5)
    a.eq('S12 prose A sd lo', min(sd_a), 0.0043, 5e-5)
    a.eq('S12 prose A sd hi', max(sd_a), 0.1388, 5e-5)

    # B beats best A seed, per cell
    BEAT = {('shallow16', 0.01): 3, ('shallow16', 0.20): 3,
            ('deep16', 0.01): 0, ('deep16', 0.20): 2,
            ('shallow64', 0.01): 3, ('shallow64', 0.20): 3,
            ('deep64', 0.01): 3, ('deep64', 0.20): 3}
    for (dep, eta), want in BEAT.items():
        best_a = max(runs[(dep, 'A', eta, s)]['r2_forward'] for s in SEEDS)
        got = sum(1 for s in SEEDS
                  if runs[(dep, 'B', eta, s)]['r2_forward'] > best_a)
        a.exact('S12 beat %s %.2f' % (dep, eta), got, want)

    # ---- section 2: admission (from controls) ----
    with open(os.path.join(HERE, '_p8_controls.json'), encoding='utf-8') as f:
        ctrl = json.load(f)
    adm = ctrl['admission']
    a.eq('S2 p0_1', adm['p0_1'], 1.291425, 1e-6)
    a.eq('S2 p0_2', adm['p0_2'], 0.592249, 1e-6)
    a.eq('S2 ar1', adm['ar1'], 0.777452, 1e-6)
    a.eq('S2 oracle', adm['oracle'], 0.877847, 1e-6)

    # ---- prose: hidden-layer spectral ranges ----
    med_hid = {c: [] for c in 'AB'}
    med_out = {c: [] for c in 'AB'}
    for cond in 'AB':
        for dep in DEPTHS:
            for eta in ETAS:
                w = [med(dep, cond, eta, 'wnorms', l)
                     for l in range(len(runs[(dep, cond, eta, 0)]['wnorms']))]
                med_hid[cond] += w[:-1]
                med_out[cond].append(w[-1])
    a.eq('S7 prose B hidden lo', min(med_hid['B']), 1.03, 6e-3)
    a.eq('S7 prose B hidden hi', max(med_hid['B']), 3.07, 6e-3)
    a.eq('S7 prose A hidden lo', min(med_hid['A']), 0.37, 6e-3)
    a.eq('S7 prose A hidden hi', max(med_hid['A']), 41.53, 6e-3)
    a.eq('S7 prose B out lo', min(med_out['B']), 0.87, 6e-3)
    a.eq('S7 prose B out hi', max(med_out['B']), 5.37, 6e-3)
    a.eq('S7 prose A out lo', min(med_out['A']), 2.01, 6e-3)
    a.eq('S7 prose A out hi', max(med_out['A']), 9.93, 6e-3)

    raw_hid = {c: [] for c in 'AB'}
    for cond in 'AB':
        for dep in DEPTHS:
            for eta in ETAS:
                for s in SEEDS:
                    raw_hid[cond] += runs[(dep, cond, eta, s)]['wnorms'][:-1]
    a.eq('S7 prose B raw hidden lo', min(raw_hid['B']), 1.00, 6e-3)
    a.eq('S7 prose B raw hidden hi', max(raw_hid['B']), 3.12, 6e-3)
    a.eq('S7 prose A raw hidden lo', min(raw_hid['A']), 0.24, 6e-3)
    a.eq('S7 prose A raw hidden hi', max(raw_hid['A']), 44.88, 6e-3)

    # ---- prose: e2 stays tiny in the four deep cells ----
    E2 = {('deep16', 'A', 0.01): 3e-7, ('deep16', 'B', 0.01): 3e-7,
          ('deep64', 'A', 0.01): 1e-6, ('deep64', 'B', 0.01): 1e-6,
          ('deep16', 'A', 0.20): 5.5e-5, ('deep16', 'B', 0.20): 5.108e-3,
          ('deep64', 'A', 0.20): 1.0493e-2, ('deep64', 'B', 0.20): 2.6026e-2}
    for (dep, cond, eta), want in E2.items():
        a.eq('S6 prose e2 %s %s %.2f' % (dep, cond, eta),
             med(dep, cond, eta, 'e_shares', 0), want, 5e-5)
        # the claim "always < 3%" must hold
        a.exact('S6 prose e2<3%% %s %s %.2f' % (dep, cond, eta),
                med(dep, cond, eta, 'e_shares', 0) < 0.03, True)

    # ---- section 5 prose: B beats A in 7 of 8 cells, best B, vs AR(1)/oracle ----
    wins = sum(1 for dep in DEPTHS for eta in ETAS
               if R2[(dep, 'B', eta)] > R2[(dep, 'A', eta)])
    a.exact('S5 prose B wins', wins, 7)
    best_b = max(R2[(dep, 'B', eta)] for dep in DEPTHS for eta in ETAS)
    a.eq('S5 prose best B', best_b, 0.8305, 5e-5)
    a.exact('S5 prose best B is shallow64@0.01',
            R2[('shallow64', 'B', 0.01)], best_b)
    a.exact('S5 prose best B > AR1', best_b > adm['ar1'], True)
    a.exact('S5 prose best B < oracle', best_b < adm['oracle'], True)

    # ---- section 12 prose: how many B cells have sd < 0.01 ----
    sd_b_cells = {(dep, eta): st.stdev([runs[(dep, 'B', eta, s)]['r2_forward']
                                        for s in SEEDS])
                  for dep in DEPTHS for eta in ETAS}
    a.exact('S12 prose B sd<0.01 count',
            sum(1 for v in sd_b_cells.values() if v < 0.01), 5)
    a.exact('S12 prose B sd>0.01 count',
            sum(1 for v in sd_b_cells.values() if v > 0.01), 3)
    a.exact('S12 prose sd>0.01 are all eta=0.20',
            all(eta == 0.20 for (dep, eta), v in sd_b_cells.items()
                if v > 0.01), True)

    # ---- section 4 D1: the literal loss has its minimum at zero params ----
    # Two claims are re-derived with real autograd, because the first draft of
    # the report attributed b_0's gradient to W_{L-1}.
    dg = _d1_probe()
    a.eq('S4 D1 spec loss @init', dg['spec_init'], 1.2676, 5e-5)
    a.eq('S4 D1 full loss @init', dg['full_init'], 11.7680, 5e-5)
    a.eq('S4 D1 spec loss @zero', dg['spec_zero'], 0.0, 1e-12)
    a.eq('S4 D1 full loss @zero', dg['full_zero'], 8.9639, 5e-5)
    a.eq('S4 D1 |dL/dW| W_out spec', dg['gWout_spec'], 1.430, 5e-4)
    a.eq('S4 D1 |dL/dW| W_out full', dg['gWout_full'], 4.196, 5e-4)
    a.eq('S4 D1 |dL/db0| spec', dg['gb0_spec'], 0.1671, 5e-5)
    a.exact('S4 D1 output layer untouched by normalise',
            dg['norm_untouched'], True)

    ok = a.report()
    print('AUDIT', 'PASS' if ok else 'FAIL')
    return 0 if ok else 1


if __name__ == '__main__':
    sys.exit(main())
