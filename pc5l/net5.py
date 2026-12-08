'''5-layer PC network for instruction 14.

Architecture 20 -> 16 -> 16 -> 16 -> 16 -> 1, tanh on the four hidden layers,
linear readout.  Inference either descends the standard PC energy E or the
meta-PE objective J (a quadratic in the offsets delta = z - c from the frozen
feedforward path).  The weight update is always the standard PC energy rule.
'''
import math
import sys
from pathlib import Path

import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / 'pc'))
import step8_grow_ls as S8

DIMS = (20, 16, 16, 16, 16, 1)
ILR = 0.02
BS = 128
N_PARAMS = 1104 + 65


def smax(v):
    return float(torch.linalg.svdvals(v)[0])


def median(xs):
    xs = sorted(xs)
    n = len(xs)
    return xs[n // 2] if n % 2 else 0.5 * (xs[n // 2 - 1] + xs[n // 2])


class Net5:
    def __init__(self, seed, dims=DIMS):
        g = torch.Generator().manual_seed(seed + 7000)
        self.dims = tuple(dims)
        self.L = len(dims) - 1
        self.W = []
        self.b = []
        for l in range(1, self.L + 1):
            m, n = dims[l], dims[l - 1]
            self.W.append(torch.randn(m, n, generator=g) * math.sqrt(1.0 / n))
            self.b.append(torch.zeros(m))

    def params(self):
        d = {}
        for l in range(1, self.L + 1):
            d['W%d' % l] = self.W[l - 1]
            d['b%d' % l] = self.b[l - 1]
        return d

    def forward(self, x):
        h = x
        for l in range(1, self.L):
            h = torch.tanh(h @ self.W[l - 1].T + self.b[l - 1])
        return h @ self.W[self.L - 1].T + self.b[self.L - 1]

    def feedforward(self, x):
        L = self.L
        c = [x]
        a_c = [None]
        for l in range(1, L + 1):
            a = c[l - 1] @ self.W[l - 1].T + self.b[l - 1]
            a_c.append(a)
            c.append(torch.tanh(a) if l < L else a)
        fp = [None]
        for l in range(1, L + 1):
            fp.append((1.0 - c[l] ** 2) if l < L else torch.ones_like(a_c[l]))
        return c, a_c, fp

    def errors(self, z):
        e = [None] * (self.L + 1)
        for l in range(1, self.L + 1):
            a = z[l - 1] @ self.W[l - 1].T + self.b[l - 1]
            e[l] = z[l] - (torch.tanh(a) if l < self.L else a)
        return e

    def meta_parts(self, z, c, fp):
        L = self.L
        d = [None] + [z[l] - c[l] for l in range(1, L + 1)]
        r = [None] * (L + 1)
        for l in range(1, L):
            r[l] = d[l] - (d[l + 1] * fp[l + 1]) @ self.W[l]
        J = 0.5 * sum(float((r[l] ** 2).sum()) for l in range(1, L))
        return d, r, J / z[0].shape[0]

    def infer(self, x, y, T, meta, trace=None):
        L = self.L
        c, a_c, fp_c = self.feedforward(x)
        z = [x] + [c[l].clone() for l in range(1, L)] + [y.clone()]
        two_ilr = 2.0 * ILR

        def record(t):
            e = self.errors(z)
            parts = [float((e[l] ** 2).sum(1).mean()) for l in range(1, L + 1)]
            d, r, J = self.meta_parts(z, c, fp_c)
            num = torch.sqrt(sum((r[l] ** 2).sum() for l in range(1, L)))
            den = torch.sqrt(sum((d[l] ** 2).sum() for l in range(1, L)))
            trace.append([t, sum(parts), J, float(num / den)] + parts)

        if trace is not None:
            record(0)

        if meta:
            for t in range(1, T + 1):
                d, r, _ = self.meta_parts(z, c, fp_c)
                g = [None] * (L + 1)
                for l in range(1, L):
                    gl = r[l]
                    if l > 1:
                        gl = gl - (r[l - 1] @ self.W[l - 1].T) * fp_c[l]
                    g[l] = gl
                for l in range(1, L):
                    z[l] = z[l] - ILR * g[l]
                if trace is not None:
                    record(t)
        else:
            for t in range(1, T + 1):
                a = [None] * (L + 1)
                f = [None] * (L + 1)
                e = [None] * (L + 1)
                fp = [None] * (L + 1)
                for l in range(1, L + 1):
                    a[l] = z[l - 1] @ self.W[l - 1].T + self.b[l - 1]
                    f[l] = torch.tanh(a[l]) if l < L else a[l]
                    fp[l] = (1.0 - f[l] ** 2) if l < L else torch.ones_like(a[l])
                    e[l] = z[l] - f[l]
                g = [None] * (L + 1)
                for l in range(1, L):
                    g[l] = e[l] - (e[l + 1] * fp[l + 1]) @ self.W[l]
                for l in range(1, L):
                    z[l] = z[l] - two_ilr * g[l]
                if trace is not None:
                    record(t)
        return dict(z=z, c=c, a_c=a_c, fp_c=fp_c)

    def grads(self, x, y, T, meta):
        L = self.L
        s = self.infer(x, y, T, meta)
        z = s['z']
        n = x.shape[0]
        out = {}
        for l in range(1, L + 1):
            a = z[l - 1] @ self.W[l - 1].T + self.b[l - 1]
            if l < L:
                zh = torch.tanh(a)
                d = (z[l] - zh) * (1.0 - zh ** 2)
            else:
                d = y - a
            out['W%d' % l] = 2.0 * (d.T @ z[l - 1]) / n
            out['b%d' % l] = 2.0 * d.mean(0)
        return out

    def normalise(self):
        pre = []
        post = []
        for l in range(1, self.L + 1):
            W = self.W[l - 1]
            m, n = W.shape
            pre.append(smax(W))
            sw = float(W.std())
            if sw > 0.0:
                W.mul_(1.0 / ((math.sqrt(m) + math.sqrt(n)) * sw))
            post.append(smax(W))
        return pre, post


class Adam:
    def __init__(self, lr):
        self.lr = lr
        self.m = {}
        self.v = {}
        self.t = 0

    def step(self, params, grads):
        self.t += 1
        b1, b2, eps = 0.9, 0.999, 1e-8
        for name, p in params.items():
            g = grads[name]
            if name not in self.m:
                self.m[name] = torch.zeros_like(p)
                self.v[name] = torch.zeros_like(p)
            m, v = self.m[name], self.v[name]
            m.mul_(b1).add_(g, alpha=1.0 - b1)
            v.mul_(b2).addcmul_(g, g, value=1.0 - b2)
            upd = (m / (1.0 - b1 ** self.t)) / (
                (v / (1.0 - b2 ** self.t)).sqrt() + eps)
            p.add_(upd, alpha=self.lr)


def evaluate(net, xt, yt, xe, ye, px, py, T, meta):
    tr = S8.vr2(net, xt, yt)
    te = S8.vr2(net, xe, ye)
    with torch.no_grad():
        s = net.infer(px, py, T, meta)
        e = net.errors(s['z'])
        parts = [float((e[l] ** 2).sum(1).mean()) for l in range(1, net.L + 1)]
        _, _, J = net.meta_parts(s['z'], s['c'], s['fp_c'])
    return dict(train_r2=tr, test_r2=te, energy=sum(parts), jmeta=J, e=parts)


def pick_split():
    s = S8.build_split(0)
    return (s['xtr'], s['ytr'], s['xva'], s['yva'], s['xte'], s['yte'],
            s['bayes'])
