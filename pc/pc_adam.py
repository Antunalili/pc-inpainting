"""Fair PC training: use the SAME Adam optimizer as BP.

The PC literature's claim is that local prediction-error signals approximate
the BP gradient. So the fair comparison is: identical optimizer (Adam),
identical architecture and step budget; only the gradient SOURCE differs
(local errors vs global backprop). Adam's per-parameter scaling also removes
the narrow-bottleneck collapse that hand-written GD suffered from.

Gradients fed to Adam are the PC energy-descent directions:
  dW1 = -(2/N) d1^T x        (d1 = e1 * relu'(z1))
  dW2 = -(2/N) d2^T r1       (d2 = e2 * relu'(z2))
  dW3 = -(2/N) e3^T r2
  db  = -(2/N) mean(...)
(the negative sign because PC updates W += lr * direction, Adam does p -= lr*g)
"""

import torch
import torch.nn as nn
import torch.nn.functional as F

from pc_transfer3 import make_batch, eval_acc, BS, ALL, DIM, H1, N_CLASSES_A


class PCAdam:
    def __init__(self, seed, h2):
        g = torch.Generator().manual_seed(seed + 7000)
        self.W1 = nn.Parameter(torch.randn(H1, DIM, generator=g) * (2.0 / DIM) ** 0.5)
        self.b1 = nn.Parameter(torch.zeros(H1))
        self.W2 = nn.Parameter(torch.randn(h2, H1, generator=g) * (2.0 / H1) ** 0.5)
        self.b2 = nn.Parameter(torch.zeros(h2))
        self.W3 = nn.Parameter(torch.randn(N_CLASSES_A, h2, generator=g) * (2.0 / h2) ** 0.5)
        self.b3 = nn.Parameter(torch.zeros(N_CLASSES_A))
        self.params = [self.W1, self.b1, self.W2, self.b2, self.W3, self.b3]

    @staticmethod
    def relu_deriv(z):
        return (z > 0).float()

    @torch.no_grad()
    def infer(self, x, y=None, T=24, lr=0.15):
        r1 = F.relu(x @ self.W1.T + self.b1)
        r2 = F.relu(r1 @ self.W2.T + self.b2)
        r3 = r2 @ self.W3.T + self.b3
        for _ in range(T):
            z1 = x @ self.W1.T + self.b1
            z2 = r1 @ self.W2.T + self.b2
            e1 = r1 - F.relu(z1)
            e2 = r2 - F.relu(z2)
            r3 = (r2 @ self.W3.T + self.b3) if y is None else y
            e3 = r3 - (r2 @ self.W3.T + self.b3)
            g1 = e1 - (self.relu_deriv(z2) * e2) @ self.W2
            g2 = e2 - e3 @ self.W3
            r1 = r1 - 2 * lr * g1
            r2 = r2 - 2 * lr * g2
        z1 = x @ self.W1.T + self.b1
        z2 = r1 @ self.W2.T + self.b2
        e1 = r1 - F.relu(z1)
        e2 = r2 - F.relu(z2)
        r3 = (r2 @ self.W3.T + self.b3) if y is None else y
        e3 = r3 - (r2 @ self.W3.T + self.b3)
        return r1, r2, r3, (e1, e2, e3), (z1, z2)

    def learn(self, x, y, opt, T=24, inf_lr=0.15):
        r1, r2, r3, (e1, e2, e3), (z1, z2) = self.infer(x, y, T=T, lr=inf_lr)
        N = x.size(0)
        d1 = e1 * self.relu_deriv(z1)
        d2 = e2 * self.relu_deriv(z2)
        self.W1.grad = -(2 * (d1.T @ x) / N)
        self.b1.grad = -(2 * d1.mean(0))
        self.W2.grad = -(2 * (d2.T @ r1) / N)
        self.b2.grad = -(2 * d2.mean(0))
        self.W3.grad = -(2 * (e3.T @ r2) / N)
        self.b3.grad = -(2 * e3.mean(0))
        opt.step()
        opt.zero_grad()

    @torch.no_grad()
    def feats(self, x):
        _, r2, _, _, _ = self.infer(x, None)
        return r2

    @torch.no_grad()
    def forward(self, x):
        _, _, r3, _, _ = self.infer(x, None)
        return r3


def train_pc_adam(seed, h2, steps=3000, lr=1e-3):
    net = PCAdam(seed, h2)
    opt = torch.optim.Adam(net.params, lr=lr)
    g = torch.Generator().manual_seed(seed + 1000)
    for _ in range(steps):
        x, pa, pc = make_batch(ALL, BS, g)
        net.learn(x, F.one_hot(pa + pc, N_CLASSES_A).float(), opt)
    return net


def density(net):
    gx = torch.Generator().manual_seed(77)
    x, pa, pc = make_batch(ALL, 1000, gx)
    _, r2, _, _, _ = net.infer(x, None)
    return (r2 > 0).float().mean().item(), r2.norm(dim=1).mean().item()
