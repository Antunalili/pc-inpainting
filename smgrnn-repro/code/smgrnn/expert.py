"""DQN-style expert used for policy distillation (Sec. IV-A1).

Paper gives: single hidden layer ReLU MLP with 2048 units, Adam 1e-3,
gamma 0.99, epsilon-greedy, replay 10k, batch 64, update every 4 env steps.
It does NOT give total steps, epsilon schedule, or target-sync period, so
those are explicit assumptions in config.EXPERT_CONFIG.
"""

from __future__ import annotations

import time
from collections import deque

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from .config import EXPERT_CONFIG


class QNet(nn.Module):
    def __init__(self, obs_dim: int, n_act: int, hidden: int = 2048):
        super().__init__()
        self.fc1 = nn.Linear(obs_dim, hidden)
        self.fc2 = nn.Linear(hidden, n_act)

    def forward(self, x):
        return self.fc2(F.relu(self.fc1(x)))


def _greedy_return(policy, env, episodes=5):
    total = 0.0
    for _ in range(episodes):
        obs, _ = env.reset()
        done = False
        while not done:
            with torch.no_grad():
                a = int(policy(torch.as_tensor(obs, dtype=torch.float32).unsqueeze(0)).argmax())
            obs, r, term, trunc, _ = env.step(a)
            total += r
            done = term or trunc
    return total / episodes


def train_expert(env_id: str, seed: int, steps: int = 30_000,
                 device: str = "cpu", log=print) -> QNet:
    import gymnasium as gym

    cfg = dict(EXPERT_CONFIG)
    t0 = time.time()
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)

    env = gym.make(env_id)
    obs_dim = int(np.prod(env.observation_space.shape))
    n_act = int(env.action_space.n)

    q = QNet(obs_dim, n_act, cfg["hidden"]).to(device)
    target = QNet(obs_dim, n_act, cfg["hidden"]).to(device)
    target.load_state_dict(q.state_dict())
    opt = torch.optim.Adam(q.parameters(), lr=cfg["lr"])
    buf = deque(maxlen=cfg["buffer"])

    obs, _ = env.reset(seed=seed)
    eps_hi, eps_lo = cfg["eps_start"], cfg["eps_end"]
    eps_decay = max(1, steps // 2)
    best, best_state = -1e9, None

    for step in range(1, steps + 1):
        eps = max(eps_lo, eps_hi - (eps_hi - eps_lo) * step / eps_decay)
        if rng.random() < eps:
            a = int(rng.integers(n_act))
        else:
            with torch.no_grad():
                a = int(q(torch.as_tensor(obs, dtype=torch.float32, device=device)
                          .unsqueeze(0)).argmax())
        nxt, r, term, trunc, _ = env.step(a)
        buf.append((obs, a, r, nxt, float(term)))
        obs = nxt
        if term or trunc:
            obs, _ = env.reset()

        if len(buf) >= cfg["batch"] and step % cfg["update_every"] == 0:
            idx = rng.integers(0, len(buf), size=cfg["batch"])
            batch = [buf[k] for k in idx]
            s = torch.as_tensor(np.array([b[0] for b in batch]), dtype=torch.float32, device=device)
            a_b = torch.as_tensor([b[1] for b in batch], dtype=torch.int64, device=device)
            r_b = torch.as_tensor([b[2] for b in batch], dtype=torch.float32, device=device)
            s2 = torch.as_tensor(np.array([b[3] for b in batch]), dtype=torch.float32, device=device)
            d_b = torch.as_tensor([b[4] for b in batch], dtype=torch.float32, device=device)
            with torch.no_grad():
                q2 = target(s2).max(dim=1).values
                y = r_b + cfg["gamma"] * (1.0 - d_b) * q2
            loss = F.mse_loss(q(s).gather(1, a_b.unsqueeze(1)).squeeze(1), y)
            opt.zero_grad()
            loss.backward()
            opt.step()

        if step % cfg["target_sync"] == 0:
            target.load_state_dict(q.state_dict())

        if step % max(cfg["target_sync"], 1) == 0 or step == steps:
            ret = _greedy_return(q, env)
            if ret > best:
                best = ret
                best_state = {k: v.detach().clone() for k, v in q.state_dict().items()}
            log(f"[expert] {env_id} seed={seed} step={step} eps={eps:.3f} "
                f"greedy_return={ret:.1f} best={best:.1f} "
                f"elapsed={time.time() - t0:.0f}s")

    env.close()
    if best_state is not None:
        q.load_state_dict(best_state)
    q.eval()
    for p in q.parameters():
        p.requires_grad_(False)
    log(f"[expert] done best_greedy_return={best:.1f} total={time.time() - t0:.0f}s")
    return q
