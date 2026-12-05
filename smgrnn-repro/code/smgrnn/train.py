"""Online policy distillation for SMGrNN (Sec. III-E / IV-A)."""

from __future__ import annotations

import csv
import json
import os
import time

import numpy as np
import torch
import torch.nn.functional as F

from .config import CONV_THRESHOLD, SPMConfig
from .graph import SMGrNN


def distill(env_id: str, expert, seed: int, episodes: int, cfg: SPMConfig,
            out_dir: str, device: str = "cpu", log=print,
            log_every: int = 10) -> dict:
    import gymnasium as gym

    os.makedirs(out_dir, exist_ok=True)
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)

    env = gym.make(env_id)
    obs_dim = int(np.prod(env.observation_space.shape))
    n_act = int(env.action_space.n)
    net = SMGrNN(obs_dim, n_act, cfg, seed=seed, device=device)

    threshold = CONV_THRESHOLD.get(env_id)
    conv_episode = None
    returns: list[float] = []
    rows: list[dict] = []
    t0 = time.time()

    for ep in range(1, episodes + 1):
        net.episode = ep
        obs, _ = env.reset(seed=seed * 100_000 + ep)
        obs_t = torch.as_tensor(obs, dtype=torch.float32, device=device)
        state = net.zero_state()
        ep_ret, ep_len, done = 0.0, 0, False
        ep_loss = 0.0
        if cfg.update_unit == "episode":
            net.W.grad = None            # accumulate gradients over the episode
        ep_t0 = time.time()

        while not done:
            logits, state = net.forward(obs_t, state)
            action = int(logits.argmax().item())
            with torch.no_grad():
                target = int(expert(obs_t.unsqueeze(0)).argmax().item())

            loss = F.cross_entropy(logits.unsqueeze(0),
                                   torch.tensor([target], device=device))
            if cfg.update_unit == "step":
                net.W.grad = None
            ep_loss += float(loss.detach())
            loss.backward()

            if cfg.update_unit == "step":
                w_before = net.W.detach().clone()
                net.adam_update(net.W.grad)
                dw = net.W.detach() - w_before
                # T counts weight updates: one window sample per step.
                net.record_dw(dw)
                if cfg.spm_unit == "step":
                    net.spm_step()

            obs, r, term, trunc, _ = env.step(action)
            obs_t = torch.as_tensor(obs, dtype=torch.float32, device=device)
            ep_ret += float(r)
            ep_len += 1
            done = term or trunc

        if cfg.update_unit == "episode":
            w_before = net.W.detach().clone()
            grad = net.W.grad if net.W.grad is not None else torch.zeros_like(net.W)
            net.adam_update(grad)
            dw = net.W.detach() - w_before
            net.W.grad = None
            net.record_dw(dw)
            net.spm_step()
        elif cfg.spm_unit == "episode":
            net.spm_step()

        returns.append(ep_ret)
        if conv_episode is None and threshold is not None and ep_ret >= threshold:
            conv_episode = ep

        snap = net.snapshot()
        row = {
            "episode": ep,
            "return": ep_ret,
            "length": ep_len,
            "hidden_nodes": snap["hidden_nodes"],
            "edges": snap["edges"],
            "spm_op": "prune" if net.spm_t % cfg.s == 0 else "grow",
            "criterion_inserts": snap["criterion_inserts"],
            "random_edges": snap["random_edges"],
            "pruned_edges": snap["pruned_edges"],
            "orphans": snap["orphans"],
            "train_loss": round(ep_loss / max(1, ep_len), 6),
            "prune_immature_skips": snap["prune_immature_skips"],
            "episode_time_s": round(time.time() - ep_t0, 3),
        }
        rows.append(row)

        if ep % log_every == 0 or ep == 1:
            log(f"[distill] {env_id} seed={seed} ep={ep}/{episodes} "
                f"ret={ep_ret:.1f} len={ep_len} hidden={snap['hidden_nodes']} "
                f"edges={snap['edges']} elapsed={time.time() - t0:.0f}s")

    env.close()
    elapsed = time.time() - t0
    # Eq.(3) ratio on the population the rule actually sees at the end.
    net.final_median_ratio = net.final_criterion_median()
    q = max(1, episodes // 4)
    late_return = float(np.mean(returns[-q:]))

    # Alternative convergence definition: first episode from which the next
    # 20 episodes average above the threshold (guards against lucky spikes).
    sustained_conv = None
    if threshold is not None and len(returns) > 20:
        for i in range(len(returns) - 20):
            if float(np.mean(returns[i:i + 20])) >= threshold:
                sustained_conv = i + 1
                break

    with open(os.path.join(out_dir, "episodes.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)

    summary = {
        "env": env_id,
        "seed": seed,
        "episodes": episodes,
        "final_hidden_nodes": int(net.n_hidden()),
        "final_total_nodes": int(net.active.sum()),
        "max_nodes": int(cfg.max_nodes),
        "max_nodes_hit": bool(int(net.active.sum()) >= cfg.max_nodes),
        "final_edges": int(net.n_edges()),
        "conv_episode": conv_episode,
        "sustained_conv_episode": sustained_conv,
        "conv_threshold": threshold,
        "late_return": late_return,
        "train_time_s": round(elapsed, 2),
        "config": cfg.to_dict(),
        "spm_ops": dict(net.ops),
        "insertion_stats": net.insertion_stats(),
    }
    if net.insert_log:
        with open(os.path.join(out_dir, "insertions.csv"), "w",
                  newline="") as f:
            w2 = csv.DictWriter(f, fieldnames=list(net.insert_log[0].keys()))
            w2.writeheader()
            w2.writerows(net.insert_log)

    with open(os.path.join(out_dir, "summary.json"), "w") as f:
        json.dump(summary, f, indent=2)
    log(f"[distill] done seed={seed} hidden={summary['final_hidden_nodes']} "
        f"edges={summary['final_edges']} late_return={late_return:.1f} "
        f"conv={conv_episode} time={elapsed:.0f}s")
    return summary
