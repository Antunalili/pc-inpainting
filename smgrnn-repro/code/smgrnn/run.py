"""CLI: train the DQN expert (cached) then distill into SMGrNN."""

from __future__ import annotations

import argparse
import json
import os
import sys
import time

import torch

from .config import SPMConfig
from .expert import train_expert, QNet
from .train import distill


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--env", default="CartPole-v1")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--episodes", type=int, default=150)
    ap.add_argument("--expert-steps", type=int, default=30_000)
    ap.add_argument("--out", default="logs/smoke")
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--max-nodes", type=int, default=256)
    ap.add_argument("--spm-unit", default="step", choices=["episode", "step"])
    ap.add_argument("--update-unit", default="step", choices=["episode", "step"])
    ap.add_argument("--log-every", type=int, default=10)
    ap.add_argument("--threads", type=int, default=0)
    ap.add_argument("--theta-var", type=float, default=None)
    ap.add_argument("--no-maturity-gate", dest="maturity_gate",
                    action="store_false", default=True)
    ap.add_argument("--crit-norm", default="w", choices=["w", "mu"])
    args = ap.parse_args(argv)

    n_threads = args.threads if args.threads > 0 else max(1, os.cpu_count() or 1)
    torch.set_num_threads(n_threads)
    os.makedirs(args.out, exist_ok=True)

    def log(msg):
        print(msg, flush=True)

    run_dir = os.path.join(args.out, f"{args.env}_seed{args.seed}")
    os.makedirs(run_dir, exist_ok=True)

    # ---- expert (train once, cache per env+seed) -------------------------
    exp_path = os.path.join(args.out, "experts", f"{args.env}_seed{args.seed}.pt")
    os.makedirs(os.path.dirname(exp_path), exist_ok=True)
    if os.path.exists(exp_path):
        ckpt = torch.load(exp_path, map_location=args.device, weights_only=False)
        expert = QNet(ckpt["obs_dim"], ckpt["n_act"], ckpt["hidden"]).to(args.device)
        expert.load_state_dict(ckpt["state_dict"])
        expert.eval()
        for p in expert.parameters():
            p.requires_grad_(False)
        log(f"[expert] loaded cache {exp_path} (greedy_return={ckpt.get('return')})")
    else:
        t0 = time.time()
        expert = train_expert(args.env, args.seed, args.expert_steps,
                              device=args.device, log=log)
        import gymnasium as gym
        from .expert import _greedy_return
        eval_env = gym.make(args.env)
        expert_ret = _greedy_return(expert, eval_env, episodes=10)
        eval_env.close()
        torch.save({
            "state_dict": expert.state_dict(),
            "obs_dim": expert.fc1.in_features,
            "n_act": expert.fc2.out_features,
            "hidden": expert.fc1.out_features,
            "return": expert_ret,
        }, exp_path)
        log(f"[expert] cached to {exp_path} (greedy_return={expert_ret:.1f}, "
            f"{time.time() - t0:.0f}s)")

    # ---- student ---------------------------------------------------------
    cfg = SPMConfig(max_nodes=args.max_nodes, spm_unit=args.spm_unit,
                    update_unit=args.update_unit,
                    maturity_gate=args.maturity_gate,
                    crit_norm=args.crit_norm)
    if args.theta_var is not None:
        cfg.theta_var = args.theta_var
    summary = distill(args.env, expert, args.seed, args.episodes, cfg,
                      run_dir, device=args.device, log=log,
                      log_every=args.log_every)
    summary["code_source"] = "reimplementation from Sec. III (no official repo found)"
    with open(os.path.join(run_dir, "summary.json"), "w") as f:
        json.dump(summary, f, indent=2)
    log(json.dumps({k: summary[k] for k in
                    ("env", "seed", "final_hidden_nodes", "final_edges",
                     "conv_episode", "late_return", "train_time_s")}, indent=2))


if __name__ == "__main__":
    sys.exit(main())
