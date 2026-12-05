"""Evaluate a cached expert checkpoint with greedy rollouts."""

from __future__ import annotations

import argparse
from pathlib import Path

import gymnasium as gym
import torch

from smgrnn.expert import QNet, _greedy_return


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("ckpt", help="path to <Env>_seed<N>.pt")
    ap.add_argument("--episodes", type=int, default=10)
    args = ap.parse_args(argv)

    ckpt = torch.load(args.ckpt, map_location="cpu", weights_only=False)
    net = QNet(ckpt["obs_dim"], ckpt["n_act"], ckpt["hidden"])
    net.load_state_dict(ckpt["state_dict"])
    net.eval()

    env_name = Path(args.ckpt).stem.rsplit("_seed", 1)[0]
    env = gym.make(env_name)
    ret = _greedy_return(net, env, episodes=args.episodes)
    env.close()
    print(f"{env_name}: greedy_return({args.episodes} ep) = {ret:.1f}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
