#!/usr/bin/env python3
"""Train PPO inside the LSTM-MDN dream environment."""
from argparse import ArgumentParser
from pathlib import Path

from shantui_obf.config import OBFConfig
from shantui_obf.dataset import load_dataset
from shantui_obf.dream_env import DreamBucketEnv
from shantui_obf.world_model import LSTMMixtureWorldModel, require_torch


def main():
    require_torch()
    import torch
    try:
        from stable_baselines3 import PPO
    except ImportError as exc:
        raise RuntimeError("PPO training requires Stable-Baselines3") from exc

    parser = ArgumentParser()
    parser.add_argument("world_model", type=Path)
    parser.add_argument("dataset", type=Path)
    parser.add_argument("--output", type=Path, default=Path("models/obf_policy"))
    parser.add_argument("--timesteps", type=int, default=300_000)
    parser.add_argument("--seed", type=int, default=1173)
    args = parser.parse_args()
    config = OBFConfig()
    checkpoint = torch.load(args.world_model, map_location="cpu", weights_only=False)
    model = LSTMMixtureWorldModel(hidden_size=config.hidden_size, mixtures=config.mixtures)
    model.load_state_dict(checkpoint["state_dict"])
    env = DreamBucketEnv(model, load_dataset(args.dataset), config, seed=args.seed)
    policy = PPO("MlpPolicy", env, gamma=.99, learning_rate=1e-5,
                 gae_lambda=.95, clip_range=.2, ent_coef=.01, n_epochs=10,
                 batch_size=64, n_steps=512, vf_coef=.5, max_grad_norm=.5,
                 policy_kwargs={"net_arch": {"pi": [64], "vf": [64]}},
                 seed=args.seed, verbose=1)
    policy.learn(total_timesteps=args.timesteps)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    policy.save(args.output)
    print(f"saved PPO policy to {args.output}")


if __name__ == "__main__":
    main()
