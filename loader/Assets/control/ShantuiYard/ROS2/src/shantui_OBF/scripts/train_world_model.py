#!/usr/bin/env python3
"""Train the LSTM-MDN world model on collected expert trajectories."""
from argparse import ArgumentParser
from pathlib import Path

import numpy as np

from shantui_obf.config import OBFConfig
from shantui_obf.dataset import load_dataset
from shantui_obf.world_model import LSTMMixtureWorldModel, mdn_loss, require_torch


def main():
    require_torch()
    import torch

    parser = ArgumentParser()
    parser.add_argument("dataset", type=Path)
    parser.add_argument("--output", type=Path, default=Path("models/obf_world.pt"))
    parser.add_argument("--epochs", type=int, default=300)
    parser.add_argument("--learning-rate", type=float, default=1e-3)
    parser.add_argument("--seed", type=int, default=1173)
    args = parser.parse_args()
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    config = OBFConfig()
    trajectories = load_dataset(args.dataset)
    model = LSTMMixtureWorldModel(hidden_size=config.hidden_size, mixtures=config.mixtures)
    optimizer = torch.optim.Adam(model.parameters(), lr=args.learning_rate)
    history = []
    model.train()
    for epoch in range(args.epochs):
        losses = []
        for trajectory in trajectories:
            if len(trajectory.observations) < 3:
                continue
            obs = torch.as_tensor(trajectory.observations[:-1], dtype=torch.float32)[None]
            act = torch.as_tensor(trajectory.actions[:-1], dtype=torch.float32)[None]
            target = torch.zeros((1, len(obs[0]), 7), dtype=torch.float32)
            target[..., :6] = torch.as_tensor(trajectory.observations[1:], dtype=torch.float32)[None]
            target[..., 6] = float(trajectory.final_mass_kg / config.target_mass_kg)
            terminal = torch.zeros((1, len(obs[0])), dtype=torch.bool)
            terminal[:, -1] = True
            optimizer.zero_grad(set_to_none=True)
            loss = mdn_loss(model(obs, act), target, terminal)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), .5)
            optimizer.step()
            losses.append(float(loss.detach()))
        mean_loss = float(np.mean(losses)) if losses else float("nan")
        history.append(mean_loss)
        if epoch == 0 or (epoch + 1) % max(1, args.epochs // 10) == 0:
            print(f"epoch={epoch + 1} loss={mean_loss:.5f}")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"config": config.__dict__, "state_dict": model.state_dict(),
                "loss": history[-1], "epochs": args.epochs}, args.output)
    print(f"saved world model to {args.output}")


if __name__ == "__main__":
    main()
