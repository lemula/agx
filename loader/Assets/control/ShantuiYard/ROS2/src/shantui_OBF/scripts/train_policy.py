#!/usr/bin/env python3
"""Train PPO inside the LSTM-MDN dream environment."""
from argparse import ArgumentParser
from pathlib import Path

from shantui_obf.config import OBFConfig
from shantui_obf.dataset import load_dataset
from shantui_obf.dream_env import DreamBucketEnv
from shantui_obf.world_model import LSTMMixtureWorldModel, require_torch


def expert_policy_inputs(model, trajectories, config):
    """Create z_t=(x_hat,h,c) targets for optional imitation warm-start."""
    import torch
    from shantui_obf.world_model import sample_mdn
    features, actions = [], []
    model.eval()
    with torch.no_grad():
        for trajectory in trajectories:
            prime = min(max(4, int(len(trajectory.observations) * config.prime_fraction)),
                        len(trajectory.observations) - 1)
            hidden = None
            for index in range(prime):
                obs = torch.as_tensor(trajectory.observations[index:index + 1][None], dtype=torch.float32)
                act = torch.as_tensor(trajectory.actions[index:index + 1][None], dtype=torch.float32)
                hidden = model.step(obs, act, hidden).hidden
            state = torch.as_tensor(trajectory.observations[prime][None, None], dtype=torch.float32)
            for index in range(prime, len(trajectory.observations) - 1):
                h, c = hidden
                features.append(torch.cat((state[0, 0], h[0, 0], c[0, 0])).cpu())
                expert = torch.as_tensor(trajectory.actions[index], dtype=torch.float32)
                actions.append(expert)
                output = model.step(state, expert[None, None], hidden)
                hidden = output.hidden
                state = sample_mdn(output, temperature=0.)[0, :6][None, None]
    return torch.stack(features), torch.stack(actions)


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
    parser.add_argument("--bc-epochs", type=int, default=0,
                        help="optional expert-action warm start before PPO")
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
    if args.bc_epochs > 0:
        features, actions = expert_policy_inputs(model, load_dataset(args.dataset), config)
        optimizer = torch.optim.Adam(policy.policy.parameters(), lr=1e-3)
        policy.policy.train()
        for epoch in range(args.bc_epochs):
            optimizer.zero_grad(set_to_none=True)
            tensor, _ = policy.policy.obs_to_tensor(features.numpy())
            latent_pi, _ = policy.policy.mlp_extractor(tensor)
            # SB3's default Gaussian policy exposes the action mean directly
            # and clips it to the Box bounds in ``predict``.  Match that
            # runtime path during warm-start instead of applying tanh here.
            predicted = policy.policy.action_net(latent_pi).clamp(-1., 1.)
            loss = ((predicted - actions.to(predicted.device)) ** 2).mean()
            loss.backward()
            optimizer.step()
            if epoch == 0 or (epoch + 1) % max(1, args.bc_epochs // 5) == 0:
                print(f"bc_epoch={epoch + 1} loss={float(loss.detach()):.6f}")
        policy.policy.eval()
    policy.learn(total_timesteps=args.timesteps)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    policy.save(args.output)
    print(f"saved PPO policy to {args.output}")


if __name__ == "__main__":
    main()
