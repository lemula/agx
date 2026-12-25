"""Gymnasium dream environment driven by a trained LSTM-MDN world model."""
from __future__ import annotations

import numpy as np

from .config import OBFConfig
from .dataset import Trajectory
from .world_model import LSTMMixtureWorldModel, require_torch, sample_mdn

try:
    import gymnasium as gym
    from gymnasium import spaces
except ImportError:
    gym = None
    spaces = None


class DreamBucketEnv(gym.Env if gym is not None else object):
    """Fast surrogate for Loading, with priming and sparse terminal reward."""

    metadata = {"render_modes": []}

    def __init__(self, model: LSTMMixtureWorldModel, trajectories: list[Trajectory],
                 config: OBFConfig | None = None, *, temperature: float | None = None,
                 seed: int | None = None):
        require_torch()
        if gym is None:
            raise RuntimeError("Dream training requires Gymnasium. Install requirements-obf.txt")
        if not trajectories:
            raise ValueError("Dream environment needs at least one priming trajectory")
        self.model = model
        self.trajectories = trajectories
        self.config = config or OBFConfig()
        self.temperature = self.config.temperature if temperature is None else temperature
        self.rng = np.random.default_rng(seed)
        self.action_space = spaces.Box(-1., 1., shape=(3,), dtype=np.float32)
        # z_t = (x_hat_t, h_t, c_t), as in the paper.
        self.observation_space = spaces.Box(-np.inf, np.inf,
                                             shape=(6 + 2 * self.config.hidden_size,),
                                             dtype=np.float32)
        self._hidden = None
        self._state = None
        self._mass = 0.
        self._step = 0

    def _agent_state(self):
        h, c = self._hidden
        return np.concatenate((self._state, h[0, 0].detach().cpu().numpy(),
                               c[0, 0].detach().cpu().numpy())).astype(np.float32)

    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)
        if seed is not None:
            self.rng = np.random.default_rng(seed)
        trajectory = self.trajectories[int(self.rng.integers(len(self.trajectories)))]
        prime = max(4, int(len(trajectory.observations) * self.config.prime_fraction))
        prime = min(prime, len(trajectory.observations) - 1)
        device = next(self.model.parameters()).device
        self.model.eval()
        self._hidden = None
        with __import__("torch").no_grad():
            for index in range(prime):
                obs = __import__("torch").as_tensor(trajectory.observations[index:index + 1],
                                                     dtype=__import__("torch").float32, device=device)
                act = __import__("torch").as_tensor(trajectory.actions[index:index + 1],
                                                     dtype=__import__("torch").float32, device=device)
                output = self.model.step(obs, act, self._hidden)
                self._hidden = output.hidden
            self._state = trajectory.observations[prime].astype(np.float32).copy()
        self._mass = 0.
        self._step = 0
        return self._agent_state(), {"prime_steps": prime}

    def step(self, action):
        import torch
        action = np.asarray(action, dtype=np.float32).reshape(1, 1, 3)
        action = np.clip(action, -1., 1.)
        state = torch.as_tensor(self._state[None, None], dtype=torch.float32)
        command = torch.as_tensor(action, dtype=torch.float32)
        with torch.no_grad():
            output = self.model.step(state, command, self._hidden)
            sample = sample_mdn(output, self.temperature)[0]
            self._hidden = output.hidden
        self._state = sample[:6].cpu().numpy().astype(np.float32)
        self._mass = float(sample[6].cpu()) * self.config.target_mass_kg
        self._step += 1
        terminated = self._step >= self.config.horizon
        reward = float(min(max(self._mass / self.config.target_mass_kg, 0.), 1.)) if terminated else 0.
        info = {"mass_kg": self._mass, "step": self._step}
        return self._agent_state(), reward, terminated, False, info
