"""Runtime policy and Shantui Scoop-law adapter."""
from __future__ import annotations

from math import isfinite

import numpy as np

from .config import OBFConfig
from .signals import ObservationEncoder, action_to_command, observation_from_state
from .world_model import LSTMMixtureWorldModel, require_torch, sample_mdn
from shantui_scoop import admittance


class PPOPolicy:
    """Lazy Stable-Baselines3 policy loader used by the ROS 2 node."""

    def __init__(self, world_model_path: str, policy_path: str,
                 *, config: OBFConfig | None = None):
        self.config = config or OBFConfig()
        try:
            from stable_baselines3 import PPO
        except ImportError as exc:
            raise RuntimeError("OBF PPO inference requires Stable-Baselines3") from exc
        require_torch()
        import torch
        checkpoint = torch.load(world_model_path, map_location="cpu", weights_only=False)
        self.world = LSTMMixtureWorldModel(hidden_size=self.config.hidden_size,
                                           mixtures=self.config.mixtures)
        self.world.load_state_dict(checkpoint["state_dict"])
        self.world.eval()
        self.policy = PPO.load(policy_path)
        self.encoder = ObservationEncoder(self.config)
        self.hidden = None
        self.last_action = np.zeros(3, dtype=np.float32)

    def reset(self):
        self.hidden = None
        self.last_action[:] = 0.

    def predict(self, observation, deterministic: bool = True) -> np.ndarray:
        import torch
        encoded = self.encoder.encode(observation)
        state = torch.as_tensor(encoded[None, None], dtype=torch.float32)
        action = torch.as_tensor(self.last_action[None, None], dtype=torch.float32)
        with torch.no_grad():
            output = self.world.step(state, action, self.hidden)
            predicted = sample_mdn(output, temperature=0.)[0]
            self.hidden = output.hidden
        h, c = self.hidden
        z = np.concatenate((predicted[:6].detach().numpy(), h[0, 0].numpy(),
                            c[0, 0].numpy())).astype(np.float32)
        next_action, _ = self.policy.predict(z, deterministic=deterministic)
        self.last_action = np.clip(np.asarray(next_action, dtype=np.float32), -1., 1.)
        return self.last_action.copy()


class OBFLaw:
    """Adapt the PPO action to the existing ``Scoop`` fill-law interface.

    The state machine continues to own phase transitions and interlocks.  This
    adapter only produces feed, lift-rate, and curl-rate during Cut and Fill.
    """

    def __init__(self, policy: PPOPolicy, *, config: OBFConfig | None = None):
        self.config = config or OBFConfig()
        self.policy = policy
        self.state = None
        self.action = np.zeros(3, dtype=np.float32)
        self._age = self.config.dt
        self.safe_mode = False
        self.request_breakout = False
        self.overload_limit = 60

    def reset(self):
        self.state = None
        self.action[:] = 0.
        self._age = self.config.dt
        self.safe_mode = False
        self.request_breakout = False
        self.policy.reset()

    def observe(self, measurement, scoop=None):
        self.state = observation_from_state(measurement, config=self.config)
        self._age += .01

    def __call__(self, advance, resistance, slip, stalled, filling):
        if self.state is None:
            raise RuntimeError("OBF law was called before receiving a YardState")
        if self._age >= self.config.dt:
            self.action = self.policy.predict(self.state)
            self._age = 0.
        speed, lift_target, curl_target = action_to_command(self.action, self.state,
                                                             config=self.config)
        feed = float(np.clip(speed, 0., .45))
        lift_rate = float(np.clip((lift_target - self.state.lift) / .01,
                                  0., self.config.policy_lift_rate_limit))
        curl_rate = float(np.clip((curl_target - self.state.tilt) / .01,
                                  0., self.config.policy_curl_rate_limit))
        baseline_engage, baseline_feed, baseline_lift, baseline_curl = admittance(
            advance, resistance, slip, stalled, filling)
        # The measured force is part of the paper state. Fade to the existing
        # force-feedback law before the electric-cylinder interlock trips.
        force_ratio = max(abs(self.state.tilt_force) / 90000.,
                          max(0., self.state.lift_force) / 90000.)
        shield = float(np.clip((force_ratio - .80) / .20, 0., 1.))
        if force_ratio >= .70 or slip > .25 or stalled:
            self.safe_mode = True
        if self.safe_mode and force_ratio >= .95:
            self.request_breakout = True
        if self.safe_mode:
            shield = 1.
        if shield:
            feed = (1. - shield) * feed + shield * baseline_feed
            lift_rate = (1. - shield) * lift_rate + shield * baseline_lift
            curl_rate = (1. - shield) * curl_rate + shield * baseline_curl
        if self.safe_mode:
            # Stop feeding and raise the bucket to leave the material face
            # before the AGX force interlock reaches its hard limit.
            feed = min(feed, .18)
            lift_rate = max(lift_rate, .060)
            curl_rate = max(curl_rate, .090)
        engage = bool(filling or advance > .30 or resistance > .12 or
                      slip > .20 or stalled or baseline_engage)
        if not all(isfinite(x) for x in (feed, lift_rate, curl_rate)):
            raise RuntimeError("OBF policy produced a non-finite command")
        return engage, feed, lift_rate, curl_rate


def load_law(world_model_path: str, policy_path: str, *, config: OBFConfig | None = None) -> OBFLaw:
    return OBFLaw(PPOPolicy(world_model_path, policy_path, config=config), config=config)
