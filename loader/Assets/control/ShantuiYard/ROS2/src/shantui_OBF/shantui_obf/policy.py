"""Runtime policy and Shantui Scoop-law adapter."""
from __future__ import annotations

from math import isfinite

import numpy as np

from .config import OBFConfig
from .signals import ObservationEncoder, action_to_command, observation_from_state


class PPOPolicy:
    """Lazy Stable-Baselines3 policy loader used by the ROS 2 node."""

    def __init__(self, model_path: str, *, config: OBFConfig | None = None):
        self.config = config or OBFConfig()
        try:
            from stable_baselines3 import PPO
        except ImportError as exc:
            raise RuntimeError("OBF PPO inference requires Stable-Baselines3") from exc
        self.policy = PPO.load(model_path)
        self.encoder = ObservationEncoder(self.config)

    def predict(self, observation, deterministic: bool = True) -> np.ndarray:
        encoded = self.encoder.encode(observation)
        action, _ = self.policy.predict(encoded, deterministic=deterministic)
        return np.clip(np.asarray(action, dtype=np.float32), -1., 1.)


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

    def reset(self):
        self.state = None
        self.action[:] = 0.
        self._age = self.config.dt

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
        lift_rate = float(np.clip((lift_target - self.state.lift) / .01, 0., .09))
        curl_rate = float(np.clip((curl_target - self.state.tilt) / .01, 0., .14))
        engage = bool(filling or advance > .30 or resistance > .12 or
                      slip > .20 or stalled)
        if not all(isfinite(x) for x in (feed, lift_rate, curl_rate)):
            raise RuntimeError("OBF policy produced a non-finite command")
        return engage, feed, lift_rate, curl_rate


def load_law(model_path: str, *, config: OBFConfig | None = None) -> OBFLaw:
    return OBFLaw(PPOPolicy(model_path, config=config), config=config)
