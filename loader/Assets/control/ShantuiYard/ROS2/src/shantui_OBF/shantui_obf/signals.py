"""Signal and command mappings for the electric-cylinder Shantui loader."""
from dataclasses import dataclass
from math import isfinite
from typing import Iterable

import numpy as np

from .config import OBFConfig


@dataclass(frozen=True)
class OBFObservation:
    """Six-dimensional state used by the paper's world model.

    ``tilt_force`` is the curl-cylinder force.  ``lift_force`` is the mean of
    the left and right lift-cylinder forces.  The sixth signal is wheel speed,
    which keeps the paper's six-dimensional state without inventing a separate
    traction-torque sensor for the electric-cylinder prototype.
    """

    tilt: float
    lift: float
    tilt_force: float
    lift_force: float
    speed: float
    wheel_speed: float

    def as_array(self) -> np.ndarray:
        return np.asarray((self.tilt, self.lift, self.tilt_force,
                           self.lift_force, self.speed, self.wheel_speed),
                          dtype=np.float32)


@dataclass(frozen=True)
class OBFAction:
    """Normalized actions in the paper's [-1, 1] action convention."""

    tilt: float
    lift: float
    speed: float

    def as_array(self) -> np.ndarray:
        return np.asarray((self.tilt, self.lift, self.speed), dtype=np.float32)


class ObservationEncoder:
    """Bounded affine transform used by both training and runtime inference."""

    def __init__(self, config: OBFConfig | None = None):
        self.config = config or OBFConfig()
        self.low = np.asarray((-0.15, -0.08, -120000., 0.,
                               -self.config.speed_limit_mps, -1.8), dtype=np.float32)
        self.high = np.asarray((0.115, 0.10, 120000., 160000.,
                                self.config.speed_limit_mps, 1.8), dtype=np.float32)

    def encode(self, observation: OBFObservation | Iterable[float]) -> np.ndarray:
        values = observation.as_array() if isinstance(observation, OBFObservation) else np.asarray(observation, dtype=np.float32)
        if values.shape != (6,) or not np.all(np.isfinite(values)):
            raise ValueError("OBF observation must contain six finite values")
        return np.clip(2. * (values - self.low) / (self.high - self.low) - 1., -1., 1.)

    def decode(self, values: Iterable[float]) -> OBFObservation:
        encoded = np.asarray(values, dtype=np.float32)
        if encoded.shape != (6,) or not np.all(np.isfinite(encoded)):
            raise ValueError("Encoded OBF observation must contain six finite values")
        raw = self.low + .5 * (np.clip(encoded, -1., 1.) + 1.) * (self.high - self.low)
        return OBFObservation(*map(float, raw))


def observation_from_state(state, *, config: OBFConfig | None = None) -> OBFObservation:
    """Map a YardState-like object to the OBF state.

    The fallback for an older CSV or message without ``curl_n`` uses the mean
    lift force.  Current YardState messages contain ``curl_n`` and use it as
    the tilt-cylinder signal.
    """
    curl_force = float(getattr(state, "curl_n", 0.0))
    lift_force = .5 * (float(getattr(state, "left_n", 0.0)) +
                       float(getattr(state, "right_n", 0.0)))
    values = (float(state.curl), float(state.lift), curl_force, lift_force,
              float(state.speed), float(getattr(state, "wheel_speed", state.speed)))
    if not all(isfinite(v) for v in values):
        raise ValueError("YardState contains non-finite OBF signals")
    return OBFObservation(*values)


def action_to_command(action: Iterable[float], current: OBFObservation,
                      *, config: OBFConfig | None = None) -> tuple[float, float, float]:
    """Convert normalized policy output to speed and electric-cylinder targets.

    The returned tuple is ``speed, lift_target, curl_target`` and can be fed
    through the existing Shantui command path after its normal safety limits.
    Cylinder targets are integrated for one paper sample, so a policy cannot
    teleport an actuator between two observations.
    """
    cfg = config or OBFConfig()
    values = np.asarray(tuple(action), dtype=np.float32)
    if values.shape != (3,) or not np.all(np.isfinite(values)):
        raise ValueError("OBF action must contain three finite values")
    values = np.clip(values, -1., 1.)
    curl = np.clip(current.tilt + float(values[0]) * cfg.curl_rate_mps * cfg.dt,
                   cfg.command_curl_low, cfg.command_curl_high)
    lift = np.clip(current.lift + float(values[1]) * cfg.lift_rate_mps * cfg.dt,
                   cfg.command_lift_low, cfg.command_lift_high)
    speed = float(values[2]) * cfg.command_speed_limit_mps
    return speed, float(lift), float(curl)
