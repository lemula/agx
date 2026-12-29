"""Causal nominal response for the 100 Hz Shantui measurement and command interface.

Times refer to pre-physics observations. At tick k the most recent usable
setpoint was accepted on tick k-1. This module has no actuator or ROS interface.
"""
from collections import deque
from dataclasses import dataclass
import json
from math import cos, isfinite, sin
from pathlib import Path

import numpy as np


DT = .01
CHANNELS = ('speed_mps', 'hinge_radps', 'lift_mps', 'curl_mps', 'lift_sum_n', 'curl_n')
ACTIONS = ('speed', 'rate', 'lift', 'curl')
PHI = ('sin_hinge', 'cos_hinge', 'lift', 'curl', 'wheel_speed', 'abs_v', 'v_abs_v',
       'lift_sq', 'curl_sq', 'lift_curl', 'v_sin', 'abs_v_sin', 'v_hinge_rate',
       'lift_lift_rate', 'lift_curl_rate', 'curl_lift_rate', 'curl_curl_rate',
       'lift_rate_sq', 'curl_rate_sq', 'lift_rate_curl_rate')
INPUTS = (tuple('prev_' + k for k in CHANNELS)
          + tuple(f'exec_{j}_{k}' for j in (1, 2, 3) for k in ACTIONS) + PHI)
# A noise-only z-score clips sustained payloads. The two force floors leave
# +/-5 at 80% of the simulator's paired lift / single tilt protection limits.
# Keep unscaled N and the ordinary noise z-score for diagnostics.
FLOORS = np.array([.002, .002, .0002, .0002, .8*2*105000/5, .8*109000/5])
FLOORS.setflags(write=False)
VERSION = 'shantui-empty-arx-v2'


def phi(obs, response):
    v, rate, dl, dc = response[:4]
    g, lift, curl = obs['gamma'], obs['lift'], obs['curl']
    return (sin(g), cos(g), lift, curl, obs['wheel_speed'], abs(v), v*abs(v),
            lift*lift, curl*curl, lift*curl, v*sin(g), abs(v)*sin(g), v*rate,
            lift*dl, lift*dc, curl*dl, curl*dc, dl*dl, dc*dc, dl*dc)


@dataclass(frozen=True)
class Sample:
    y: np.ndarray
    x: np.ndarray
    valid: np.ndarray
    measured: np.ndarray
    reversing: bool


class History:
    """Reset at a new episode. A gap invalidates finite differences and all action history."""
    def __init__(self):
        self.tick = self.prev = self.prior = None
        self.commands = deque(maxlen=3)
        self.hinge = deque(maxlen=6)
        self.direction = 0
        self.block_until = 0
        self.guard_until = 0

    def push(self, tick, obs, previous, *, speed_ok=True, mechanism_ok=True, corrected=False):
        if self.tick is not None and tick <= self.tick:
            raise ValueError('Duplicate or backward physical tick')
        if self.tick is None or tick != self.tick+1:
            self.__init__()
            previous = None
        self.tick = tick
        if previous is None:
            self.commands.clear()
        if corrected:
            self.guard_until = tick+3
        if previous is not None:
            if len(previous) != 4 or not all(map(isfinite, previous)):
                raise ValueError('Invalid executed action')
            self.commands.appendleft(tuple(previous))
            if abs(previous[0]) > .025:
                gear = 1 if previous[0] > 0 else -1
                if self.direction and gear != self.direction:
                    self.block_until = tick + 20
                self.direction = gear
        reverse = tick < self.block_until or (previous is not None and abs(previous[0]) > .06
                  and (previous[0]*obs['speed'] < -.01 or previous[0]*obs['wheel_speed'] < -.01))
        # There is no derivative across an invalid or missing mechanism measurement.
        diff = mechanism_ok and self.prev is not None
        rates = [(obs[k]-self.prev[k])/DT if diff else 0. for k in ('lift', 'curl')]
        if mechanism_ok:
            self.hinge.append(obs['gamma'])
        else:
            self.hinge.clear()
        # The near-zero SignedAngle reading changes in ~0.345 mrad steps.
        # A one-sample difference produces artificial 0.035 rad/s spikes.
        # Fit one backward line over 50 ms. No future or centered samples.
        warm = len(self.hinge) == 6
        rate = sum(c*v for c, v in zip((-5, -3, -1, 1, 3, 5), self.hinge))/(35*DT) if warm else 0.
        measured = np.array([speed_ok, warm, diff, diff, mechanism_ok, mechanism_ok], dtype=bool)
        y = np.array([obs['speed'], rate, *rates, obs['left_n']+obs['right_n'], obs['curl_n']], dtype=float)
        y[~measured] = 0.
        if not np.isfinite(y).all():
            raise ValueError('Non-finite response')
        x = np.zeros(len(INPUTS))
        valid = np.zeros(6, dtype=bool)
        if self.prior is not None and len(self.commands) == 3:
            past, terms = self.prior
            x[:] = (*past, *self.commands[0], *self.commands[1], *self.commands[2], *terms)
            if not np.isfinite(x).all():
                raise ValueError('Non-finite nominal predictor')
            if tick >= self.guard_until and not reverse:
                valid[:] = measured
        self.prev = {k: obs[k] for k in ('lift', 'curl')} if mechanism_ok else None
        self.prior = (y, phi(obs, y)) if measured.all() and not corrected and not reverse else None
        return Sample(y, x, valid, measured, reverse)


@dataclass(frozen=True)
class Nominal:
    """Frozen physical-unit coefficients. No online adaptation or actor parameters."""
    weights: np.ndarray
    bias: np.ndarray
    sigma: np.ndarray
    alpha: float

    def __post_init__(self):
        for name, shape in [('weights', (len(INPUTS), 6)), ('bias', (6,)), ('sigma', (6,))]:
            array = np.array(getattr(self, name), dtype=float, copy=True)
            if array.shape != shape or not np.all(np.isfinite(array)):
                raise ValueError(f'Invalid {name}')
            array.setflags(write=False)
            object.__setattr__(self, name, array)
        if not np.all(self.sigma > 0) or not isfinite(self.alpha) or self.alpha <= 0:
            raise ValueError('Invalid response scales or penalty')

    def predict(self, x):
        # Fixed reduction order for single online frames and their offline replay.
        if x.ndim == 1:
            return (x[:, None] * self.weights).sum(axis=0) + self.bias
        return x @ self.weights + self.bias

    def residual(self, sample):
        prediction = self.predict(sample.x)
        error = np.where(sample.valid, sample.y-prediction, 0.)
        scaled = np.clip(error / np.maximum(self.sigma, FLOORS), -5., 5.)
        return np.where(sample.valid, prediction, 0.), error, scaled

    def to_dict(self):
        return dict(version=VERSION, hz=100, features=list(INPUTS), outputs=list(CHANNELS),
                    weights=self.weights.tolist(), bias=self.bias.tolist(), sigma=self.sigma.tolist(),
                    floors=FLOORS.tolist(), alpha=self.alpha)

    @classmethod
    def load(cls, path):
        data = json.loads(Path(path).read_text(encoding='utf-8'))
        if (data['version'] != VERSION or data['hz'] != 100 or data['features'] != list(INPUTS)
                or data['outputs'] != list(CHANNELS) or data['floors'] != FLOORS.tolist()):
            raise ValueError('Incompatible nominal model')
        return cls(data['weights'], data['bias'], data['sigma'], data['alpha'])


def ridge(x, y, alpha):
    """Fit only complete empty rows. Standardize using this fit partition only."""
    if (x.ndim != 2 or x.shape[1] != len(INPUTS) or y.shape != (len(x), 6)
            or len(x) <= len(INPUTS) or not np.isfinite(x).all() or not np.isfinite(y).all()
            or not isfinite(alpha) or alpha <= 0):
        raise ValueError('Invalid regression data')
    mean, center = x.mean(axis=0), y.mean(axis=0)
    scale = x.std(axis=0)
    scale[scale < 1e-10] = 1.
    z = (x-mean)/scale
    weights = np.linalg.solve(z.T @ z + alpha*len(x)*np.eye(len(INPUTS)), z.T @ (y-center))
    weights /= scale[:, None]
    return weights, center-mean @ weights
