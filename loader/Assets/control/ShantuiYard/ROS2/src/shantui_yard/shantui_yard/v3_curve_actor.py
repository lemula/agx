"""Ablation of two causal speed features in the *same* 160 -> 4 policy.

This is a development-only experiment. Keep torque, guard, stroke command,
turn output, recurrent trunk and servo parameters identical to the parent.
"""
from collections import deque
from io import BytesIO

import numpy as np

from .v3_rl_actor import RESERVE, TravelActor as Parent, latent

RUNTIME = 'shantui-v3-curve-speed-v1'


def bend(x, ops=np):
    """Preview the current and one metre ahead reference articulation."""
    ref = .415 * ops.maximum(abs(x[..., 4]), abs(x[..., 28]))
    return ops.clip((ref - .2) / .1, 0., 1.) * x[..., 119] * ops.clip(x[..., 69], 0., 1.)


def shock(x, earlier):
    """Coherent rise over 150 ms excluding estimated implement movement."""
    change = x - earlier
    height = 3. * min(change[92], change[93]) - 7.5 * (.45 * abs(change[82]) + .15 * abs(change[83]))
    excess = 1.5 * (x[77] - x[76])
    return (min(1., max(0., (height - .015) / .02)) *
            min(1., max(0., (excess - .03) / .04)) * min(x[152], x[154], earlier[154]))


class TravelActor(Parent):
    def __init__(self, path, nominal_sha256, seed=None):
        with np.load(path, allow_pickle=False) as saved:
            if str(saved['format']) != RUNTIME or 'slowdown' not in saved.files:
                raise ValueError('Not a bend-speed policy')
            rates = saved['slowdown']
            if (rates.shape != (2,) or rates.dtype != np.float32 or not np.isfinite(rates).all()
                    or (rates < 0.).any() or rates.sum() > .8):
                raise ValueError('Invalid preview and shock coefficients')
            with BytesIO() as buf:
                parent = {k: saved[k] for k in saved.files if k not in ('slowdown', 'format')}
                np.savez(buf, format=RESERVE, **parent)
                buf.seek(0)
                super().__init__(buf, nominal_sha256, seed)
        rates.setflags(write=False)
        self.params['slowdown'] = rates

    def reset(self):
        super().reset()
        self.recent = deque(maxlen=3)
        self.rises = deque(maxlen=20)

    def step(self, x):
        x = np.asarray(x, dtype=np.float32)
        self.rises.append(shock(x, self.recent[0]) if len(self.recent) == 3 else 0.)
        self.recent.append(x.copy())
        a, b = self.params['slowdown']
        reduction = bend(x) * (a + b * max(self.rises))
        scores = self.scores(x)
        gain = self.params['log_gain']
        # cruise = cap * (1 - exp(gain[3] - .5*a)). Scale the cruise term
        # before applying the speed response. The route cap is not modified.
        if reduction > 0:
            base = np.exp(gain[3])
            gain = gain.copy()
            gain[3] = np.log(base + reduction * (np.exp(.5 * np.tanh(scores[0])) - base))
        self.mu = latent(x, scores, gain, equilibrium_mm=self.equilibrium_mm,
                         log_turn=self.log_turn).astype(np.float32)
        self.z = self.mu.copy()
        if self.rng is not None:
            self.z += self.std * self.rng.standard_normal(4, dtype=np.float32)
        self.logp = float((-.5*((self.z-self.mu)/self.std)**2 -
                           self.params['log_std'] - .5*np.log(2.*np.pi)).sum())
        if not np.isfinite(self.logp) or not np.isfinite(self.z).all():
            raise ValueError('Invalid speed trial sample')
        return np.tanh(self.z)
