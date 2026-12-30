"""Optional temporal features for the existing four-output travel policy.

The short convolution changes the equilibrium input of the lift neuron before
the common Gaussian and tanh. It has no actuator, post-processing, trigger or
additional policy. Its state and the frozen GRU reset together once per bucket.
"""
from collections import deque
from io import BytesIO

import numpy as np

from .v3_rl_actor import RESERVE, TravelActor as BaseActor

FORMAT = 'shantui-v3-travel-lift-fir-v1'
DELAY = 3
TAPS = 14
SHAPE = (TAPS, 3)
LIMIT_MM = 1.65
CHANNELS = (92, 93, 76, 77, 154, 152, 82, 83)


def features(now, before):
    """Lip and heel co-motion in 150 ms, wheel surplus, and their interaction."""
    rise = 3.*np.minimum(now[..., 0]-before[..., 0], now[..., 1]-before[..., 1])
    # A generous local linkage allowance prevents lifting the implement
    # itself from producing apparent ground motion in the temporal feature.
    movement = .45*np.abs(now[..., 6]-before[..., 6])+.15*np.abs(now[..., 7]-before[..., 7])
    rise = rise-7.5*movement
    amplitude = np.clip((rise-.020)/.050, 0., 2.5)
    amplitude = amplitude*before[..., 4]*now[..., 4]
    gap = np.clip(1.5*(now[..., 3]-now[..., 2])/.2, 0., 2.)*now[..., 5]
    return np.stack((amplitude, amplitude**2, amplitude*gap), axis=-1)


def equilibrium_offset(basis, kernel):
    """Nonnegative, bounded and zero on a level carry. Distances are in mm."""
    z = np.sum(basis*kernel, axis=(-1, -2))
    return LIMIT_MM*np.tanh(np.maximum(z, 0.))


def causal_design(obs):
    """Batch equivalent of the on-policy linear filter. One episode per call."""
    if obs.ndim != 2 or obs.shape[1] != 160 or not np.isfinite(obs).all():
        raise ValueError('Expected one complete observation sequence')
    x = np.asarray(obs[:, CHANNELS], dtype=np.float64)
    current = np.zeros((len(x)+TAPS-1, 3), dtype=np.float64)
    current[TAPS-1+DELAY:] = features(x[DELAY:], x[:-DELAY])
    lags = np.arange(len(x))[:, None]+TAPS-1-np.arange(TAPS)
    return current[lags]


class TravelActor(BaseActor):
    def __init__(self, path, nominal_sha256, seed=None):
        # Reuse the exact strict loader of the frozen parent. No unpickling,
        # sidecars or extra model file. Only the 42 tap weights can be added.
        with np.load(path, allow_pickle=False) as saved:
            if str(saved['format']) != FORMAT or 'lift_kernel' not in saved.files:
                raise ValueError('Not a temporal lift checkpoint')
            kernel = saved['lift_kernel']
            if (kernel.shape != SHAPE or kernel.dtype != np.float32 or
                    not np.isfinite(kernel).all() or np.max(np.abs(kernel)) > 4.):
                raise ValueError('Invalid lift filter')
            with BytesIO() as buf:
                parent = {k: saved[k] for k in saved.files if k not in ('lift_kernel', 'format')}
                np.savez(buf, format=RESERVE, **parent)
                buf.seek(0)
                super().__init__(buf, nominal_sha256, seed)
        kernel.setflags(write=False)
        self.kernel = kernel
        self.params['lift_kernel'] = kernel
        self.reset()

    def reset(self):
        super().reset()
        self.delay = deque(maxlen=DELAY)
        self.memory = np.zeros(SHAPE, np.float64)
        self.offset_mm = 0.
        self.equilibrium_mm = self.params['equilibrium_mm']

    def step(self, x):
        x = np.asarray(x, dtype=np.float32)
        if x.shape != (160,) or not np.isfinite(x).all() or np.max(np.abs(x)) > 5.:
            raise ValueError('Invalid temporal input')
        state = x[list(CHANNELS)].astype(np.float64)
        self.memory[1:] = self.memory[:-1].copy()
        self.memory[0] = features(state, self.delay[0]) if len(self.delay) == DELAY else 0.
        self.delay.append(state)
        self.offset_mm = float(equilibrium_offset(self.memory, self.kernel))
        # dl is (terminal interval - current stroke). Subtraction in this
        # coordinate means a positive lift offset. latent retains its own
        # continuous hold feature, cancellation of servo lag and pre-lift.
        self.equilibrium_mm = self.params['equilibrium_mm'].copy()
        self.equilibrium_mm[0] -= self.offset_mm
        return super().step(x)
