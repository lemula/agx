"""Controlled action perturbations for simulation expert-data collection."""
from __future__ import annotations

import numpy as np

from shantui_scoop import admittance


class NoisyAdmittance:
    """Wrap the deterministic Scoop law with bounded multiplicative noise.

    The wrapper is enabled only for data collection through
    ``SHANTUI_OBF_ACTION_NOISE``. It leaves the phase machine and all safety
    interlocks unchanged, while producing physically simulated off-policy
    samples for the world-model split.
    """

    def __init__(self, noise_std: float = 0.05, seed: int = 1173):
        if not 0. <= noise_std <= .5:
            raise ValueError("noise_std must be between 0 and 0.5")
        self.noise_std = float(noise_std)
        self.seed = int(seed)
        self.rng = np.random.default_rng(self.seed)

    def reset(self):
        self.rng = np.random.default_rng(self.seed)

    def __call__(self, advance, resistance, slip, stalled, filling):
        engage, feed, lift, curl = admittance(
            advance, resistance, slip, stalled, filling)
        scale = np.maximum(0., 1. + self.rng.normal(0., self.noise_std, 3))
        return engage, float(np.clip(feed * scale[0], 0., .45)), \
            float(np.clip(lift * scale[1], 0., .09)), \
            float(np.clip(curl * scale[2], 0., .14))
