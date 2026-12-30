"""Training-only Gaussian speed scale for the unchanged four-output actor.

Speed exploration is redistributed across states. This module has no
command interface, post-sampling projection, teacher or new observation.
At deployment the pre-existing deterministic checkpoint is used directly.
"""
import numpy as np

from .v3_rl_actor import TravelActor as Parent, latent


RUNTIME = 'speed-scale-v1'
MINIMUM = .08
WIDTH = .018
CEILING = 1.2055


def basis(x, mu, ops=np):
    """Distance to the nearest speed, direction or 50 ms slew boundary."""
    speed = 2.*ops.tanh(mu[..., 0])
    last = 2.*x[..., 122]*x[..., 126]
    signed = speed*x[..., 69]
    margin = ops.minimum(signed, 1.5*x[..., 70]-signed)
    remaining = ops.minimum(margin, .09-abs(speed-last))
    # Vanish smoothly at a boundary. This feature does not clip any draw.
    z = ops.clip(remaining/WIDTH, 0., 8.)
    return 1.-ops.exp(-z*z)


def scale(x, mu, ops=np):
    return MINIMUM+(CEILING-MINIMUM)*basis(x, mu, ops)


class TravelActor(Parent):
    """Same mean and four independent normal innovations as the parent."""
    def step(self, x):
        x = np.asarray(x, dtype=np.float32)
        y = self.scores(x)
        self.mu = latent(x, y, self.params['log_gain'], equilibrium_mm=self.equilibrium_mm,
                         log_turn=self.log_turn).astype(np.float32)
        self.factor = float(scale(x, self.mu))
        sigma = self.std.copy()
        sigma[0] *= self.factor
        self.z = self.mu.copy()
        if self.rng is not None:
            self.z += sigma*self.rng.standard_normal(4, dtype=np.float32)
        terms = -.5*((self.z-self.mu)/sigma)**2-self.params['log_std']-.5*np.log(2.*np.pi)
        self.logp = float(terms.sum())-float(np.log(self.factor))
        if not np.isfinite(self.logp) or not np.isfinite(self.z).all():
            raise ValueError('Nonfinite conditional sample')
        return np.tanh(self.z)
