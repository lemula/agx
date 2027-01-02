"""A recurrent, path-guided, four-action policy for isolated one-bucket trials.

Inputs are limited to the 160 encoded measurements. Neither stage names nor
material, task, truth, tick or trial identifiers are passed to the network.
Feedback features provide an initial policy before on-policy learning. The
four-dimensional Gaussian is evaluated *before* any external projection.
"""
from collections import deque
from io import BytesIO

import numpy as np

from .v3_rl_actor import RESERVE, TravelActor as Parent, latent
from .v3_curve_actor import bend, shock

FORMAT = 'shantui-v3-cycle-v1'
D_MAX, D_INITIAL, ALPHA = 1.25, 1.16, .25
EXTRA = dict(slowdown=(2,), work_log=(12,), goal_weight=(192,), goal_bias=(1,),
             cycle_sigma=(4,))


def goal_value(raw, ops=np):
    return D_MAX / (1. + ops.exp(-ops.clip(raw, -14., 14.)))


def _positive(t, ops):
    return ops.clip(t, 0., 1.)


def _velocity_request(gain, score, reduction, ops):
    # Reparameterize only the cruise term in the old head. Do not change
    # the cap, acceleration response or authority of the actuator guard.
    a = ops.exp(gain[3])
    shift = ops.log(a + reduction * (ops.exp(.5 * ops.tanh(score)) - a))
    return ops.stack(tuple(shift if j == 3 else g + reduction*0. for j, g in enumerate(gain)), axis=0)


def distribution(x, log_std, ops=np):
    """State-only scales and masks. Stops fix traction and steering, not the arms."""
    moving, touch = x[..., 75], x[..., 120]
    one = 0.*moving + 1.
    mask = ops.stack((moving, moving, one, one), axis=-1)
    # Keep some exploration on all controllable axes. Increase it specifically
    # while scooping. No dependence on an action or subsequent controller clamp.
    end = x[..., 71] * _positive((.15 - 30.*x[..., 68])/.12, ops)
    # Close to maximum penetration, late noise can re-apply traction as
    # the bucket curls. Use only the current measured advance (not the
    # sampled target or its outcome) to taper longitudinal exploration.
    probe = touch*_positive((1.13 - 1.25*x[..., 97])/.16, ops)
    factor = ops.stack((1. + 5.*probe - .82*end, 1. + .5*touch - .55*end,
                        1. + 6.*touch, 1. + 7.*touch), axis=-1)
    return log_std + ops.log(factor), mask


def head(x, scores, goal, rise, params, ops=np):
    """One differentiable feedback prior with continuous features and a shared GRU."""
    def unit(t):
        return _positive(t, ops)

    def atanh(t):
        return ops.arctanh(ops.clip(t, -.9999, .9999))

    a, b, c, d = (ops.tanh(scores[..., j]) for j in range(4))
    u = ops.exp(params['work_log'])
    moving = x[..., 75]
    gear = x[..., 69]
    cap = 1.5*x[..., 70]
    left = 30.*x[..., 68]
    # Full travel legs versus local low-speed working bands. Both depend on
    # the same normalized observation and same four score neurons.
    road = moving*x[..., 71]*unit((cap - .68)/.22)
    approach = moving*(1. - x[..., 71])
    touch, clear = x[..., 120], x[..., 121]
    slow = params['slowdown']
    reduction = bend(x, ops) * (slow[0] + slow[1]*rise)
    gain = _velocity_request(params['log_gain'], scores[..., 0], reduction, ops)
    route = latent(x, scores, gain, ops, params['equilibrium_mm'], params['log_turn'])

    # Receipt-anchored equilibrium errors. On the first decision only the
    # measured cylinder positions exist. No open-loop target integration.
    lift, curl = .45*x[..., 82], .15*x[..., 83]
    v0, w0 = 2.*x[..., 122]*x[..., 126], .30*x[..., 123]*x[..., 126]
    l0 = lift + x[..., 126]*(.52*x[..., 124] - lift)
    c0 = curl + x[..., 126]*(.15*x[..., 125] - curl)
    ell, ecc = .45*x[..., 72] + lift - l0, .25*x[..., 73] + curl - c0
    zl = 1.65*ops.tanh(.5*u[0]*ell/.0042)*ops.exp(.18*c)
    zc = 1.65*ops.tanh(.5*u[1]*ecc/.00575)*ops.exp(.18*d)

    # An approach with no fresh face still needs space to lower and tare.
    # Ease off before the measured .45 m/s probing band.
    setup = .30 + .115*x[..., 156]
    entry = setup + .305*unit((cap-.45)/.35)*unit((left-2.34)/.68)
    entry = entry*u[2]*ops.exp(.075*a)*(1.-clear)*unit(left/.19)

    # Force/advance features initialized from the common contact demonstrations.
    # The internal penetration goal changes longitudinal feed AND implement motion.
    advance = 1.25*x[..., 97]
    gap = goal - advance
    force = 105./110.*(x[..., 87]+x[..., 88]) - .4
    slip = x[..., 95]*x[..., 96]
    feed = .41913 - u[3]*.15371*unit(force-.70193) - u[4]*.32186*unit(slip-.14707)
    feed = ops.clip(feed, 0., .424)*ops.exp(.13*a)*u[5]*unit(gap/.16)
    engage_l = .5 + .5*ops.tanh(49.24*(advance-.2975*u[6]))
    engage_c = .5 + .5*ops.tanh(16.115*(advance-.3323*u[6]))
    dl = .01453 + .01966*advance + .00749*force + .01468*slip
    dc = .02196 + .03528*advance + .00749*force + .01554*slip
    bite_l = atanh(engage_l*ops.clip(dl, 0., .04548)*u[7]/.084)
    bite_c = atanh(engage_c*ops.clip(dc, 0., .075)*u[8]/.115)
    # Release continuously as the goal is reached. The independent supervisor
    # still requires measured clearance and a stopped chassis before backing.
    pull = unit((.20*u[9]-gap)/.135)
    zlf = (1.-pull)*bite_l + pull*.64*ops.tanh((.070-l0)/.006)
    zcf = (1.-pull)*bite_c + pull*.84*ops.tanh((.095-c0)/.008)
    zl = (1.-touch)*zl + touch*zlf*ops.exp(.45*c)
    zc = (1.-touch)*zc + touch*zcf*ops.exp(.45*d)

    # Model-free velocity and hinge feedback in precision working bands.
    taper = ops.tanh(ops.clip(left - .016, 0., 30.)/.16)
    reverse_speed = .342 + .295*unit((lift-.036)/.036)
    retreat = .231 + .219*unit((left-.83)/.37)
    positive = unit(gear)
    local = positive*.445 + (1.-positive)*((1.-clear)*retreat + clear*reverse_speed)
    precise = gear*local*taper*ops.exp(.07*a)*u[10]
    target = (1.-approach)*precise + approach*((1.-touch)*entry + touch*feed)
    vz = moving*(v0 + .042*ops.tanh(19.*(target-v0)))
    heading = x[..., 65] + .49*.415*x[..., 67]
    steer = (.415*x[..., 67]*(.58+abs(v0)) +
             abs(v0)*(gear*7.45*heading-1.82*.4*x[..., 64]))
    steer = .069*ops.tanh(u[11]*ops.exp(.24*b)*steer/.069)
    wz = moving*(w0+.044*ops.tanh(18.*(steer-w0)))
    work = ops.stack((atanh(vz/2.), atanh(wz/.30), zl, zc), axis=-1)
    return road[..., None]*route + (1.-road[..., None])*work


class CycleActor(Parent):
    """No actuator interface. This class also supports isolated goal interventions."""
    def __init__(self, path, nominal_sha256, seed=None, *, goal_lock=None):
        with np.load(path, allow_pickle=False) as saved:
            if str(saved['format']) != FORMAT or not set(EXTRA).issubset(saved.files):
                raise ValueError('Not a cycle policy')
            extra = {k: saved[k] for k in EXTRA}
            for k, size in EXTRA.items():
                v = extra[k]
                if v.dtype != np.float32 or v.shape != size or not np.isfinite(v).all():
                    raise ValueError('Invalid cycle parameter ' + k)
                v.setflags(write=False)
            if (np.any(extra['slowdown'] < 0.) or extra['slowdown'].sum() > .8 or
                    max(abs(extra['work_log'])) > .24 or
                    not np.all((extra['cycle_sigma'] >= -10.) & (extra['cycle_sigma'] <= -1.))):
                raise ValueError('Out-of-family cycle gains or variance')
            with BytesIO() as buf:
                parent = {k: saved[k] for k in saved.files if k not in EXTRA and k != 'format'}
                np.savez(buf, format=RESERVE, **parent)
                buf.seek(0)
                super().__init__(buf, nominal_sha256, seed)
        self.params.update(extra)
        if goal_lock is not None and not .65 <= goal_lock <= D_MAX:
            raise ValueError('Invalid goal intervention')
        self.goal_lock = goal_lock
        self.reset()

    def reset(self):
        super().reset()
        self.goal = D_INITIAL
        self.recent = deque(maxlen=3)
        self.rises = deque(maxlen=20)

    def step(self, x):
        x = np.asarray(x, dtype=np.float32)
        scores = self.scores(x)
        self.rises.append(shock(x, self.recent[0]) if len(self.recent) == 3 else 0.)
        self.recent.append(x.copy())
        self.rise = float(max(self.rises))
        raw = np.einsum('i,i->', self.hidden, self.params['goal_weight']) + self.params['goal_bias'][0]
        self.prediction = float(goal_value(raw))
        if x[120]:
            self.goal = ((1.-ALPHA)*self.goal + ALPHA*self.prediction
                         if self.goal_lock is None else self.goal_lock)
        else:
            self.goal = D_INITIAL
        self.mu = head(x, scores, self.goal, self.rise, self.params).astype(np.float32)
        self.log_std, self.mask = distribution(x, self.params['cycle_sigma'])
        self.std = np.exp(self.log_std)
        self.z = self.mu.copy()
        if self.rng is not None:
            self.z += self.mask * self.std * self.rng.standard_normal(4, dtype=np.float32)
        axis = -.5*((self.z-self.mu)/self.std)**2 - self.log_std - .5*np.log(2.*np.pi)
        self.logp = float((axis*self.mask).sum())
        if not np.isfinite(self.logp) or not np.isfinite(self.z).all():
            raise ValueError('Invalid cycle action')
        return np.tanh(self.z)
