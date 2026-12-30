"""A2 travel experiment. One recurrent, four-variable policy, no command interface.

The trainable skip connections give the actor an equilibrium at zero tracking
error. The recurrent trunk modulates its response. This is an architectural
prior, not evidence of learning. Compare against the exact pre-PPO weights.
"""
import numpy as np

from .v3_bc_actor import Actor, SCHEMA_HASH, shapes

FORMAT = 'shantui-v3-travel-gaussian-v1'
EQUILIBRIUM = 'shantui-v3-travel-gaussian-v2'
RESERVE = 'shantui-v3-travel-gaussian-v3'
# Initial positive coefficients of the optional, trainable turn features.
TURN = np.array([.11, 1.8, .032, .06, .045], dtype=np.float32)
# Physical initial values. Positive coefficients are optimized in log space.
INITIAL = np.array([
    1.8, 8.0, .012, .05,                    # distance gain, velocity feedback, offset, margin
    1., 1.9, 3.45, .72, .44, .80, 12.,      # preview, hinge, yaw, lateral, geometry, rest, bandwidth
    .62, .52, 1.16, 1.02, 3.3, 3.2, .025,   # two stroke gains, drives, timing, coupling
], np.float32)
STD = np.array([.003, .012, .035, .032], np.float32)


def latent(x, scores, log_gain, ops=np, equilibrium_mm=None, log_turn=None):
    """Shared Torch/NumPy mean. All inputs come from the 160-vector.

    No mode code, station lookup, measured future, or post-action feedback.
    Parameterize the absolute speed/rate means about the latest receipt. Noise
    is sampled *after* computing this mean. The adapter still sees unrestricted
    signed tanh samples and enforces every independent physical constraint.
    """
    a, b, c, d = (ops.tanh(scores[..., i]) for i in range(4))
    (shape, response, offset, margin, preview, hinge, yaw, lateral, pivot, settle, rate,
     lift, curl, drive_l, drive_c, onset, slope, coupling) = ops.exp(log_gain)
    remaining = 30.*x[..., 68]
    gear = x[..., 69]
    cap = 1.5*x[..., 70]
    v = 2.*x[..., 122]*x[..., 126]
    w = .30*x[..., 123]*x[..., 126]
    # Signed travel, with the same smooth function in either direction.
    distance = ops.clip(remaining-offset, 0., 160.)
    cruise = cap*(1.-margin*ops.exp(-.5*a))
    # Body-heading convention on reverse legs. Gain on heading is odd in
    # gear, gain on cross-track error is even. Mask a missing preview point.
    eg = .415*x[..., 67]
    heading = x[..., 65]+pivot*eg
    look = (.415/.2)*(x[..., 12]-x[..., 4])*x[..., 15]
    lat = .4*x[..., 64]
    turn = (preview*look + hinge*eg + gear*yaw*heading - lateral*lat)
    demand = abs(v)*turn*ops.exp(.24*b) + settle*eg
    if log_turn is not None:
        # A smooth, direction-symmetric steering prior within the policy.
        # Penalize a large predicted bend and coordinate speed with turning
        # effort. No new input, discrete mode, hard stop or output clipping.
        lead, drag, spring, effort, curve = ops.exp(log_turn)
        bend = (.415*x[..., 78]+lead*w)/.38
        pressure = (bend*bend)**6
        outward = .5+.5*ops.tanh(12.*bend*demand)
        demand = (demand-spring*bend*pressure)/(1.+drag*pressure*outward)
        cruise = cruise/(1.+effort*(turn/.20)**4+curve*(.415*x[..., 4]/.36)**6)
    target = gear*cruise*ops.tanh(shape*ops.exp(.32*a)*distance/(.12+cap*cap))
    speed = v+.09*ops.tanh(response*(target-v))
    omega = w+.07*ops.tanh(rate*(demand-w))
    # One joint distance gate, learned by the policy. Large changes of the
    # terminal lift set need not start far from the destination. Small
    # deviations can be corrected throughout the leg. No time-indexed targets.
    dl, dc = .45*x[..., 72], .25*x[..., 73]
    gate = 1.-ops.tanh(dl/coupling)**2 * (.5+.5*ops.tanh(slope*(remaining-onset-.65*c)))
    # Do not wind up while the measured stroke lags an accepted target.
    el = dl + (.45*x[..., 82]-.52*x[..., 124])*abs(dl)/(.0001+abs(dl))
    ec = dc + (.15*x[..., 83]-.15*x[..., 125])*abs(dc)/(.0001+abs(dc))
    zl = gate*drive_l*ops.exp(.24*c)*ops.tanh(lift*el/.0042)
    zc = gate*drive_c*ops.exp(.34*d)*ops.tanh(curl*ec/.00575)
    if equilibrium_mm is not None:
        # A single checkpoint-wide parameterization. The only gate is the
        # continuous learned distance feature above. This trainable offset
        # lets the same two neurons reject random walk *before* pre-lift.
        hold = (1.-gate)**4
        zl = zl+hold*drive_l*ops.exp(.24*c)*ops.tanh(lift*(el-.001*equilibrium_mm[0])/.0042)
        zc = zc+hold*drive_c*ops.exp(.34*d)*ops.tanh(curl*(ec-.001*equilibrium_mm[1])/.00575)
    # The open-interval transform is numerical only, well beyond route caps.
    zv = ops.arctanh(ops.clip(speed/2., -.99999, .99999))
    zw = ops.arctanh(ops.clip(omega/.30, -.99999, .99999))
    return ops.stack((zv, zw, zl, zc), axis=-1)


class TravelActor(Actor):
    """NumPy evaluation in the isolated editor only. No torch or pickle at runtime."""
    def __init__(self, path, nominal_sha256, seed=None):
        self.params = {}
        with np.load(path, allow_pickle=False) as archive:
            kind = str(archive['format'])
            if (kind not in (FORMAT, EQUILIBRIUM, RESERVE) or str(archive['schema']) != SCHEMA_HASH
                    or str(archive['nominal_sha256']) != nominal_sha256):
                raise ValueError('Incompatible travel checkpoint')
            expected = dict(shapes(), log_gain=INITIAL.shape, log_std=STD.shape)
            if kind in (EQUILIBRIUM, RESERVE):
                expected['equilibrium_mm'] = (2,)
            if kind == RESERVE:
                expected['log_turn'] = TURN.shape
            if set(archive.files) != set(expected) | {'format', 'schema', 'nominal_sha256'}:
                raise ValueError('Unexpected checkpoint contents')
            for name, shape in expected.items():
                p = archive[name]
                if p.dtype != np.float32 or p.shape != shape or not np.isfinite(p).all():
                    raise ValueError('Invalid travel parameter '+name)
                p.setflags(write=False)
                self.params[name] = p
        self.equilibrium_mm = self.params.get('equilibrium_mm')
        self.log_turn = self.params.get('log_turn')
        if self.log_turn is not None and np.any(abs(self.log_turn-np.log(TURN)) > 2.):
            raise ValueError('Invalid turn response')
        self.std = np.exp(self.params['log_std'])
        if (np.any(abs(self.params['log_gain']-np.log(INITIAL)) > 1.5) or
                not np.all((self.std >= STD*.25) & (self.std <= STD*4))):
            raise ValueError('Invalid travel gains or exploration scale')
        self.rng = None if seed is None else np.random.default_rng(seed)
        self.reset()

    def step(self, x):
        x = np.asarray(x, dtype=np.float32)
        n = self.scores(x)
        self.mu = latent(x, n, self.params['log_gain'],
                         equilibrium_mm=self.equilibrium_mm, log_turn=self.log_turn).astype(np.float32)
        self.z = self.mu.copy()
        if self.rng is not None:
            self.z += self.std*self.rng.standard_normal(4, dtype=np.float32)
        self.logp = float((-.5*((self.z-self.mu)/self.std)**2-
                           self.params['log_std']-.5*np.log(2.*np.pi)).sum())
        if not np.isfinite(self.logp) or not np.isfinite(self.z).all():
            raise ValueError('Nonfinite travel sample')
        return np.tanh(self.z)
