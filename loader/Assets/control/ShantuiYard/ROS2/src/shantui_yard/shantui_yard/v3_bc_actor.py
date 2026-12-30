"""NumPy inference for the V3 A2 behavior-cloning feasibility check.

No ROS command API. Full-cycle runs log the four proposals. Only the explicitly
enabled empty-aisle Unity test can pass them to its dedicated adapter.
"""
import hashlib
import json

import numpy as np

from .v3_observation import schema


FORMAT = 'shantui-v3-a2-bc-v1'
PARTS = (76, 46, 38)
WIDTH = 192
# Convert changes of 100 Hz setpoints to fractions of the 50 ms slew budget.
STEP = np.array([.09/2., .07/.30, 1., 1.], dtype=np.float32)
DELTA_SCALE = np.array([1., 1., .52/.00420, .15/.00575], dtype=np.float32)*5/STEP
SCHEMA_HASH = hashlib.sha256(json.dumps(schema(), sort_keys=True).encode()).hexdigest()


def shapes():
    expected = {}
    for j, width in enumerate(PARTS):
        base = f'enc.{j}.'
        expected.update({base+'0.weight': (64, width), base+'0.bias': (64,),
                         base+'2.weight': (64,), base+'2.bias': (64,)})
    for k in ('ih', 'hh'):
        expected[f'gru.weight_{k}_l0'] = (3*WIDTH, WIDTH)
        expected[f'gru.bias_{k}_l0'] = (3*WIDTH,)
    for j, (n, out) in enumerate([(WIDTH+16, 128), (128, 128), (128, 4)]):
        expected[f'head.{2*j}.weight'] = (out, n)
        expected[f'head.{2*j}.bias'] = (out,)
    return expected


def sigmoid(x):
    return 1./(1.+np.exp(-np.clip(x, -60., 60.)))


def silu(x):
    return x*sigmoid(x)


class Actor:
    """One common GRU state for all phases within each bucket."""
    def __init__(self, path, nominal_sha256):
        self.params = {}
        with np.load(path, allow_pickle=False) as archive:
            if (str(archive['format']) != FORMAT or str(archive['schema']) != SCHEMA_HASH
                    or str(archive['nominal_sha256']) != nominal_sha256):
                raise ValueError('Action model does not match the encoder or nominal response')
            for name, shape in shapes().items():
                a = archive[name]
                if a.shape != shape or a.dtype != np.float32 or not np.isfinite(a).all():
                    raise ValueError('Invalid parameter '+name)
                a.setflags(write=False)
                self.params[name] = a
        self.reset()

    def reset(self):
        self.hidden = np.zeros(WIDTH, dtype=np.float32)

    def linear(self, key, x, suffix=''):
        # Single-vector contractions avoid launching a BLAS thread pool on each tick.
        w = self.params[key+'.weight'+suffix]
        return np.einsum('ij,j->i', w, x)+self.params[key+'.bias'+suffix]

    def scores(self, x):
        x = np.asarray(x, dtype=np.float32)
        if x.shape != (160,) or not np.isfinite(x).all() or abs(x).max() > 5.:
            raise ValueError('Expected one normalized policy observation')
        encoded = []
        for i, part in enumerate(np.split(x, (76, 122))):
            z = silu(self.linear(f'enc.{i}.0', part))
            z = (z-z.mean())/np.sqrt(z.var()+np.float32(1.e-5))
            encoded.append(z*self.params[f'enc.{i}.2.weight']+self.params[f'enc.{i}.2.bias'])
        ir, iz, inn = np.split(self.linear('gru', np.concatenate(encoded), '_ih_l0'), 3)
        hr, hz, hn = np.split(self.linear('gru', self.hidden, '_hh_l0'), 3)
        candidate = np.tanh(inn + sigmoid(ir+hr)*hn)
        self.hidden = candidate + sigmoid(iz+hz)*(self.hidden-candidate)
        slope = np.clip((x[122:126]-x[127:131])*DELTA_SCALE, -1., 1.)*x[126]*x[131]
        h = np.concatenate((self.hidden, x[64:76], slope))
        z = silu(self.linear('head.0', h))
        z = silu(self.linear('head.2', z))
        return self.linear('head.4', z)

    def step(self, x):
        x = np.asarray(x, dtype=np.float32)
        y = self.scores(x)*STEP
        # Anchor the two absolute commands to the last actual setpoint.
        # The implement channels already represent relative displacements.
        y[:2] += np.arctanh(np.clip(x[122:124]*x[126], -.99999, .99999))
        action = np.tanh(y)
        if not np.isfinite(action).all():
            raise ValueError('Invalid behavior-cloning proposal')
        return action
