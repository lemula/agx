"""Training counterpart of CycleActor. Only the exported NumPy actor is deployed."""
from pathlib import Path

import numpy as np
import torch
from torch import nn

from v3_bc import PARTS, SCHEMA_HASH
from v3_dataset import check
from v3_rl import TravelPolicy, DualValue
from shantui_yard.v3_cycle_actor import (
    ALPHA, D_INITIAL, FORMAT, EXTRA, CycleActor, distribution, goal_value, head,
)


def filtered(proposal, touch):
    """Parallel-prefix scan of the affine goal filter, reset at every non-contact.

    Compose d[k] = a[k] * d[k-1] + b[k] for d = D - D_initial. The index
    doubling keeps a short autograd graph without detaching earlier actions.
    """
    a, b = (1.-ALPHA)*touch, ALPHA*touch*(proposal-D_INITIAL)
    gap = 1
    while gap < b.shape[-1]:
        b = torch.cat((b[..., :gap], b[..., gap:]+a[..., gap:]*b[..., :-gap]), -1)
        a = torch.cat((a[..., :gap], a[..., gap:]*a[..., :-gap]), -1)
        gap *= 2
    return b + D_INITIAL


def density(z, mu, logsd, mask):
    """Joint log density before tanh. The Jacobian cancels for the same sample."""
    terms = -.5*((z-mu)*torch.exp(-logsd)).square()-logsd-.5*np.log(2.*np.pi)
    return (terms*mask).sum(-1)


class Policy(TravelPolicy):
    def __init__(self):
        super().__init__()
        self.equilibrium_mm = nn.Parameter(torch.zeros(2))
        self.log_turn = nn.Parameter(torch.zeros(5))
        for key, shape in EXTRA.items():
            self.register_parameter(key, nn.Parameter(torch.zeros(*shape)))
        # Frozen pre-PPO bend intervention shared with all comparison arms.
        self.slowdown.requires_grad_(False)
        self.log_std.requires_grad_(False)  # preserved parent metadata only

    def forward(self, x, rise):
        parts = torch.split(x, PARTS, -1)
        hidden, _ = self.gru(torch.cat([e(u) for e, u in zip(self.enc, parts)], -1))
        lag = ((x[..., 122:126]-x[..., 127:131])*self.delta).clamp(-1., 1.)
        lag = lag*x[..., 126:127]*x[..., 131:132]
        scores = self.head(torch.cat((hidden, x[..., 64:76], lag), -1))
        # The runtime uses scalar SI operations promoted to double on NumPy 1.
        predicted = goal_value((hidden@self.goal_weight+self.goal_bias[0]).double(), torch)
        target = filtered(predicted, x[..., 120].double())
        params = {k: v.double() for k, v in self.named_parameters() if '.' not in k}
        mu = head(x.double(), scores.double(), target, rise.double(), params, torch)
        logsd, mask = distribution(x.double(), params['cycle_sigma'], torch)
        return mu.float(), logsd.float(), mask.float(), target


def load_actor(path, digest):
    ref = CycleActor(path, digest)
    policy = Policy()
    policy.load_state_dict({k: torch.from_numpy(v.copy()) for k, v in ref.params.items()}, strict=True)
    return policy


def export(policy, path: Path, digest):
    params = {k: v.detach().cpu().numpy() for k, v in policy.state_dict().items()}
    check(all(np.isfinite(v).all() for v in params.values()), 'Nonfinite policy')
    with path.open('xb') as stream:
        np.savez_compressed(stream, format=FORMAT, schema=SCHEMA_HASH, nominal_sha256=digest, **params)
    return CycleActor(path, digest)


class Value(DualValue):
    """Never packaged with Policy. One head for the matched scalar ablation."""
    def __init__(self, single=False, *, matching_price=None):
        super().__init__()
        if matching_price is not None:
            check(single and np.isfinite(matching_price), 'Only the scalar ablation has a price')
        if single:
            dual = self.out[-1]
            self.out[-1] = nn.Linear(64, 1)
            if matching_price is not None:
                # Match the initial prediction of Vx - rho*Vy from the same
                # seeded dual critic. Thereafter regress scalar returns only.
                with torch.no_grad():
                    self.out[-1].weight[0].copy_(dual.weight[0]-matching_price*dual.weight[1])
                    self.out[-1].bias[0].copy_(dual.bias[0]-matching_price*dual.bias[1])
