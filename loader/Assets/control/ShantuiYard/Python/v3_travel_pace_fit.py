"""Shorten the final metre without changing the governor or the stop rule.

Auxiliary model only. Randomize the speed modulation within a range covering
the previous actor's score in training. The recurrent deployment actor remains
intact. No test trajectory or baseline tracking output enters optimization.
"""
import argparse
import json
from pathlib import Path

import torch

from v3_prior import courses, rollout
from v3_rl import check, export, fingerprint, load_policy, write_json
from v3_travel_model import DT
from v3_travel_slew import expected, horizon

SEED = 487452
ROUNDS = 9
SIZE = 36
LOWER = (2.8, 6.5, .007, .022)
UPPER = (4.9, 10., .016, .040)


def perturb(grid, variation):
    """A fixed per-trial tanh modulation changes shape and margin together."""
    values = grid[:, None, :].expand(-1, len(variation), -1).clone()
    values[:, :, 0] += .32*variation
    values[:, :, 3] -= .50*variation
    return values.flatten(0, 1)


@torch.no_grad()
def compare(plant, actor, grid, n, seed):
    gear, loaded, cap, length, *other = courses(n, seed)
    rng = torch.Generator().manual_seed(seed+19000)
    delta = (torch.rand(n, generator=rng)-.5)*.2
    batch = tuple(v.repeat(len(grid)) for v in (gear, loaded, cap, length, *other))
    gains = actor.log_gain.repeat(len(grid)*n, 1)
    gains[:, :4] = perturb(grid, delta)
    _, z = rollout(plant, gains.T, batch, 340, log_turn=actor.log_turn, drive=True)
    valid, active, end = horizon(z)
    gear, freight, cap, length = batch[:4]
    signed = gear*z[:, :, 5]
    prior = torch.cat((torch.zeros_like(signed[:1]), signed[:-1]))
    count = active.sum(0)
    risk = (expected(prior, signed, cap, actor.log_std[0].exp())*active).sum(0)
    e, h, g, left = z[end, torch.arange(len(end)), :4].T
    angle = (z[:, :, 2].abs()*active).amax(0)
    track = (z[:, :, 0].square()*active).sum(0)/count
    time = DT*count
    # Reserve stopping space in the identified model, especially on the
    # fastest paths. The real controller separately checks all physical stops.
    zone = ((.002-left).relu()/.002).square()+((left-.017).relu()/.003).square()
    cost = (1.6*(time-length/cap)+.025*risk+.20*((left-.009)/.01).square()+
            3.*zone+.12*track/.03**2+.12*(h/.015).square()+
            .4*((angle-.385).relu()/.012).square()+.3*((e.abs()-.065).relu()/.02).square()+
            150.*(~valid))
    fields = [cost, freight, time, risk, left, ~valid, track, angle]
    return torch.stack(fields, -1).reshape(len(grid), n, -1)


def describe(values):
    def one(mask):
        _, _, time, risk, left, invalid, track, angle = values[mask].T
        return dict(n=len(time), time_s=float(time.mean()), expected_steps=float(risk.mean()),
                    rmse_mm=float(track.mean().sqrt()*1000.), no_stop=int(invalid.sum()),
                    stop_mm=[float(left.min()*1000.), float(left.max()*1000.)],
                    high_hinge=int((angle > .39).sum()))
    return {key: one(values[:, 1] == j) for j, key in enumerate(('empty', 'loaded'))}


@torch.no_grad()
def fit(root, target):
    torch.set_num_threads(1)
    ref = root/'selected/actor.npz'
    nominal = fingerprint(root/'selected/nominal.json')
    actor = load_policy(ref, nominal)
    check(actor.log_turn is not None and actor.equilibrium_mm is not None, 'Need the full travel policy')
    plant = {k: torch.tensor(v, dtype=torch.float32)
             for k, v in json.loads((root/'linear.json').read_text())['weights'].items()}
    original = actor.log_gain[:4].clone()
    lower, upper = [torch.tensor(a).log() for a in (LOWER, UPPER)]
    center, spread = original, (upper-lower)/3.
    rand = torch.Generator().manual_seed(SEED)
    history = []
    for i in range(ROUNDS):
        grid = center+spread*torch.randn(SIZE, 4, generator=rand)
        grid[0], grid[1] = center, original
        grid = grid.maximum(lower).minimum(upper)
        cost = compare(plant, actor, grid, 96, SEED+i)[:, :, 0]
        risk = cost.mean(1)+.2*cost.topk(10, dim=1).values.mean(1)
        best = grid[risk.argsort()[:6]]
        center = .2*center+.8*best.mean(0)
        spread = (.25*spread+.75*best.std(0)).clamp_min(.009)
        history.append(dict(round=i, gains=center.exp().tolist(), best=float(risk.min()),
                            reference=float(risk[1])))
        print(i, history[-1], flush=True)
    probes = compare(plant, actor, torch.stack((original, center)), 1536, SEED+701)
    actor.log_gain[:4].copy_(center)
    target.mkdir(parents=True, exist_ok=False)
    export(actor, target/'actor.npz', nominal)
    write_json(target/'pace.json', dict(parent=fingerprint(ref), nominal=nominal, seed=SEED,
               method=fingerprint(Path(__file__)), plant=fingerprint(root/'linear.json'),
               history=history, before=describe(probes[0]), after=describe(probes[1]),
               actor=fingerprint(target/'actor.npz')))


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('root', type=Path)
    cli.add_argument('target', type=Path)
    args = cli.parse_args()
    fit(args.root, args.target)
