"""One-step analytic probability of speed corrections at unchanged exploration.

This model is for auxiliary tuning only. It does not feed the actuator, alter
the command budget, or turn a stochastic rollout into an acceptance test.
"""
import argparse
import json
from pathlib import Path

import torch

from v3_prior import courses, rollout
from v3_rl import INITIAL, check, export, fingerprint, load_policy, write_json
from v3_travel_model import DT


def expected(prev, mean, cap, sigma, *, variance=False):
    """Expected number of >1%-budget command corrections in one five-step ramp.

    Work in positive gear coordinates. Given a compliant previous receipt,
    constant cap and no interlock, each projected ramp lies on the segment
    from prev to the min/max reachable command. The speed distribution is a
    squashed Gaussian. Invert each bound into its pre-tanh normal coordinate.
    """
    mu = torch.atanh((mean*.5).clamp(-.99999, .99999))

    def cdf(value):
        raw = torch.atanh((value*.5).clamp(-.99999, .99999))
        return torch.special.ndtr((raw-mu)/sigma)

    probability = torch.zeros_like(mean)
    second = torch.zeros_like(mean) if variance else None
    for step in range(1, 6):
        frac = step/5.
        upper = prev+torch.minimum(torch.full_like(prev, .09), (cap-prev)/frac)+.0009/frac
        lower = (prev-.09).relu()-.0009/frac
        p = cdf(lower)+(1.-cdf(upper))
        probability += p
        if variance:
            # A single Gaussian draw drives all five physical frames. The
            # thresholds are nested, so each earlier violation implies all
            # later ones. Treating frames as independent understates spread.
            second += (1+2*(5-step))*p
    if variance:
        return probability, (second-probability.square()).clamp_min(0.)
    return probability


def horizon(z):
    e, h, g, left, v, vc, _ = z.unbind(-1)
    settled = (left < .025) & (abs(v) < .015) & (abs(vc) < .015) & (abs(g) < .009)
    contiguous = settled.unfold(0, 8, 1).all(-1)
    valid = contiguous.any(0)
    end = torch.where(valid, contiguous.float().argmax(0)+7, len(z)-1)
    active = torch.arange(len(z))[:, None] <= end
    return valid, active, end


@torch.no_grad()
def score(plant, gain, turn, sigma, n, seed):
    batch = tuple(x.repeat(len(gain)) for x in courses(n, seed))
    gear, _, cap, length = batch[:4]
    _, z = rollout(plant, gain.repeat_interleave(n, 0).T, batch, 340, log_turn=turn, drive=True)
    valid, active, end = horizon(z)
    signed = z[:, :, 5]*gear
    prev = torch.cat((torch.zeros_like(signed[:1]), signed[:-1]))
    count = active.sum(0)
    time = count*DT
    risk = (expected(prev, signed, cap, sigma)*active).sum(0)
    e, h, g, left = z[end, torch.arange(len(end)), :4].T
    shape = ((left-.009)/.012).square()
    stop = ((abs(left)-.018).relu()/.004).square()+((e.abs()-.065).relu()/.014).square()
    tracking = (z[:, :, 0].square()*active).sum(0)/count
    # Excess correction exposure should not be bought with a long stop,
    # overshoot or loss of heading. No actual physical limit is changed.
    cost = (.10*risk+1.45*(time-length/cap)+shape+5.*stop+.20*tracking/.030**2+
            .25*(h/.015).square()+120.*(~valid))
    fields = [cost, risk, time, count*5, tracking, abs(left), (~valid).float(), (abs(left) > .025).float()]
    return torch.stack(fields, -1).reshape(len(gain), n, -1)


def statistics(z):
    avg = z.mean(0)
    return dict(n=len(z), risk_steps=float(avg[1]), pct=float(avg[1]/avg[3]*100.),
                time_s=float(avg[2]), rear_rms_mm=float(avg[4].sqrt()*1000.),
                stop_range_mm=float(z[:, 5].max()*1000.), no_stop=int(z[:, 6].sum()),
                outside_25mm=int(z[:, 7].sum()))


@torch.no_grad()
def fit(root, parent, target, *, seed=66789, iterations=9):
    torch.set_num_threads(1)
    nominal = fingerprint(root/'selected/nominal.json')
    actor = load_policy(parent, nominal)
    check(actor.log_turn is not None and actor.equilibrium_mm is not None, 'Need an identified parent')
    plant = {k: torch.tensor(v, dtype=torch.float32)
             for k, v in json.loads((root/'linear.json').read_text())['weights'].items()}
    sigma = float(actor.log_std[0].exp())
    check(.002 <= sigma <= .004, 'Expected measured exploration')
    original = actor.log_gain.detach().clone()
    turn = actor.log_turn.detach()
    # Protect cruise and speed cap. Search only terminal shape, speed response and offset.
    center = torch.tensor([2.20, 3.05, .013]).log()
    spread = torch.tensor([.19, .21, .23])
    bound = torch.tensor(INITIAL[:3]).log()
    rng = torch.Generator().manual_seed(seed)
    history = []
    population = 40
    for i in range(iterations):
        grid = center+spread*torch.randn(population, 3, generator=rng)
        grid[0] = center
        grid[1] = original[:3]
        grid = (grid-bound).clamp(-1.44, 1.44)+bound
        gains = original.repeat(population, 1)
        gains[:, :3] = grid
        results = score(plant, gains, turn, sigma, 88, seed+i)
        costs = results[:, :, 0]
        ranking = costs.mean(1)+.08*costs.topk(9, dim=1).values.mean(1)
        winners = grid[ranking.argsort()[:7]]
        center = .30*center+.70*winners.mean(0)
        spread = (.25*spread+.75*winners.std(0)).clamp_min(.012)
        history.append(dict(cost=float(ranking.min()), center=center.exp().tolist()))
        print(i+1, history[-1], flush=True)
    actor.log_gain[:3].copy_(center)
    checkdata = score(plant, torch.stack((original, actor.log_gain)), turn, sigma, 1024, 76381)
    target.mkdir(parents=True, exist_ok=False)
    export(actor, target/'actor.npz', nominal)
    write_json(target/'speed.json', dict(parent=fingerprint(parent), actor=fingerprint(target/'actor.npz'),
               plant=fingerprint(root/'linear.json'), seed=seed, iterations=iterations, sigma=sigma,
               history=history, before=statistics(checkdata[0]), after=statistics(checkdata[1])))


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    for name in ('root', 'parent', 'target'):
        cli.add_argument(name, type=Path)
    a = cli.parse_args()
    fit(a.root, a.parent, a.target)
