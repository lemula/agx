"""Risk-sensitive shooting on the training-only plant with paired random draws.

The first speed fit can trade away reverse tracking. Sample joint speed and
steering gains using common disturbances. Score each draw using measured-unit
criteria instead of letting a single squared terminal distance dominate.
No change to the plant or Unity safety limits. CPU only.
"""
import argparse
import json
from pathlib import Path

import torch

from v3_prior import rollout
from v3_rl import INITIAL, TURN, check, export, fingerprint, load_policy, write_json
from v3_travel_envelope import inbound, diagnostics
from v3_travel_recovery import reverse
from v3_travel_model import DT


def replicate(batch, shocks, profile, count):
    """Same lengths, initial states, sensor-independent shocks and profiles for each candidate."""
    trigger, series = shocks
    n = len(trigger)

    def curve(s):
        return profile(s.reshape(count, n)).flatten()

    return tuple(x.repeat(count) for x in batch), (trigger.repeat(count), series.repeat(count, 1, 1)), curve


def score(data, size, deadline, speed=None, *, headroom=False, progress=False):
    """Return one cost per candidate. Cap the influence of a single timeout.

    A miss still pays a large fixed penalty. All physical results subsequently
    use the original, uncapped pass/fail thresholds.
    """
    e, h, g, left, v, _, _, rate = data.unbind(-1)
    front = e[-1]+1.7*torch.sin(h[-1])
    terminal = (e[-1]/.045).abs()+.6*(h[-1]/.022).abs()+.6*(g[-1]/.010).abs()
    miss = (left[-1].abs() > .025) | (g[-1].abs() > .009)
    if speed is not None:
        miss |= (e[-1].abs() > .09) | (front.abs() > .065) | (h[-1].abs() > .03)
        terminal += (front/.055).abs()
    tight = g.abs() > .33
    high_rate = ((abs(rate)-.218).relu()/.043).square()
    demand = 3.*(abs(rate) > .276)+high_rate
    approach = .08*(g.abs() > .377)+.3*(g.abs() > .387)+1.2*(g.abs() > .397)
    risk = (.4*demand+approach).sum(0)*DT
    if speed is not None:
        risk += (.32*tight*((abs(v)-speed).relu()/.08).square()).sum(0)*DT
    moving = DT*(left > .025).sum(0)
    running = (e/.036).square()+.22*(h/.023).square()
    error = running.mean(0).sqrt()+.22*e.abs().amax(0)/.060
    cost = (risk+.75*error+.25*terminal+.16*moving+.65*(moving-deadline).relu()
            +25.*miss+left[-1].abs().clamp_max(2.)*2.)
    if headroom:
        # Keep an interior target even if a saturated simulated trajectory
        # can still arrive. A long period of outward proposals at the
        # mechanical stop should cost more than one brief excursion.
        blocked = (g.abs() > .398) & (g*rate > 0.)
        edge = ((g.abs().amax(0)-.385).relu()/.010).square()
        slew = ((rate.abs().amax(0)-.250).relu()/.032).square()
        cost += (55.*blocked.any(0)+1.15*blocked.sum(0)+1.1*edge+.5*slew
                 +.18*(rate.abs() > .276).sum(0)+30.*miss)
    if progress:
        # Excessive speed suppression during a bend can arrest the vehicle.
        # Penalize lingering at low speed away from the terminal stop, plus
        # the largest position and time error. No online minimum velocity.
        slow = ((left > 1.) & (abs(v) < .56)).sum(0)*DT
        cost += (.48*(slow-.60).relu().square()+.40*error
                 +.5*(e[-1]/.045).square().clamp_max(4.)+320.*miss)
    # One time step is 50 ms. Tail risk is measured across scenarios.
    rows = cost.view(-1, size)
    return rows.mean(1)+.15*rows.topk(max(1, size//8), dim=1).values.mean(1)


@torch.no_grad()
def compare(plant, gains, turns, data, n, seed, *, headroom=False, progress=False):
    paths, lib, speed, profile, shocks = data
    histories = []
    gain = gains.repeat_interleave(n, 0).T
    turn = turns.repeat_interleave(n, 0).T
    for j, (steps, duration) in enumerate(((337, 13.), (548, 23.), (395, 18.))):
        if j == 2:
            draws = reverse(profile, shocks, n, seed+j)
        else:
            draws = inbound(paths[j], lib, n, seed+j)
        batch, pulse, fn = replicate(*draws, len(turns))
        _, z = rollout(plant, gain, batch, steps, disturbances=pulse, log_turn=turn,
                       drive=True, profile=fn)
        histories.append(score(z, n, duration, speed if j < 2 else None,
                               headroom=headroom, progress=progress))
    return torch.stack(histories, 1)


@torch.no_grad()
def optimize(root, target, iterations=10, seed=72311, population=64, width=48, *,
             headroom=False, progress=False):
    torch.set_num_threads(1)
    check(not progress or headroom, 'Progress study requires steering headroom')
    nominal = fingerprint(root/'selected/nominal.json')
    parent = root/'reverse/margin/actor.npz'
    initial = root/'envelope/initial'
    base = json.loads((initial/'envelope.json').read_text())
    d = root/'reserve/initial/disturbance.json'
    r = root/'reverse/margin/reverse.json'
    check(base['parent'] == fingerprint(parent) and base['reverse'] == fingerprint(r) and
          base['disturbance'] == fingerprint(d) and base['actor_sha256'] == fingerprint(initial/'actor.npz'),
          'Changed auxiliary speed calibration')
    prior = json.loads(r.read_text())
    inputs = json.loads(d.read_text())['input_records']
    library = torch.tensor([v['data'] for v in inputs.values() if v['used']])
    outbound = torch.tensor([v['data'] for v in prior['examples'].values() if v['used']])
    data = base['profiles'], library, base['speed_proxy'], prior['profile'], outbound
    check(fingerprint(root/'linear.json') == prior['model'], 'Wrong plant')
    model = json.loads((root/'linear.json').read_text())['weights']
    plant = {k: torch.tensor(v, dtype=torch.float32) for k, v in model.items()}
    actor = load_policy(parent, nominal)
    reference = actor.log_gain.detach().clone()
    previous = actor.log_turn.detach().clone()
    gen = torch.Generator().manual_seed(seed)
    center = torch.cat((reference[4:11], torch.tensor(base['center']).log()))
    std = torch.tensor([.07, .16, .12, .14, .09, .10, .10, .18, .29, .29, .27, .16])
    bounds = torch.tensor([.125, .33, .27, .29, .19, .30, .21, .50, .80, .82, .75, .45])
    if headroom:
        # A larger restoring term and less attenuation near the reference
        # bend. Constrain both with the same deployment limits.
        center[7:] = torch.tensor([.075, .88, .110, .125, .285]).log()
        bounds[1:5] = torch.tensor([.40, .31, .33, .25])
        bounds[9] = .44
        std[9] = .155
    if progress:
        center = torch.tensor([1.136, 1.16, 4.36, 1.08, .36, .436, 8.8,
                               .095, .84, .111, .085, .286]).log()
        std *= .70
        bounds = torch.tensor([.09, .23, .23, .24, .175, .24, .19, .42, .72, .29, .50, .27])
    support = torch.cat((torch.tensor(INITIAL[4:11]).log(), torch.tensor(TURN).log()))
    limit = torch.tensor([1.44]*7+[1.95]*5)
    anchor = center.clone()
    best = center.clone()
    history = []
    for i in range(iterations):
        group = center+std*torch.randn(population, len(center), generator=gen)
        group[0] = best
        group[1] = center
        group = torch.maximum(torch.minimum(group, bounds+anchor), anchor-bounds)
        group = (group-support).clamp(-limit, limit)+support
        gains = reference.repeat(population, 1)
        gains[:, 4:11] = group[:, :7]
        risk = compare(plant, gains, group[:, 7:], data, width, seed+3*i,
                       headroom=headroom, progress=progress)
        penalty = .08*((group-anchor)/bounds).square().sum(1)
        combined = .5*(risk[:, 0]+risk[:, 1])+risk[:, 2]+penalty
        check(bool(combined.isfinite().all()), 'Invalid simulated risk')
        keep = combined.argsort()[:max(3, population//6)]
        best = group[keep[0]]
        elite = group[keep]
        std = (.32*std+.68*elite.std(0)).clamp_min(.012)
        center = .3*center+.7*elite.mean(0)
        history.append(dict(loss=float(combined[keep[0]]), risk=risk[keep[0]].tolist(),
                            best=best.tolist(), center=center.tolist(), std=std.tolist()))
        print('iteration', i+1, history[-1]['loss'], best.exp().tolist(), flush=True)
    # Fixed final population mean. No ranking on physical data or diagnostic draws.
    actor.log_gain[4:11].copy_(center[:7])
    actor.log_turn.copy_(center[7:])
    before = diagnostics(plant, reference, previous, data)
    after = diagnostics(plant, actor.log_gain, actor.log_turn, data)
    target.mkdir(parents=True, exist_ok=False)
    export(actor, target/'actor.npz', nominal)
    write_json(target/'robust_fit.json', dict(
        actor_sha256=fingerprint(target/'actor.npz'), parent=fingerprint(parent),
        calibration=fingerprint(initial/'envelope.json'), iterations=iterations, seed=seed,
        population=population, width=width, history=history, parameters=center.exp().tolist(),
        synthetic=dict(before=before, after=after), **({'headroom': True} if headroom else {}),
        **({'progress': True} if progress else {})))


if __name__ == '__main__':
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('root', type=Path)
    ap.add_argument('target', type=Path)
    mode = ap.add_mutually_exclusive_group()
    mode.add_argument('--headroom', action='store_true')
    mode.add_argument('--progress', action='store_true')
    args = ap.parse_args()
    if args.progress:
        optimize(args.root, args.target, iterations=16, seed=42864, population=56, width=192,
                 headroom=True, progress=True)
    elif args.headroom:
        optimize(args.root, args.target, iterations=14, seed=21457, population=64, width=144, headroom=True)
    else:
        optimize(args.root, args.target)
