"""Post-hoc tight-turn speed study. Training inputs only, unchanged actor ABI.

Use two measured approach plans and shocks sampled in arc length. Travel
velocity in a tight bend is a risk proxy, never a guarantee on hydraulic
load, electric limiting or the measured posture of a real AGX rollout.
"""
import argparse
import json
from pathlib import Path

import numpy as np
import torch

from v3_curriculum import training
from v3_prior import rollout
from v3_rl import TURN, check, export, fingerprint, load_policy, write_json
from v3_travel_model import DT
from v3_travel_recovery import inspect, objective, reserve_loss


def approach(root, key, records):
    folder = root/'adaptive/train00'
    p = json.loads((folder/'protocol.json').read_text())
    sample = records[f'adaptive/00/{key}']
    check(p['role'] == 'train' and p['trials'] == training(0, 8000, loaded=True)
          and sample['commands'] == fingerprint(folder/f'{key}.exec.csv')
          and sample['truth'] == fingerprint(folder/f'{key}.csv'), 'Expected training evidence')
    trace = folder/f'{key}.obs.jsonl'
    with trace.open() as f:
        for line in f:
            if '"geometry"' not in line:
                continue
            row = json.loads(line)
            plan = row['path_pre']
            if row['stage_pre'] != 'EnterDock' or not plan or not plan.get('geometry'):
                continue
            g = plan['geometry']
            arc = g['arc']
            values = np.asarray(g['poses'])[:, 3]
            check(plan['forward'] and max(abs(values)) > .32, 'Missing approach bend')
            grid = np.linspace(0., arc[-1], 1801)
            angles = np.interp(grid, arc, values)
            sustained = grid[abs(angles) >= .335]
            return dict(input=key, source=fingerprint(trace), cap=plan['speed_limit'],
                        low=float(sustained[0]), high=float(sustained[-1]),
                        angles=angles.tolist(), length=float(arc[-1]))
    raise ValueError('Missing training plan')


def inbound(profile, library, count, seed):
    generator = torch.Generator().manual_seed(seed)

    def rand():
        return torch.rand(count, generator=generator)

    def sign():
        return torch.where(rand() > .5, 1., -1.)

    ratio = sign()*(.955+.06*rand())
    scale = .975+.06*rand()
    length = profile['length']*scale
    cap = profile['cap']*(.96+.04*rand())
    points = torch.tensor(profile['angles'])
    one, zero = torch.ones(count), torch.zeros(count)
    batch = (one, one, cap, length, zero, zero, zero, zero,
             .018*(rand()-.5), .012*(rand()-.5), .85+.35*rand(), .85+.35*rand())
    location = profile['low']+(profile['high']-profile['low'])*rand()
    rows = torch.randint(len(library), (count,), generator=generator)
    series = library[rows].clone()
    series[:, :, 2:] *= sign()[:, None, None]
    series *= ((.6+.75*rand())*(rand() < .8))[:, None, None]

    def reference(s):
        f = (s*(len(points)-1)/length).clamp(0., len(points)-1)
        i = f.long().clamp(0, len(points)-2)
        return ratio*torch.lerp(points[i], points[i+1], f-i)

    return batch, (length-location*scale, series), reference


def evaluate(plant, gain, turn, profile, library, speed, count, seed):
    batch, shocks, curve = inbound(profile, library, count, seed)

    def cost(v, gamma, loaded, gear, omega):
        tight = torch.sigmoid((abs(gamma)-.323)/.014)
        fast = ((abs(v)-speed).relu()/.10).square()
        large = ((abs(gamma)-.371).relu()/.010).square()
        return 2.0*loaded*(gear > 0)*tight*fast+1.2*large+reserve_loss(v, gamma, loaded, gear, omega)

    steps = 337 if profile['length'] < 14. else 548
    return rollout(plant, gain, batch, steps, disturbances=shocks, log_turn=turn,
                   drive=True, profile=curve, margin_cost=cost)


@torch.no_grad()
def diagnostics(plant, gain, turn, data, count=512):
    profiles, inbound_shocks, speed, prior, outbound_shocks = data
    summary = {}
    for i, profile in enumerate(profiles):
        loss, z = evaluate(plant, gain, turn, profile, inbound_shocks, speed, count, 38175+i)
        tight = abs(z[:, :, 2]) >= .33
        summary[profile['input']] = dict(
            n=count, loss=float(loss), peak_steer_rad=float(z[:, :, 2].abs().max()),
            speed_p90=float(z[:, :, 4][tight].quantile(.9)),
            over_speed=int(((z[:, :, 4] > speed) & tight).sum()),
            over_angle=int((z[:, :, 2].abs() > .38).sum()),
            over_rate=int((z[:, :, 7].abs() > .28).sum()),
            rear_rmse_mm=float(z[:, :, 0].square().mean().sqrt()*1000.),
            moving_s=float((z[:, :, 3] > .025).float().sum(0).mean()*DT),
            endpoint_m=float(z[-1, :, 3].abs().max()))
    summary['reverse'] = inspect(plant, gain, turn, prior, outbound_shocks, count)
    return summary


def optimize(root, destination, iterations=60, seed=30843):
    torch.set_num_threads(1)
    nominal = fingerprint(root/'selected/nominal.json')
    parent = root/'reverse/margin/actor.npz'
    reverse = root/'reverse/margin/reverse.json'
    disturbance = root/'reserve/initial/disturbance.json'
    previous = json.loads(reverse.read_text())
    evidence = json.loads(disturbance.read_text())
    check(previous['actor_sha256'] == fingerprint(parent) and
          previous['model'] == fingerprint(root/'linear.json') == evidence['plant'],
          'Wrong disturbance model or parent')
    weights = json.loads((root/'linear.json').read_text())['weights']
    plant = {k: torch.tensor(v, dtype=torch.float32) for k, v in weights.items()}
    records = evidence['input_records']
    profiles = [approach(root, k, records) for k in ('e10', 'e11')]
    speed, angle = previous['high_force_training']['speed_angle'][0]
    check(.8 < speed < 1.3 and angle > .31, 'Unsupported speed calibration')
    inbound_shocks = torch.tensor([r['data'] for r in records.values() if r['used']])
    outbound = torch.tensor([r['data'] for r in previous['examples'].values() if r['used']])
    data = profiles, inbound_shocks, speed, previous['profile'], outbound
    actor = load_policy(parent, nominal)
    gain, initial = actor.log_gain.detach(), actor.log_turn.detach()
    center = initial.clone()
    # At the observed reference angle, initialize the smooth cruise factor
    # from the lower speed decile of the high-force training intervals.
    amplitude = max(map(abs, profiles[0]['angles']))
    center[4] = ((profiles[0]['cap']*(1.-gain[3].exp())/speed-1.)/(amplitude/.36)**6).log()
    center[2] = float(np.log(TURN[2]))
    turn = center.clone().requires_grad_(True)
    standard = torch.tensor(TURN).log()
    optimizer = torch.optim.Adam([turn], lr=.020)
    losses = []
    for i in range(iterations):
        optimizer.zero_grad()
        if i % 3 == 2:
            loss, _ = objective(plant, gain, turn, previous['profile'], outbound,
                                128, seed+i, reserve_loss)
        else:
            loss, _ = evaluate(plant, gain, turn, profiles[i % 3], inbound_shocks, speed, 128, seed+i)
        cost = loss+.035*(turn-center).square().sum()
        cost.backward()
        torch.nn.utils.clip_grad_norm_([turn], 6., error_if_nonfinite=True)
        optimizer.step()
        with torch.no_grad():
            turn.copy_(center+(turn-center).clamp(-.60, .60))
            turn.copy_(standard+(turn-standard).clamp(-1.95, 1.95))
        losses.append(float(cost.detach()))
        if (i+1) % 10 == 0:
            print(i+1, round(losses[-1], 4), turn.detach().exp().tolist(), flush=True)
    before = diagnostics(plant, gain, initial, data)
    after = diagnostics(plant, gain, turn, data)
    with torch.no_grad():
        actor.log_turn.copy_(turn)
    destination.mkdir(parents=True, exist_ok=False)
    export(actor, destination/'actor.npz', nominal)
    write_json(destination/'envelope.json', dict(
        parent=fingerprint(parent), actor_sha256=fingerprint(destination/'actor.npz'),
        reverse=fingerprint(reverse), disturbance=fingerprint(disturbance),
        profiles=profiles, speed_proxy=speed, center=center.exp().tolist(),
        turn=turn.detach().exp().tolist(), iterations=iterations, seed=seed,
        synthetic=dict(before=before, after=after), losses=losses))
    print(before, after)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('root', type=Path)
    parser.add_argument('destination', type=Path)
    parser.add_argument('--iterations', type=int, default=60)
    parser.add_argument('--seed', type=int, default=30843)
    args = parser.parse_args()
    optimize(args.root, args.destination, args.iterations, args.seed)
