"""Post-study development only: reverse S-bend response on the identified plant.

Read only the earlier PPO training groups. Optimize existing interpretable
parameters of the four-output actor, never the external adapter or interface.
Synthetic rollouts and the post-hoc regression are not validation trials.
"""
import argparse
import csv
import json
from pathlib import Path

import numpy as np
import torch

from v3_curriculum import training
from v3_disturbance import scenario
from v3_prior import rollout
from v3_rl import TURN, check, export, fingerprint, load_policy, write_json
from v3_travel_model import DT, predict, samples


def return_examples(root, weights):
    """Collect short disturbances on moving reverse legs and an S-bend profile."""
    records = {}
    path = None
    for group, start, stop, offset in [('', 4, 5, 0), ('transfer', 0, 3, 4000),
                                       ('adaptive', 0, 6, 8000), ('reserve', 0, 2, 12000)]:
        for i in range(start, stop):
            folder = root/group/f'train{i:02}'
            p = json.loads((folder/'protocol.json').read_text())
            check(p['role'] == 'train' and
                  p['trials'] == training(i, offset, loaded=True, paired=group == 'reserve'),
                  'Only previously assigned training batches are allowed')
            for name, spec in p['trials'].items():
                if spec['course'] != 'haul':
                    continue
                key = f'{group or "warm"}/{i:02}/{name}'
                record = dict(truth=fingerprint(folder/f'{name}.csv'),
                              commands=fingerprint(folder/f'{name}.exec.csv'), used=False)
                records[key] = record
                data, ticks, stages = samples(folder, name, timing=True)
                v, v0, w0, vp, wp, vc, wc, loaded, g, _, _, omega, _, _ = data.T
                active = (stages == 'ReturnPark') & (v < -.80)
                valid = np.lib.stride_tricks.sliding_window_view(active, 12).all(1)
                valid &= (ticks[11:]-ticks[:-11] == 55)
                if not valid.any():
                    continue
                pred = predict(weights, v, v0, w0, vp, wp, vc, wc, loaded, g-.5*DT*omega)
                error = data[:, 9:]-np.column_stack(pred)
                yaw = abs(np.convolve(error[:, -1], DT*np.ones(12), 'valid'))
                j = int(np.argmax(np.where(valid, yaw, -1.)))
                record.update(tick=int(ticks[j]), net_yaw_rad=float(yaw[j]),
                              data=error[j:j+12].tolist(), used=bool(yaw[j] >= .006))
                if path is None:
                    trace = folder/f'{name}.obs.jsonl'
                    with trace.open() as source:
                        for line in source:
                            if '"geometry"' not in line:
                                continue
                            row = json.loads(line)
                            plan = row['path_pre']
                            if row['stage_pre'] != 'ReturnPark' or not plan or not plan.get('geometry'):
                                continue
                            poses = np.array(plan['geometry']['poses'])
                            values = poses[:, 3]
                            if plan['forward'] or min(values) > -.29 or max(values) < .29:
                                continue
                            arc = plan['geometry']['arc']
                            grid = np.linspace(0., arc[-1], 1801)
                            path = dict(input=key, source=fingerprint(trace),
                                        angles=np.interp(grid, arc, values).tolist(),
                                        change_m=float(grid[np.flatnonzero(np.interp(grid, arc, values) > .001)[0]]),
                                        length=float(arc[-1]), cap=plan['speed_limit'])
                            break
    check(path and any(x['used'] for x in records.values()), 'Missing reverse training evidence')
    return path, records


def reverse(profile, library, count, seed):
    rng = torch.Generator().manual_seed(seed)

    def uniform():
        return torch.rand(count, generator=rng)

    def sign():
        return torch.where(uniform() > .5, 1., -1.)

    mirror = sign()
    length = profile['length']*(.98+.06*uniform())
    cap = profile['cap']*(.93+.07*uniform())
    values = torch.tensor(profile['angles'])
    ratio = mirror*(.92+.10*uniform())
    zero = torch.zeros(count)
    trial = (-torch.ones(count), zero, cap, length, zero, zero, zero, zero,
             .02*(uniform()-.5), .012*(uniform()-.5), .85+.35*uniform(), .85+.35*uniform())
    rows = torch.randint(len(library), (count,), generator=rng)
    series = library[rows].clone()
    series[:, :, 2:] *= sign()[:, None, None]
    magnitude = (.6+1.15*uniform())*(uniform() < .84)
    series *= magnitude[:, None, None]
    # Shift the onset upstream and downstream of the second bend.
    trigger = length*(1.-profile['change_m']/profile['length'])+2.8*uniform()-.2

    def curve(s):
        k = (s*(len(values)-1)/length).clamp(0., len(values)-1)
        j = k.long().clamp(0, len(values)-2)
        return ratio*torch.lerp(values[j], values[j+1], k-j)

    return trial, (trigger, series), curve


def high_force_examples(root, records):
    """Describe the training support. Avoid a force model inferred from a single impact."""
    examples = []
    for label in records:
        group, batch, key = label.split('/')
        folder = root/('' if group == 'warm' else group)/('train'+batch)
        with (folder/f'{key}.exec.csv').open() as f:
            for r in csv.DictReader(f):
                if (r['stage'] == 'EnterDock' and r['accepted'] == '1' and
                        abs(float(r['lift'])-.070) < .012 and
                        max(abs(float(r[field])) for field in ('left_n', 'right_n')) >= 105000):
                    examples.append([float(r['speed']), abs(float(r['gamma']))])
    check(examples, 'No training data for the high-force proxy')
    return dict(steps=len(examples), quantiles=[.1, .5, .9],
                speed_angle=np.quantile(examples, [.1, .5, .9], axis=0).tolist())


def reserve_loss(velocity, gamma, loaded, gear, rate):
    """Smooth penalties on speed in tight turns and on large steering demand.

    The high load correlation is only a proxy. A physical rollout must measure
    both the actual force and the tracking error to assess any benefit.
    """
    tight = torch.sigmoid((abs(gamma)-.345)/.011)
    speed = ((abs(velocity)-1.04).relu()/.18).square()
    steering = ((abs(rate)-.235).relu()/.023).square()
    return 2.8*steering+.6*(gear > 0)*loaded*tight*speed


def objective(plant, theta, turn, profile, library, count, seed, margin_cost=None):
    examples, shocks, curve = reverse(profile, library, count, seed)
    loss, trace = rollout(plant, theta, examples, 395, disturbances=shocks, log_turn=turn,
                          drive=True, profile=curve, margin_cost=margin_cost)
    return loss, trace


@torch.no_grad()
def inspect(plant, theta, turn, profile, library, n=512):
    loss, z = objective(plant, theta, turn, profile, library, n, 217001)
    clipped = z[:, :, 7].abs() > .28
    peak = z[:, :, 0].abs().amax(0)
    return dict(n=n, rate_affected=int(clipped.any(0).sum()), steps_over=int(clipped.sum()),
                lateral_rms_m=float(z[:, :, 0].square().mean().sqrt()),
                peak_p95_m=float(peak.quantile(.95)), loss=float(loss),
                moving_s=float((z[:, :, 3] > .025).float().sum(0).mean()*DT),
                endpoint_m=float(z[-1, :, 3].abs().max()))


def optimize(root, destination, *, iterations, seed, reserve=False):
    torch.set_num_threads(1)
    nominal = root/'selected/nominal.json'
    parent = root/'selected/actor.npz'
    reference = root/'reserve/ppo02/actor.npz'
    check(fingerprint(parent) == fingerprint(reference), 'Unexpected parent for this study')
    actor = load_policy(parent, fingerprint(nominal))
    data = json.loads((root/'linear.json').read_text())
    weights = {k: np.array(v) for k, v in data['weights'].items()}
    plant = {k: torch.tensor(v, dtype=torch.float32) for k, v in weights.items()}
    path, records = return_examples(root, weights)
    support = high_force_examples(root, records) if reserve else None
    cost_fn = reserve_loss if reserve else None
    outbound = torch.tensor([v['data'] for v in records.values() if v['used']])
    original = json.loads((root/'reserve/initial/disturbance.json').read_text())
    inbound = torch.tensor([v['data'] for v in original['input_records'].values() if v['used']])
    start = actor.log_gain.detach()
    ref = actor.log_turn.detach()
    learn = start[4:11].clone().requires_grad_(True)
    turn = ref.clone().requires_grad_(True)
    optimizer = torch.optim.Adam([dict(params=[learn], lr=.009), dict(params=[turn], lr=.020)])
    history = []
    for i in range(iterations):
        optimizer.zero_grad()
        theta = torch.cat((start[:4], learn, start[11:]))
        if i % 3 == 2:
            batch, shocks, _ = scenario(inbound, 144, seed+i)
            loss, _ = rollout(plant, theta, batch, disturbances=shocks, log_turn=turn, drive=True,
                              margin_cost=cost_fn)
        else:
            loss, _ = objective(plant, theta, turn, path, outbound, 144, seed+i, cost_fn)
        cost = loss+.18*(learn-start[4:11]).square().sum()+.012*(turn-ref).square().sum()
        cost.backward()
        torch.nn.utils.clip_grad_norm_([learn, turn], 8., error_if_nonfinite=True)
        optimizer.step()
        with torch.no_grad():
            learn.copy_(start[4:11]+(learn-start[4:11]).clamp(-.23, .23))
            turn.copy_(ref+(turn-ref).clamp(-.85, .85))
        history.append(float(cost.detach()))
        if not (i+1) % 10:
            print('model step', i+1, round(history[-1], 5), flush=True)
    theta = torch.cat((start[:4], learn.detach(), start[11:]))
    before = inspect(plant, start, ref, path, outbound)
    after = inspect(plant, theta, turn, path, outbound)
    with torch.no_grad():
        actor.log_gain.copy_(theta)
        actor.log_turn.copy_(turn)
    destination.mkdir(parents=True, exist_ok=False)
    export(actor, destination/'actor.npz', fingerprint(nominal))
    write_json(destination/'reverse.json', dict(parent=fingerprint(parent), model=fingerprint(root/'linear.json'),
               actor_sha256=fingerprint(destination/'actor.npz'), profile=path, examples=records,
               seed=seed, iterations=iterations, costs=history, synthetic=dict(before=before, after=after),
               high_force_training=support))
    print(before, after)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('root', type=Path)
    parser.add_argument('destination', type=Path)
    parser.add_argument('--iterations', type=int, default=72)
    parser.add_argument('--seed', type=int, default=19601)
    parser.add_argument('--reserve', action='store_true')
    args = parser.parse_args()
    optimize(args.root, args.destination, iterations=args.iterations, seed=args.seed, reserve=args.reserve)
