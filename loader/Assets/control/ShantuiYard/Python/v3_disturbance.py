"""Training-only velocity and yaw disturbances identified from real AGX batches.

Fit the *same* policy gains. These data never enter the 160-vector, the
deployed controller, or the independent score of a Unity trial.
"""
import argparse
import json
from pathlib import Path

import numpy as np
import torch

from v3_curriculum import training
from v3_prior import courses, rollout
from v3_rl import TURN, check, export, fingerprint, load_policy, write_json
from v3_travel_model import DT, predict, samples


def identify(root, weights, n=12):
    records = {}
    for group, first, last, offset in [('', 4, 5, 0), ('transfer', 0, 3, 4000), ('adaptive', 0, 4, 8000)]:
        for i in range(first, last):
            folder = root/group/f'train{i:02}'
            p = json.loads((folder/'protocol.json').read_text())
            check(p['role'] == 'train' and p['trials'] == training(i, offset, loaded=True),
                  'Only the prescribed training environments are allowed')
            for key in ('e10', 'e11'):
                data, ticks, stages = samples(folder, key, timing=True)
                v, v0, w0, vp, wp, vc, wc, loaded, g, v1, u, omega, vy, rot = data.T
                predicted = predict(weights, v, v0, w0, vp, wp, vc, wc, loaded, g-.5*DT*omega)
                errors = data[:, 9:]-np.column_stack(predicted)
                windows = np.lib.stride_tricks.sliding_window_view(ticks, n)
                good = (np.diff(windows, axis=1) == 5).all(1) & (stages[:len(windows)] == 'EnterDock')
                good &= (stages[n-1:] == 'EnterDock') & (u[:len(windows)] > .55)
                excess = abs(np.convolve(errors[:, -1], DT*np.ones(n), 'valid'))
                check(good.any(), 'No inbound moving window')
                j = int(np.argmax(np.where(good, excess, -1.)))
                # Keep normal and disturbed traces in the provenance.
                records[f'{group or "warm"}/{i:02}/{key}'] = dict(
                    onset=int(ticks[j]), net_yaw_rad=float(excess[j]), used=bool(excess[j] >= .006),
                    data=errors[j:j+n].tolist(), truth=fingerprint(folder/(key+'.csv')),
                    commands=fingerprint(folder/(key+'.exec.csv')))
    check(any(r['used'] for r in records.values()), 'No identified disturbance')
    return records


def scenario(library, size, seed):
    trial = list(courses(size, seed))
    g = torch.Generator().manual_seed(6037+seed)

    def rand():
        return torch.rand(size, generator=g)

    # Reflect the three lateral quantities together with the turn direction.
    gear, loaded = trial[:2]
    inbound = (gear > 0) & (loaded > 0)
    use = inbound & (rand() < .88)
    trigger = torch.minimum(2.3+3.7*rand(), trial[3]-1.)
    row = torch.randint(len(library), size=(size,), generator=g)
    sign = torch.sign(rand()-.5)[:, None, None]
    series = library[row].clone()
    series[:, :, 2:] *= sign
    series *= (use*(.70+.5*rand()))[:, None, None]
    return tuple(trial), (trigger, series), use


def evaluate(plant, gain, library, seed=109341, size=1024, *, turn=None, drive=False):
    with torch.no_grad():
        trial, perturb, mask = scenario(library, size, seed)
        loss, path = rollout(plant, gain, trial, disturbances=perturb, log_turn=turn, drive=drive)
        e, h, hinge = path[-1, mask, :3].T
        predicted = e+1.7*h.sin()
        stable = (abs(e) <= .09) & (abs(h) <= .03) & (abs(hinge) <= .01) & (abs(predicted) <= .065)
        return dict(draws=size, disturbed=int(mask.sum()), geometric_ok=int(stable.sum()),
                    loss=float(loss), rms_e_m=float(e.square().mean().sqrt()),
                    predicted_p95_m=float(abs(predicted).quantile(.95)),
                    max_hinge_rad=float(path[..., 2].abs().max()),
                    p95_hinge_rad=float(path[..., 2].abs().amax(0).quantile(.95)))


def optimize(root, parent, nominal, model, dest, iterations=80, seed=1837, *, reserve=False):
    torch.set_num_threads(1)
    digest = fingerprint(nominal)
    actor = load_policy(parent, digest)
    check(actor.equilibrium_mm is not None and actor.log_turn is None, 'Expected a calibrated parent')
    weights = json.loads(model.read_text())['weights']
    records = identify(root, {k: np.array(v) for k, v in weights.items()})
    library = torch.tensor([r['data'] for r in records.values() if r['used']])
    plant = {k: torch.tensor(v) for k, v in weights.items()}
    init = actor.log_gain.detach().clone()
    gain = init.clone().requires_grad_(True)
    turn0 = torch.tensor(TURN).log()
    turn = turn0.clone().requires_grad_(True) if reserve else None
    groups = [dict(params=[gain], lr=.014)]
    if reserve:
        groups.append(dict(params=[turn], lr=.024))
    optimizer = torch.optim.Adam(groups)
    losses = []
    for i in range(iterations):
        optimizer.zero_grad()
        trial, perturb, _ = scenario(library, 128, seed+i)
        loss, _ = rollout(plant, gain, trial, disturbances=perturb, log_turn=turn, drive=reserve)
        objective = loss+.10*(gain-init).square().sum()
        if reserve:
            objective = objective+.008*(turn-turn0).square().sum()
        objective.backward()
        torch.nn.utils.clip_grad_norm_([gain, turn] if reserve else [gain], 10., error_if_nonfinite=True)
        optimizer.step()
        with torch.no_grad():
            gain.copy_(init+(gain-init).clamp(-.52, .52))
            if reserve:
                turn.copy_(turn0+(turn-turn0).clamp(-1.25, 1.25))
        losses.append(float(objective.detach()))
    scores = {'before': evaluate(plant, init, library, drive=reserve),
              'after': evaluate(plant, gain.detach(), library, turn=turn, drive=reserve)}
    if reserve:
        actor.log_turn = torch.nn.Parameter(turn.detach().clone())
    with torch.no_grad():
        actor.log_gain.copy_(gain)
    dest.mkdir(exist_ok=False, parents=True)
    export(actor, dest/'actor.npz', digest)
    write_json(dest/'disturbance.json', dict(actor_sha256=fingerprint(dest/'actor.npz'),
               parent=fingerprint(parent), plant=fingerprint(model), input_records=records,
               seed=seed, iterations=iterations, before=init.exp().tolist(), after=gain.exp().tolist(),
               turn=turn.exp().tolist() if reserve else None, losses=losses, synthetic=scores))
    print(scores)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ('root', 'parent', 'nominal', 'model', 'out'):
        parser.add_argument(key, type=Path)
    parser.add_argument('--iterations', type=int, default=80)
    parser.add_argument('--reserve', action='store_true')
    args = parser.parse_args()
    optimize(args.root, args.parent, args.nominal, args.model, args.out, args.iterations, reserve=args.reserve)
