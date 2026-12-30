"""Equal-budget test of state-dependent *exploration* in the V3 speed neuron.

No change to the deterministic deployment format, learned parent, observations,
external speed cap, direction confirmation, actuator limits or motion evaluator.
Pair new physical on-policy runs. Cross-evaluate each fixed endpoint with both
exploration laws. Training histories are never treated as test missions.
"""
import argparse
import json
from pathlib import Path
from shutil import copyfile
from types import SimpleNamespace

import numpy as np

from v3_collect import write
from v3_curriculum import command, training
from v3_trace import check
from v3_travel_backend import SPREAD, configured, identity
from v3_travel_data import TravelActor
from v3_travel_run import digest, freeze, trial
from v3_travel_value import execute, tests
from shantui_yard.v3_spread_actor import MINIMUM, WIDTH, CEILING, basis, scale

ARMS = {'constant': None, 'conditional': SPREAD}
MODELS = {'parent': 'selected', **{k:'spread/'+k+'/ppo03' for k in ARMS}}
OFFSET, UPDATES = 652000, 3


def read(path):
    return json.loads(path.read_text())


def multiplier(z, energy):
    """Positive root for the calibrated upper scale, lower scale fixed."""
    check(z.ndim == 1 and z.shape == energy.shape and (z >= 0.).all() and (z <= 1.).all()
          and np.isfinite(energy).all() and (energy > 0.).all() and z.max() > 0.,
          'Invalid exploration calibration')
    a = np.sum(energy*z*z)
    b = MINIMUM*np.sum(energy*z)
    c = (MINIMUM**2-1.)*energy.sum()
    return float(MINIMUM+(-b+np.sqrt(b*b-a*c))/a)


def calibration(root):
    """Approximate physical variance using the derivative of 2*tanh(mu)."""
    inputs, means, sources = [], [], {}
    credit = read(root/'training.json')['batches']
    for i in range(3):
        batch = root/f'reserve/train{i:02}'
        entry = credit[f'reserve/{i+1:02}']
        for k, trial_info in entry['trials'].items():
            stream = batch/(k+'.obs.jsonl')
            shadow = batch/(k+'.shadow.npz')
            with stream.open() as f:
                active = np.array([json.loads(row)['travel']['writer'] == 'policy'
                                   for j, row in enumerate(f) if j % 5 == 0])
            with np.load(shadow, allow_pickle=False) as data:
                check(str(data['actor_sha256']) == entry['source'] and
                      active.sum() == trial_info['decisions'], 'Changed initial training record')
                inputs.append(data['observation'][active])
                means.append(data['mu'][active])
            sources[str(shadow.relative_to(root))] = [digest(stream), digest(shadow)]
    x, mu = np.concatenate(inputs).astype(float), np.concatenate(means).astype(float)
    check(len(x) == 14684, 'Missing calibration decisions')
    z = basis(x, mu)
    weight = (2.*(1.-np.tanh(mu[:, 0])**2))**2
    value = multiplier(z, weight)
    condition = scale(x, mu)
    check(round(value, 4) == CEILING, 'Expected fixed physical-energy calibration')
    return dict(decisions=len(x), calibration_sources=sources, fitted=value, upper=CEILING, floor=MINIMUM,
                width_mps=WIDTH, linear_rms_ratio=float(np.average(condition**2, weights=weight)**.5),
                latent_rms_ratio=float(np.mean(condition**2)**.5),
                entropy_difference=float(np.log(condition).mean()))


def design():
    groups = {}
    for label, (role, cases) in tests().items():
        if label == 'noise':
            continue
        base = 701000 if label == 'route' else 702000
        low, high = (.927, 1.073) if label == 'route' else (.953, 1.047)
        tasks = {k:dict(s, seed=base+i+1,
                        height=1. if s['fixture'] == 'empty' else low if s['height'] < 1. else high)
                 for i, (k, s) in enumerate(cases.items())}
        groups[label] = [role, tasks]
    groups['pose'] = ['extended', {f'pose{i}':trial(f'pose{i}', 703000+i) for i in (1, 2)}]
    from v3_travel_shock import tasks as assigned
    noise = assigned(12, 704001, (.921,)*4+(.997,)*4+(1.079,)*4, sample=True)
    for i, k in enumerate(('f1', 'f4', 'h1', 'h2', 'hr1', 'hr2', 'long1', 'long2')):
        noise['s'+str(i+1)] = trial(k, 705001+i, sample=715001+i)
    for arm in ARMS:
        groups[arm] = ['stress', noise]
    return groups


def plan(root, nominal, create=False):
    base = root/'spread'
    actor = root/'selected/actor.npz'
    check(digest(actor) == read(root/'selection.json')['selected']
          and digest(nominal) == digest(root/'selected/nominal.json'), 'Changed shared parent')
    if create:
        base.mkdir()
        write(base/'calibration.json', calibration(root))
    record = read(base/'calibration.json')
    check(record['upper'] == CEILING and record['floor'] == MINIMUM and record['width_mps'] == WIDTH
          and abs(record['linear_rms_ratio']-1.) < .0001, 'Changed calibrated scale')
    data = dict(models=MODELS, parent=digest(actor), nominal=digest(nominal),
                calibration=digest(base/'calibration.json'), offset=OFFSET, updates=UPDATES,
                runtime={k:identity(r) for k, r in ARMS.items()},
                code={k:digest(Path(__file__).with_name(k)) for k in
                      ('v3_travel_spread.py', 'v3_travel_backend.py', 'v3_rl.py', 'v3_curriculum.py')},
                objective='adaptive', cases=[training(i, OFFSET, loaded=True, paired=True) for i in range(UPDATES)],
                tests=design(), ranking=False)
    for key in ARMS:
        initial = base/key/'initial/actor.npz'
        if create:
            initial.parent.mkdir(parents=True)
            copyfile(actor, initial)
        check(digest(initial) == digest(actor) and not (initial.parent/'trainer.pt').exists(),
              'Unexpected optimizer or starting weights')
    if create:
        write(base/'plan.json', data)
    check(read(base/'plan.json') == data, 'Changed conditional exploration protocol')
    return base, data


def verify(folder, actor, nominal, role, tasks, runtime):
    p = read(folder/'protocol.json')
    check(p['trials'] == tasks and p['role'] == role and p['actor_sha256'] == digest(actor)
          and p['nominal_sha256'] == digest(nominal) and p.get('runtime') == runtime
          and all(p[k] == v for k, v in identity(runtime).items()), 'Changed trajectory conditions')
    return digest(folder/'protocol.json')


def train(root, nominal, arm, projects, domain, stop):
    base, schedule = plan(root, nominal)
    check(arm in ARMS and 1 <= stop <= UPDATES, 'Unknown training arm or budget')
    folder = base/arm
    runtime = ARMS[arm]
    with configured(projects, runtime):
        for i, cases in enumerate(schedule['cases'][:stop]):
            path = folder/f'train{i:02}'
            previous = folder/(f'ppo{i:02}' if i else 'initial')/'actor.npz'
            model = folder/f'ppo{i+1:02}'
            if not path.exists():
                freeze(path, previous, nominal, cases, 'train', runtime=runtime)
            proof = verify(path, previous, nominal, 'train', cases, runtime)
            if not model.exists():
                command(SimpleNamespace(root=folder, start=i, stop=i+1, offset=OFFSET, loaded_from=0,
                                        nominal=nominal, projects=projects, domain=domain, paired_loads=True,
                                        lr=.0001, gain_lr=.0015, objective='adaptive'))
            info = read(model/'update.json')
            check(info['protocol_sha256'] == proof and info['source_sha256'] == digest(previous)
                  and info['model_sha256'] == digest(model/'actor.npz') and info['trace'][-1]['kl'] <= .04
                  and info.get('sampling') == runtime, 'Unverified update or excessive change')


def audit(root, nominal):
    import torch
    from v3_training_audit import audit_batch
    torch.set_num_threads(1)
    base, schedule = plan(root, nominal)
    records = {k:[] for k in ARMS}
    for arm, runtime in ARMS.items():
        for i, cases in enumerate(schedule['cases']):
            path = base/arm/f'train{i:02}'
            previous = base/arm/(f'ppo{i:02}' if i else 'initial')/'actor.npz'
            verify(path, previous, nominal, 'train', cases, runtime)
            entry = audit_batch(base/arm, i, nominal, OFFSET, 0)
            check(len(entry['trace']) == 3 and entry['trace'][-1]['kl'] <= .04,
                  'Unexpected number of epochs or excessive KL')
            records[arm].append(entry)
    return dict(plan=digest(base/'plan.json'), records=records)


def replay_updates(root, nominal):
    from v3_retrain import stage
    return {k:stage(root, nominal, k, definition=('spread/'+k, UPDATES, OFFSET)) for k in ARMS}


def lock(root, nominal, create=False):
    base, proposal = plan(root, nominal)
    if create:
        write(base/'audit.json', audit(root, nominal))
    credit = read(base/'audit.json')
    check(credit['plan'] == digest(base/'plan.json'), 'Changed training plan')
    meta = dict(verification=digest(base/'audit.json'), tests={})
    for name, subdir in MODELS.items():
        actor = root/subdir/'actor.npz'
        TravelActor(actor, digest(nominal))
        if name in ARMS:
            check(digest(actor) == credit['records'][name][-1]['sha256'], 'Changed endpoint')
        for section, (role, tasks) in proposal['tests'].items():
            label = name+'/'+section
            folder = base/'test'/label
            runtime = ARMS.get(section)
            if create:
                freeze(folder, actor, nominal, tasks, role, runtime=runtime)
            meta['tests'][label] = verify(folder, actor, nominal, role, tasks, runtime)
    if create:
        write(base/'manifest.json', meta)
    check(meta == read(base/'manifest.json'), 'Changed test design')
    return base


def test(root, nominal, arm, projects, domain, groups):
    base = lock(root, nominal)
    actor = root/MODELS[arm]/'actor.npz'
    check(groups and len(set(groups)) == len(groups) and set(groups) <= set(design()),
          'Unexpected test group')
    for runtime in (None, SPREAD):
        ordered = [k for k in groups if ARMS.get(k) == runtime]
        if ordered:
            with configured(projects, runtime):
                execute(base/'test'/arm, actor, nominal, design(), projects, domain, ordered)


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('root', type=Path)
    cli.add_argument('nominal', type=Path)
    cli.add_argument('--domain', type=int, default=71)
    cli.add_argument('--arm', choices=tuple(MODELS))
    cli.add_argument('--stop', type=int, default=UPDATES)
    cli.add_argument('--groups', nargs='+', choices=tuple(design()))
    mode = cli.add_mutually_exclusive_group(required=True)
    mode.add_argument('--plan', action='store_true')
    mode.add_argument('--train', type=Path, nargs='+')
    mode.add_argument('--lock', action='store_true')
    mode.add_argument('--test', type=Path, nargs='+')
    mode.add_argument('--replay', type=Path)
    args = cli.parse_args()
    if args.plan:
        plan(args.root, args.nominal, True)
    elif args.train:
        train(args.root, args.nominal, args.arm, args.train, args.domain, args.stop)
    elif args.lock:
        lock(args.root, args.nominal, True)
    elif args.test:
        if not args.arm:
            cli.error('Supply a model')
        test(args.root, args.nominal, args.arm, args.test, args.domain, args.groups)
    else:
        write(args.replay, replay_updates(args.root, args.nominal))
