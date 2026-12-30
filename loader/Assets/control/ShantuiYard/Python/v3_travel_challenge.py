"""Separate approach-speed study, with an immutable primary model and a fixed PPO endpoint."""
import argparse
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np

from v3_collect import write
from v3_curriculum import command, training
from v3_trace import check
from v3_travel_cases import circuit, development, regression, training_replay
from v3_travel_data import SECTIONS, TravelActor, validate
from v3_travel_followup import check_plan, summarize
from v3_travel_report import csv_rows, flat_row, paired, read
from v3_travel_run import YARD, digest, freeze, run_queue, source, trial

OFFSET = 34000
MODELS = {'main': 'selected', 'fit': 'approach/initial', 'ppo': 'approach/ppo02'}
PROBES = {'dev': ('dev', {**regression(), **development()}),
          'faults': ('stress', training_replay()), 'known': ('circuit', {'c7': circuit()['c7']})}


def designs():
    # New sensor seeds, heights and excitation. Same physical geometry across arms.
    route = {f'l{i+1}': trial('haul', 151101+i, height=(.965, 1.035)[i//4],
                              program=('S', 'R')[i % 2], fixture=('standard', 'cross')[(i//2) % 2])
             for i in range(8)}
    empty = ('long1', 'long2', 'hr1', 'hr2', 'h3', 'h4', 'f3', 'f4')
    route.update({k: trial(k, 151109+i) for i, k in enumerate(empty)})
    loop = {f'c{i+1}': trial('circuit', 151121+i, height=(.955, 1.045)[i//4],
                             program=('S', 'R')[i % 2], fixture=('standard', 'cross')[(i//2) % 2])
            for i in range(8)}
    noise = {f'w{i+1}': trial('haul', 151131+i, height=(.965, 1.035)[i//4],
                              program=('S', 'R')[i % 2], fixture=('standard', 'cross')[(i//2) % 2],
                              sample=161131+i) for i in range(8)}
    return dict(route=('test', route), loop=('circuit', loop), noise=('stress', noise))


def actor(root, name):
    return root/MODELS[name]/'actor.npz'


def plan(root, nominal):
    check_plan(root, nominal)
    base = root/'approach'
    proof = base/'initial/robust_fit.json'
    details = json.loads(proof.read_text())
    calibration = root/'envelope/initial/envelope.json'
    speed = json.loads(calibration.read_text())
    parent = root/'reverse/margin/actor.npz'
    current = actor(root, 'fit')
    check(details['parent'] == digest(parent) and details['actor_sha256'] == digest(current)
          and details['calibration'] == digest(calibration)
          and speed['parent'] == digest(parent)
          and speed['actor_sha256'] == digest(calibration.with_name('actor.npz'))
          and speed['reverse'] == digest(root/'reverse/margin/reverse.json')
          and speed['disturbance'] == digest(root/'reserve/initial/disturbance.json'),
          'Modified calibration inputs')
    TravelActor(current, digest(nominal))
    with np.load(current, allow_pickle=False) as a, np.load(parent, allow_pickle=False) as b:
        check(set(a.files) == set(b.files) and all(
            np.array_equal(a[k], b[k]) for k in a.files if k not in ('log_gain', 'log_turn'))
            and np.array_equal(a['log_gain'][:4], b['log_gain'][:4])
            and np.array_equal(a['log_gain'][11:], b['log_gain'][11:]),
            'Only the twelve steering parameters can change in this fit')
    return dict(calibration=digest(proof), main=digest(actor(root, 'main')), fit=digest(current),
                code=source(YARD), nominal=digest(nominal), training_seed_offset=OFFSET,
                training=[training(j, OFFSET, loaded=True, paired=True) for j in range(2)],
                endpoints=MODELS, probes=PROBES, comparisons=designs())


def design_check(root, nominal):
    base = root/'approach'
    recorded = json.loads((base/'plan.json').read_text())
    check(recorded == json.loads(json.dumps(plan(root, nominal))), 'Changed approach protocol')
    check(not (base/'initial/trainer.pt').exists(), 'Expected a new optimizer')
    return base


def stages(phase):
    if phase == 'comparisons':
        return MODELS, designs()
    check(phase in ('fit', 'ppo'), 'Unknown probe phase')
    return (phase,), PROBES


def freeze_or_check(root, nominal, phase, create=False):
    base = design_check(root, nominal)
    arms, cases = stages(phase)
    signatures = {}
    for key in arms:
        weights = actor(root, key)
        if key == 'ppo':
            update = json.loads(weights.with_name('update.json').read_text())
            check(update['model_sha256'] == digest(weights) and update['seed'] == 72101+OFFSET,
                  'The PPO endpoint must be the second update')
        for group, (role, tests) in cases.items():
            label = key+'-'+group
            out = base/label
            if create:
                freeze(out, weights, nominal, tests, role)
            filename = out/'protocol.json'
            p = json.loads(filename.read_text())
            check(p['actor_sha256'] == digest(weights) and p['nominal_sha256'] == digest(nominal)
                  and p['code'] == source(YARD) and p['role'] == role and p['trials'] == tests,
                  'Changed deployment, task, or seeds')
            signatures[label] = digest(filename)
    manifest = dict(plan=digest(base/'plan.json'), trials=signatures)
    if phase != 'fit':
        manifest['training'] = digest(base/'audit.json')
    proof = base/(phase+'.json')
    if create:
        write(proof, manifest)
    else:
        check(json.loads(proof.read_text()) == manifest, 'Changed approach test group')


def prepare(root, nominal):
    base = root/'approach'
    write(base/'plan.json', plan(root, nominal))
    freeze_or_check(root, nominal, 'fit', create=True)


def fit(root, nominal, projects, domain):
    freeze_or_check(root, nominal, 'fit')
    base = root/'approach'
    check(not (base/'audit.json').exists(), 'Already trained')
    for i in range(2):
        if (base/f'ppo{i+1:02}/update.json').exists():
            continue
        command(SimpleNamespace(root=base, start=i, stop=i+1, offset=OFFSET, loaded_from=0,
                                nominal=nominal, projects=projects, domain=domain, paired_loads=True,
                                lr=.0001, gain_lr=.0015))


def audit(root, nominal):
    import torch
    from v3_training_audit import audit_batch
    torch.set_num_threads(1)
    base = design_check(root, nominal)
    records = []
    for i in range(2):
        u = json.loads((base/f'ppo{i+1:02}/update.json').read_text())
        check(u['seed'] == 72100+OFFSET+i and u['strict'] and u['electric'] and
              u['lr'] == .0001 and u['gain_lr'] == .0015 and u['epochs'] == 3
              and u['trace'][-1]['kl'] <= .04, 'Wrong training schedule or KL out of range')
        p = json.loads((base/f'train{i:02}/protocol.json').read_text())
        check(p['trials'] == training(i, OFFSET, loaded=True, paired=True), 'Changed curriculum')
        records.append(audit_batch(base, i, nominal, OFFSET, 0))
    return dict(plan=digest(base/'plan.json'), records=records)


def lock(root, nominal):
    write(root/'approach/audit.json', audit(root, nominal))
    for phase in ('ppo', 'comparisons'):
        freeze_or_check(root, nominal, phase, create=True)


def evaluate(root, nominal, phase, projects, domain, arms=None, groups=None):
    freeze_or_check(root, nominal, phase)
    keys, cases = stages(phase)
    if arms:
        check(set(arms) <= set(keys), 'Unexpected comparison arm')
    if groups:
        check(set(groups) <= set(cases), 'Unexpected study group')
    trials, pending = [], []
    for name in arms or keys:
        model = actor(root, name)
        for group in groups or cases:
            folder = root/'approach'/(name+'-'+group)
            trials.append((folder, model))
            for k, spec in cases[group][1].items():
                if not (folder/f'{k}.run.json').exists():
                    pending.append((spec['course'] not in ('haul', 'circuit'), (folder, model, k)))
    if projects and pending:
        run_queue([job for _, job in sorted(pending, key=lambda x: x[0])], nominal, projects, domain)
    for folder, model in trials:
        validate(folder, model, nominal)


def screen(results):
    """Consider only development and replay of the two historical training faults.

    New comparisons and the previously seen c7 are diagnostic only. Stochastic
    speed clipping is still reported separately for the noisy pair.
    """
    dev, faults = results['dev'], results['faults']
    allowed = (dev['passed'] == dev['n'] and dev['with_motor_outside'] == 0 and
               faults['passed'] == faults['n'] and faults['actuator_guard'] == 0)
    return dict(eligible=allowed, dev_interventions=dev['with_motor_outside'],
                sampled_drive_steps=faults['actuator_guard'], sampled_outside=faults['outside'])


def report(root, nominal, destination):
    collection, scores, rows = {}, {}, []
    for phase in ('fit', 'ppo', 'comparisons'):
        freeze_or_check(root, nominal, phase)
        arms, cases = stages(phase)
        for name in arms:
            for key, (role, tests) in cases.items():
                group = name+'-'+key
                folder = root/'approach'/group
                _, results = read(folder, tests, role)
                collection[group] = results
                scores.setdefault(name, {})[key] = summarize(results, role == 'circuit')
                for label, item in results.items():
                    parts = item['sections'] if role == 'circuit' else {'travel': item}
                    for part, s in parts.items():
                        row = flat_row(name, label, s, folder)
                        rows.append(dict(group=key, section=part, overall=item['passed'], **row))
    diffs = {}
    for a, b in (('fit', 'main'), ('ppo', 'main'), ('ppo', 'fit')):
        for key, (role, _) in designs().items():
            left, right = (collection[n+'-'+key] for n in (a, b))
            matched = {}
            if role == 'circuit':
                for s in SECTIONS:
                    keys = [k for k in left if s in left[k]['sections'] and s in right[k]['sections']]
                    if keys:
                        matched[s] = paired(*({k: group[k]['sections'][s] for k in keys}
                                             for group in (left, right)))
            else:
                matched['travel'] = paired(left, right)
                if key == 'route':
                    for part, loaded in [('empty', False), ('loaded', True)]:
                        matched[part] = paired(*({k: v for k, v in group.items()
                                                  if (v['spec']['course'] == 'haul') == loaded}
                                                 for group in (left, right)))
            diffs[f'{a}-{b}-{key}'] = matched
    destination.mkdir(exist_ok=False)
    csv_rows(destination/'trials.csv', rows)
    write(destination/'summary.json', dict(scores=scores, pairs=diffs,
          screening={k: screen(scores[k]) for k in ('fit', 'ppo')}))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('root', type=Path)
    parser.add_argument('nominal', type=Path)
    action = parser.add_mutually_exclusive_group(required=True)
    action.add_argument('--prepare', action='store_true')
    action.add_argument('--train', type=Path, nargs='+')
    action.add_argument('--lock', action='store_true')
    action.add_argument('--run', type=Path, nargs='+')
    action.add_argument('--replay', action='store_true')
    action.add_argument('--report', type=Path)
    parser.add_argument('--domain', type=int, default=91)
    parser.add_argument('--phase', choices=('fit', 'ppo', 'comparisons'), default='comparisons')
    parser.add_argument('--arms', nargs='+', choices=MODELS)
    parser.add_argument('--groups', nargs='+')
    args = parser.parse_args()
    if args.prepare:
        prepare(args.root, args.nominal)
    elif args.train:
        fit(args.root, args.nominal, args.train, args.domain)
    elif args.lock:
        lock(args.root, args.nominal)
    elif args.report:
        report(args.root, args.nominal, args.report)
    else:
        evaluate(args.root, args.nominal, args.phase, args.run, args.domain, args.arms, args.groups)
