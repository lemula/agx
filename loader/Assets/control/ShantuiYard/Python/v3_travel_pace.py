"""Paired LPV and policy trials after diagnosing the last-metre time gap.

Keep the original assessment intact. Compare both the auxiliary speed fit
and its third guard-regularized PPO update. No selection on this data.
"""
import argparse
import json
from pathlib import Path
from shutil import copyfile
from types import SimpleNamespace

import numpy as np

from v3_collect import write
from v3_curriculum import GUARD_WEIGHT, command, training
from v3_trace import check
from v3_travel_cases import evaluation
from v3_travel_data import TravelActor
from v3_travel_followup import summarize
from v3_travel_guard import get, paired_parameters
from v3_travel_report import csv_rows, flat_row, paired, read
from v3_travel_run import YARD, digest, source, trial
from v3_travel_transit import compare
from v3_travel_value import execute, protocols

OFFSET = 351000
UPDATES = 3
MODELS = {'lpv': 'selected', 'primary': 'selected', 'fitted': 'pace/fitted', 'trained': 'pace/matched'}


def design(label):
    mode = 'lpv' if label == 'lpv' else 'policy'
    trials = evaluation(mode)
    for k in ('long1', 'long2'):
        trials[k] = trial(k, 441001+len(trials), mode=mode)
    for i, (k, task) in enumerate(trials.items()):
        task['seed'] = 441001+i
        if task['course'] == 'haul':
            task['height'] = .965 if task['height'] < 1. else 1.035
    plan = {'route': ('lpv' if label == 'lpv' else 'test', trials)}
    if label == 'lpv':
        return plan
    for j, (group, role) in enumerate((('loop', 'circuit'), ('noise', 'stress'))):
        cases = {}
        for i in range(8):
            key = f'l{i+1}'
            task = trials[key]
            check(task['course'] == 'haul', 'Expected four paired loaded cases at two heights')
            seed = 441101+100*j+i
            cases[key] = dict(task, course='haul' if j else 'circuit', seed=seed,
                              sample=seed+10000 if j else None, height=.935 if i < 4 else 1.065)
        if group == 'noise':
            for i, key in enumerate(('f1', 'f4', 'h1', 'h2', 'hr1', 'hr2', 'long1', 'long2')):
                cases[key] = trial(key, 441301+i, sample=451301+i)
        plan[group] = role, cases
    plan['pose'] = 'extended', {k: trial(k, 441401+i) for i, k in enumerate(('pose1', 'pose2'))}
    return plan


def plan(root, nominal, create=False):
    base = root/'pace'
    reference = root/'selected/actor.npz'
    fitted = base/'fitted/actor.npz'
    initial = base/'initial/actor.npz'
    meta = get(base/'fitted/pace.json')
    check(meta['parent'] == digest(reference) and meta['actor'] == digest(fitted) and
          meta['nominal'] == digest(nominal) and meta['plant'] == digest(root/'linear.json') and
          meta['method'] == digest(Path(__file__).with_name('v3_travel_pace_fit.py')), 'Changed speed fit')
    TravelActor(fitted, digest(nominal))
    with np.load(fitted, allow_pickle=False) as a, np.load(reference, allow_pickle=False) as b:
        check(set(a) == set(b) and all(np.array_equal(a[k], b[k]) for k in a if k != 'log_gain') and
              np.array_equal(a['log_gain'][4:], b['log_gain'][4:]), 'Only speed gain changes allowed')
    schedule = dict(control=source(YARD), method=digest(Path(__file__)),
                    timing=digest(Path(__file__).with_name('v3_travel_transit.py')),
                    speed=digest(base/'fitted/pace.json'), reference=digest(reference), offset=OFFSET,
                    objective='guard', weight=GUARD_WEIGHT, rounds=UPDATES,
                    training=[training(i, OFFSET, loaded=True, paired=True) for i in range(UPDATES)],
                    models=MODELS, trials={k: design(k) for k in MODELS},
                    note='Exploratory time ratio 1.05 and RMSE delta 10 mm by direction. No re-ranking.')
    if create:
        initial.parent.mkdir()
        copyfile(fitted, initial)
        write(base/'plan.json', schedule)
    check(get(base/'plan.json') == json.loads(json.dumps(schedule)) and digest(initial) == digest(fitted)
          and not initial.with_name('trainer.pt').exists(), 'Changed trial plan or starting policy')
    return base


def train(root, nominal, projects, domain):
    base = plan(root, nominal)
    check(not (base/'manifest.json').exists(), 'Endpoints already frozen')
    for i in range(UPDATES):
        if not (base/f'ppo{i+1:02}/update.json').exists():
            command(SimpleNamespace(root=base, start=i, stop=i+1, offset=OFFSET, loaded_from=0,
                                    nominal=nominal, projects=projects, domain=domain, paired_loads=True,
                                    lr=.0001, gain_lr=.0015, objective='guard'))


def audit(root, nominal):
    import torch
    from v3_training_audit import audit_batch
    torch.set_num_threads(1)
    base = plan(root, nominal)
    records = []
    for i in range(UPDATES):
        update = get(base/f'ppo{i+1:02}/update.json')
        check(update['strict'] and update['electric'] and update['epochs'] == 3 and
              update['lr'] == .0001 and update['gain_lr'] == .0015 and update['trace'][-1]['kl'] <= .04 and
              update['clip'] == .2 and update['lam'] == .995 and update['entropy'] == .002, 'PPO setup changed')
        records.append(audit_batch(base, i, nominal, OFFSET, 0, objective='guard'))
    return dict(plan=digest(base/'plan.json'), records=records)


def replay_updates(root, nominal):
    from v3_retrain import stage
    return stage(root, nominal, 'pace', definition=('pace', UPDATES, OFFSET), objective='guard')


def endpoints(root, nominal, create=False):
    base = plan(root, nominal)
    original = base/f'ppo{UPDATES:02}/actor.npz'
    matched = root/MODELS['trained']/'actor.npz'
    if create:
        write(base/'audit.json', audit(root, nominal))
    check(get(base/'audit.json')['records'][-1]['sha256'] == digest(original), 'Wrong PPO endpoint')
    with np.load(original, allow_pickle=False) as trained, np.load(root/'selected/actor.npz',
                                                                   allow_pickle=False) as ref:
        params = paired_parameters(trained, ref)
    if create:
        matched.parent.mkdir()
        with matched.open('xb') as f:
            np.savez_compressed(f, **params)
    TravelActor(matched, digest(nominal))
    with np.load(matched, allow_pickle=False) as saved:
        check(set(saved) == set(params) and all(np.array_equal(saved[k], params[k]) for k in params),
              'Only match exploration standard deviations')
    record = dict(ppo=digest(original), audit=digest(base/'audit.json'), protocols={})
    for k, folder in MODELS.items():
        record['protocols'][k] = protocols(base/'test'/k, design(k), root/folder/'actor.npz', nominal, create)
    if create:
        write(base/'manifest.json', record)
    check(record == get(base/'manifest.json'), 'Changed endpoint')
    return base


def report(root, nominal, output):
    base = endpoints(root, nominal)/'test'
    ledgers, groups, comparisons, parts, rows = {}, {}, {}, [], []
    for label in MODELS:
        ledgers[label], groups[label] = {}, {}
        for group, (role, cases) in design(label).items():
            folder = base/label/group
            _, entries = read(folder, cases, role)
            ledgers[label][group] = entries
            groups[label][group] = summarize(entries, group == 'loop')
            if group == 'pose':
                groups[label][group]['recovered'] = sum(
                    bool(r['recovery'] and r['recovery']['met_probe']) for r in entries.values())
            if group in ('route', 'noise'):
                for load in ('empty', 'loaded'):
                    portion = {k: r for k, r in entries.items() if (r['spec']['course'] == 'haul')
                               == (load == 'loaded')}
                    groups[label][group+'_'+load] = summarize(portion, False)
            for k, entry in entries.items():
                for phase, section in entry.get('sections', {'full': entry}).items():
                    rows.append(dict(group=group, section=phase, overall=entry['passed'],
                                     **flat_row(label, k, section, folder)))
    for label in ('primary', 'fitted', 'trained'):
        a = ledgers[label]
        direct, detail = compare(base/label/'route', base/'lpv/route', a['route'],
                                  ledgers['lpv']['route'], label)
        parts.extend(detail)
        comparisons[label] = dict(lpv=direct)
        if label != 'primary':
            for key in ('route', 'noise'):
                comparisons[label][key] = paired(a[key], ledgers['primary'][key])
    output.mkdir(parents=True, exist_ok=False)
    write(output/'summary.json', dict(groups=groups, comparisons=comparisons))
    csv_rows(output/'loaded.csv', parts)
    csv_rows(output/'trials.csv', rows)


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    for k in ('root', 'nominal'):
        cli.add_argument(k, type=Path)
    cli.add_argument('--domain', type=int, default=91)
    cli.add_argument('--arm', choices=tuple(MODELS))
    cli.add_argument('--groups', nargs='+', choices=tuple(design('primary')))
    mode = cli.add_mutually_exclusive_group(required=True)
    mode.add_argument('--plan', action='store_true')
    mode.add_argument('--train', nargs='+', type=Path)
    mode.add_argument('--lock', action='store_true')
    mode.add_argument('--test', nargs='+', type=Path)
    mode.add_argument('--updates', type=Path)
    mode.add_argument('--report', type=Path)
    args = cli.parse_args()
    if args.plan:
        plan(args.root, args.nominal, True)
    elif args.train:
        train(args.root, args.nominal, args.train, args.domain)
    elif args.lock:
        endpoints(args.root, args.nominal, True)
    elif args.test:
        if args.arm is None:
            cli.error('--test requires --arm')
        directory = endpoints(args.root, args.nominal)/'test'/args.arm
        execute(directory, args.root/MODELS[args.arm]/'actor.npz', args.nominal,
                design(args.arm), args.test, args.domain, args.groups)
    elif args.updates:
        write(args.updates, replay_updates(args.root, args.nominal))
    else:
        report(args.root, args.nominal, args.report)
