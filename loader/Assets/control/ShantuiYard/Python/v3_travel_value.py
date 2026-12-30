"""Matched PPO budget for critic and time-price controls in the V3 travel curriculum.

Only development trajectories and historical training faults choose a common
warm start. Models are fixed at update four. Never promote any of the paired
test winners or pool them with the pre-existing primary experiment.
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
from v3_travel_cases import development
from v3_travel_challenge import MODELS, PROBES, designs, design_check, freeze_or_check, screen
from v3_travel_data import TravelActor, validate
from v3_travel_followup import summarize
from v3_travel_report import csv_rows, flat_row, paired, read
from v3_travel_run import YARD, digest, freeze, run_queue, source
from v3_travel_select import score

OBJECTIVES = ('adaptive', 'single', 'fixed')
OFFSET = 46200
UPDATES = 4
CANDIDATES = dict(fit=MODELS['fit'], ppo=MODELS['ppo'], progress='headroom/progress')
ENDPOINTS = {'primary': 'selected', 'start': 'value/adaptive/initial',
             **{k: f'value/{k}/ppo{UPDATES:02}' for k in OBJECTIVES}}


def tests():
    groups = {}
    seed = 182000
    for label, (role, cases) in designs().items():
        tasks = {}
        for key, trial in cases.items():
            seed += 1
            height = trial['height']
            if trial['fixture'] != 'empty':
                height = .93 if height < 1. else 1.07
            tasks[key] = dict(trial, seed=seed, height=height,
                              sample=seed+10000 if role == 'stress' else None)
        groups[label] = role, tasks
    return groups


def schedule(root, nominal):
    design_check(root, nominal)
    path = root/'headroom/progress'
    for name in ('initial', 'progress'):
        fit = root/'headroom'/name
        params = json.loads((fit/'robust_fit.json').read_text())
        model = fit/'actor.npz'
        check(params['actor_sha256'] == digest(model) and params['headroom'] and
              params.get('progress', False) == (name == 'progress') and
              params['parent'] == digest(root/'reverse/margin/actor.npz') and
              params['calibration'] == digest(root/'envelope/initial/envelope.json'),
              'Unexpected parameter search')
        TravelActor(model, digest(nominal))
    return dict(start_from=CANDIDATES, endpoints=ENDPOINTS, rounds=UPDATES, offset=OFFSET,
                learning_rates=[.0001, .0015], price=2.5,
                design=digest(root/'approach/plan.json'), progress=digest(path/'actor.npz'),
                code=source(YARD), nominal=digest(nominal), tests=tests(), probes=PROBES,
                training=[training(j, OFFSET, loaded=True, paired=True) for j in range(UPDATES)])


def protocols(base, group, weights, nominal, create):
    result = {}
    for k, (role, cases) in group.items():
        dest = base/k
        if create:
            freeze(dest, weights, nominal, cases, role)
        path = dest/'protocol.json'
        p = json.loads(path.read_text())
        check(p['actor_sha256'] == digest(weights) and p['nominal_sha256'] == digest(nominal)
              and p['code'] == source(YARD) and p['role'] == role and p['trials'] == cases,
              'Changed test plan')
        result[k] = digest(path)
    return result


def prepare(root, nominal, create=False):
    base = root/'value'
    plan = schedule(root, nominal)
    plan['signatures'] = protocols(base/'progress', PROBES, root/CANDIDATES['progress']/'actor.npz',
                                    nominal, create)
    path = base/'plan.json'
    if create:
        write(path, plan)
    else:
        check(json.loads(path.read_text()) == json.loads(json.dumps(plan)), 'Value study changed')
    return base


def execute(base, model, nominal, design, projects, domain, groups):
    check(not groups or set(groups) <= set(design), 'Unknown trial group')
    pending = []
    for name in groups or design:
        folder = base/name
        for k, spec in design[name][1].items():
            if not (folder/f'{k}.run.json').exists():
                pending.append((spec['course'] not in ('haul', 'circuit'), (folder, model, k)))
    if projects and pending:
        run_queue([job for _, job in sorted(pending, key=lambda x: x[0])], nominal, projects, domain)
    for name in groups or design:
        validate(base/name, model, nominal)


def probe(root, nominal, projects, domain, groups):
    base = prepare(root, nominal)
    execute(base/'progress', root/CANDIDATES['progress']/'actor.npz', nominal, PROBES, projects,
            domain, groups)


def rank(summary, dev):
    """Only known deterministic trials and old exploratory failures can affect the warm start."""
    s = screen(summary)
    a, b = summary['dev'], summary['faults']
    # An ineligible warm start may be used for further training. Never call it validated.
    return [int(not s['eligible']), a['n']-a['passed'], s['dev_interventions'],
            b['n']-b['passed'], s['sampled_drive_steps'], score({k: dev[k] for k in development()})['cost']]


def choose(root, nominal):
    base = prepare(root, nominal)
    records = {}
    for name, directory in CANDIDATES.items():
        if name != 'progress':
            freeze_or_check(root, nominal, name)
        summary, sources, sets = {}, {}, {}
        for k in ('dev', 'faults'):
            folder = base/'progress'/k if name == 'progress' else root/'approach'/(name+'-'+k)
            role, group = PROBES[k]
            _, sets[k] = read(folder, group, role)
            summary[k] = summarize(sets[k], False)
            sources[k] = digest(folder/'evaluation.json')
        records[name] = dict(rank=rank(summary, sets['dev']), screen=screen(summary), sources=sources,
                             model=digest(root/directory/'actor.npz'))
    chosen = min(records, key=lambda label: (records[label]['rank'], label))
    return dict(plan=digest(base/'plan.json'), records=records, chosen=chosen)


def warm_start(root, nominal, create=False):
    plan = choose(root, nominal)
    base = root/'value'
    path = base/'start.json'
    if create:
        write(path, plan)
    else:
        check(json.loads(path.read_text()) == plan, 'Changed common warm start')
    model = root/CANDIDATES[plan['chosen']]/'actor.npz'
    for label in OBJECTIVES:
        target = base/label/'initial'
        if create:
            target.mkdir(parents=True, exist_ok=False)
            copyfile(model, target/'actor.npz')
        check(not (target/'trainer.pt').exists() and digest(target/'actor.npz') == digest(model),
              'Changed actor or inherited optimizer')
    return base


def fit(root, nominal, projects, domain, labels, stop):
    base = warm_start(root, nominal)
    targets = labels or OBJECTIVES
    check(not (base/'manifest.json').exists() and set(targets) <= set(OBJECTIVES)
          and 0 < stop <= UPDATES, 'Unexpected comparison training')
    for label in targets:
        for j in range(stop):
            stage = base/label
            if (stage/f'ppo{j+1:02}/update.json').exists():
                continue
            command(SimpleNamespace(root=stage, start=j, stop=j+1, offset=OFFSET, loaded_from=0,
                                    nominal=nominal, projects=projects, domain=domain, paired_loads=True,
                                    lr=.0001, gain_lr=.0015, objective=label))


def audit(root, nominal):
    import torch
    from v3_training_audit import audit_batch
    torch.set_num_threads(1)
    base = warm_start(root, nominal)
    records = {}
    for label in OBJECTIVES:
        folder = base/label
        batches = []
        for i in range(UPDATES):
            change = json.loads((folder/f'ppo{i+1:02}/update.json').read_text())
            check(change['strict'] and change['electric'] and change['epochs'] == 3
                  and change['lr'] == .0001 and change['gain_lr'] == .0015
                  and change['trace'][-1]['kl'] <= .04 and change['clip'] == .2 and
                  change['lam'] == .995 and change['entropy'] == .002, 'PPO budget or trust region changed')
            batches.append(audit_batch(folder, i, nominal, OFFSET, 0, objective=label))
        records[label] = batches
    return dict(start=digest(base/'start.json'), records=records)


def replay_updates(root, nominal):
    from v3_retrain import stage
    return {k: stage(root, nominal, k, definition=('value/'+k, UPDATES, OFFSET), objective=k)
            for k in OBJECTIVES}


def guard(root, nominal, create=False):
    base = warm_start(root, nominal)
    if create:
        write(base/'audit.json', audit(root, nominal))
    spec = dict(start=digest(base/'start.json'), audit=digest(base/'audit.json'), groups={})
    for name, path in ENDPOINTS.items():
        model = root/path/'actor.npz'
        if name in OBJECTIVES:
            log = json.loads(model.with_name('update.json').read_text())
            check(log['model_sha256'] == digest(model) and log['seed'] == 72100+OFFSET+UPDATES-1
                  and log.get('objective', 'adaptive') == name, 'Wrong fixed endpoint')
        spec['groups'][name] = protocols(base/'test'/name, tests(), model, nominal, create)
    if create:
        write(base/'manifest.json', spec)
    else:
        check(json.loads((base/'manifest.json').read_text()) == spec, 'Changed critic comparison')
    return base


def compare(root, nominal, projects, domain, arms, groups):
    base = guard(root, nominal)
    for k in arms or ENDPOINTS:
        execute(base/'test'/k, root/ENDPOINTS[k]/'actor.npz', nominal, tests(),
                projects, domain, groups)


def report(root, nominal, output):
    from v3_travel_data import SECTIONS
    base = guard(root, nominal)
    records, scores, rows, training_rows = {}, {}, [], []
    for name in ('progress', *ENDPOINTS):
        design = PROBES if name == 'progress' else tests()
        records[name], scores[name] = {}, {}
        for label, (role, group) in design.items():
            folder = base/name/label if name == 'progress' else base/'test'/name/label
            _, suite = read(folder, group, role)
            records[name][label] = suite
            scores[name][label] = summarize(suite, role == 'circuit')
            for key, r in suite.items():
                parts = r['sections'] if role == 'circuit' else {'travel': r}
                for part, item in parts.items():
                    row = flat_row(name, key, item, folder)
                    rows.append(dict(group=label, section=part, overall=r['passed'], **row))
    pairs = {}
    for name in ('primary', 'start', 'single', 'fixed'):
        for group in tests():
            a, b = records['adaptive'][group], records[name][group]
            if group == 'loop':
                for section in SECTIONS:
                    keys = [k for k in a if section in a[k]['sections'] and section in b[k]['sections']]
                    if keys:
                        pairs[f'{name}-{group}-{section}'] = paired(*(
                            {k: s[k]['sections'][section] for k in keys} for s in (a, b)))
            else:
                pairs[f'{name}-{group}'] = paired(a, b)
    stages = json.loads((base/'audit.json').read_text())['records']
    diagnostics = {}
    for label in OBJECTIVES:
        steps = sum(r['steps'] for r in stages[label])
        success = sum(r['passed'] for r in stages[label])
        diagnostics[label] = dict(decisions=steps, passed=success, total=16*UPDATES,
                                  max_kl=max(t['kl'] for r in stages[label] for t in r['trace']))
        for j, record in enumerate(stages[label]):
            last = record['trace'][-1]
            values = list(record['trials'].values())
            guards = [v['drive_guard_pct'] for v in values]
            training_rows.append(dict(objective=label, batch=j+1, seed=72100+OFFSET+j, actor=record['sha256'],
                                      decisions=record['steps'], passed=record['passed'], rho=record['rho'],
                                      next_rho=record['next_rho'], ratio=record['ratio'],
                                      mean_guard_pct=float(np.mean(guards)), max_guard_pct=max(guards),
                                      kl=last['kl'], clip_fraction=last['clipped'],
                                      value_heads=len(last['value_mse']), value_mse=last['value_mse']))
    output.mkdir(exist_ok=False)
    write(output/'summary.json', dict(selection=choose(root, nominal), scores=scores, pairs=pairs,
                                      training=diagnostics))
    csv_rows(output/'training.csv', training_rows)
    csv_rows(output/'trials.csv', rows)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('root', type=Path)
    parser.add_argument('nominal', type=Path)
    action = parser.add_mutually_exclusive_group(required=True)
    action.add_argument('--prepare', action='store_true')
    action.add_argument('--probe', type=Path, nargs='+')
    action.add_argument('--start', action='store_true')
    action.add_argument('--train', type=Path, nargs='+')
    action.add_argument('--lock', action='store_true')
    action.add_argument('--test', type=Path, nargs='+')
    action.add_argument('--replay', action='store_true')
    action.add_argument('--updates', type=Path)
    action.add_argument('--report', type=Path)
    parser.add_argument('--domain', type=int, default=91)
    parser.add_argument('--arms', nargs='+', choices=ENDPOINTS)
    parser.add_argument('--stop', type=int, default=UPDATES)
    parser.add_argument('--groups', nargs='+')
    args = parser.parse_args()
    if args.prepare:
        prepare(args.root, args.nominal, create=True)
    elif args.probe:
        probe(args.root, args.nominal, args.probe, args.domain, args.groups)
    elif args.start:
        warm_start(args.root, args.nominal, create=True)
    elif args.train:
        fit(args.root, args.nominal, args.train, args.domain, args.arms, args.stop)
    elif args.lock:
        guard(args.root, args.nominal, create=True)
    elif args.report:
        report(args.root, args.nominal, args.report)
    elif args.updates:
        check(not args.updates.exists(), 'Refuse to overwrite replay output')
        write(args.updates, replay_updates(args.root, args.nominal))
    else:
        if args.replay and not args.groups and not args.arms:
            probe(args.root, args.nominal, None, args.domain, None)
        compare(args.root, args.nominal, args.test, args.domain, args.arms, args.groups)
