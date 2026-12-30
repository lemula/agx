"""Replay all development trajectories with nonzero temporal basis functions.

This is a side-effect audit of a selected intervention on its calibration
population. The eight existing development pairs are used exactly once.
The other 63 assignments receive both the zero and selected kernel.
"""
import argparse
from pathlib import Path

import numpy as np

from v3_collect import write
from v3_trace import check
from v3_travel_data import validate
from v3_travel_lift import ARMS, ledger, lock, prepare, prescribed
from v3_travel_lift_fit import extend, read, verify
from v3_travel_lift_report import compare, decision, outcome, stroke
from v3_travel_report import csv_rows
from v3_travel_run import digest, freeze, run_queue
from v3_travel_runtime import LIFT, install


def population(root, design):
    stats = read(root/'lift/fit.json')
    prior = {p+'/'+k: f'd{j+1:02}' for j, (p, m, k, *_) in enumerate(design['cases']['development'])}
    records, selected = {}, 0
    for r in stats['trials']:
        if r['active'] == 0:
            check(not r['has_rise'], 'Unaccounted large motion')
            continue
        source = r['source']
        name = prior.get(source)
        if name is None:
            selected += 1
            name = f'r{selected:02}'
        path = Path(source)
        parent = str(path.parents[1])
        k = path.name
        role, tasks = prescribed(root, str(path.parent), parent, k)
        check(role == 'test' and name not in records, 'Wrong calibration subset')
        records[name] = dict(source=source, parent=parent, role=role, tasks=tasks,
                             small=r['peak_mm'] <= .1, peak_mm=r['peak_mm'], rise=r['has_rise'],
                             large_hint=r['peak_prediction_mm'] > .5)
    check(len(records) == 71 and selected == 63, 'Unexpected number of active histories')
    return records


def plan(root, nominal, create=False):
    base, design = prepare(root, nominal)
    path = base/'specificity'
    if create:
        path.mkdir()
    target = dict(study=digest(base/'plan.json'), code=digest(Path(__file__)),
                  trials=population(root, design))
    if create:
        write(path/'plan.json', target)
    check(read(path/'plan.json') == target, 'Changed side-effect protocol')
    return path, design, target['trials']


def groups(root, nominal, create=False):
    path, design, trials = plan(root, nominal)
    source = lock(root, nominal)
    winner = read(root/'lift/selection.json')['winner']
    entries, pairs, verified = {}, {}, set()
    for label, info in trials.items():
        pairs[label] = {}
        for arm in ARMS:
            method = 'zero' if arm == 'zero' else winner
            if label.startswith('d'):
                name = 'lift/development/'+method+'/'+label
                v = source[name]
                check(v['tasks'] == info['tasks'] and v['parent'] == info['parent'], 'Wrong existing arm')
            else:
                name = 'lift/specificity/'+arm+'/'+label
                parent = root/info['parent']/'actor.npz'
                model = 'lift/actors/'+method+'/m'+digest(parent)[:18]
                actor = root/model/'actor.npz'
                if actor not in verified:
                    w = design['methods'][method]
                    if create and not actor.exists():
                        extend(parent, actor, nominal, w)
                    verify(parent, actor, nominal, w)
                    verified.add(actor)
                if create:
                    freeze(root/name, actor, nominal, info['tasks'], info['role'], runtime=LIFT)
                p = read(root/name/'protocol.json')
                check(p['trials'] == info['tasks'] and p['role'] == info['role'] and
                      p['nominal_sha256'] == digest(nominal) and p['actor_sha256'] == digest(actor) and
                      all(p[k] == w for k, w in design['runtime'].items()), 'Wrong side-effect assignment')
                entries[name] = dict(model=model, method=method, parent=info['parent'],
                                     source=str(Path(info['source']).parent), role=info['role'],
                                     tasks=info['tasks'], actor=digest(actor),
                                     protocol=digest(root/name/'protocol.json'))
            pairs[label][arm] = name
    result = dict(selection=digest(root/'lift/selection.json'), plan=digest(path/'plan.json'),
                  groups=entries, keys=pairs)
    if create:
        write(path/'manifest.json', result)
    check(read(path/'manifest.json') == result, 'Changed specificity arms')
    return source, entries, trials, pairs


def run(root, nominal, projects, domain, lo, hi):
    _, entries, _, pairs = groups(root, nominal)
    chosen = [pairs[f'r{i:02}'][arm] for i in range(lo, hi+1) for arm in ARMS]
    queue = [(root/name, root/entries[name]['model']/'actor.npz', k) for name in chosen
             for k in entries[name]['tasks'] if not (root/name/(k+'.run.json')).exists()]
    if queue:
        try:
            for project in projects:
                install(project, LIFT)
            run_queue(queue, nominal, projects, domain)
        finally:
            for project in projects:
                install(project, None)
    for name in chosen:
        e = entries[name]
        if not (root/name/'evaluation.json').exists():
            validate(root/name, root/e['model']/'actor.npz', nominal)
        ledger(root, name, e)


def result(folder, entry, row, key, root, nominal):
    with np.load(root/entry['model']/'actor.npz') as data:
        kernel = data['lift_kernel']
    _, _, offset, delta, active = decision(folder, key, row, root/entry['parent']/'actor.npz', kernel, nominal)
    q = stroke(folder, key, row, offset, delta, 'haul')
    return dict(**outcome(row), first_change=active['first_changed'], lifted=q['lifted'],
                rise_peak=q['max_mm'], low_peak=q['min_mm'], both=q['both'], rms_mm=q['rms_mm'],
                over_2mm=q['over_2mm'], max_target=q['target_peak_mm'], max_tracking=q['tracking_peak_mm'])


def summary(rows):
    return dict(n=len(rows), changed=sum(r['new_lifted'] > 0 for r in rows),
                paired_change=sum(r['matched_change'] for r in rows), identical=sum(r['same'] for r in rows),
                base_pass=sum(r['base_passed'] for r in rows), new_pass=sum(r['new_passed'] for r in rows),
                improved=sum(r['new_physical'] and not r['base_physical'] for r in rows),
                worse=sum(not r['new_physical'] and r['base_physical'] for r in rows),
                **{k+'_'+metric:fn(r[k+'_'+metric] for r in rows)
                   for k in ('base', 'new') for metric, fn in
                   [('lift_mm', max), ('rise_peak', max), ('low_peak', min), ('over_2mm', sum),
                    ('motor_outside', sum), ('both', sum), ('max_target', max), ('max_tracking', max)]})


def report(root, nominal, output):
    original, entries, trials, pairs = groups(root, nominal)
    entries = {**original, **entries}
    rows = []
    for label, data in trials.items():
        k, = data['tasks']
        folders = [pairs[label][a] for a in ARMS]
        items = [ledger(root, f, entries[f])[k] for f in folders]
        values = [result(root/f, entries[f], row, k, root, nominal) for f, row in zip(folders, items)]
        same = compare(root/folders[0], root/folders[1], k, *items)
        rows.append(dict(label=label, source=data['source'], parent=data['parent'], small=data['small'],
                         rise=data['rise'], large=data['large_hint'], old_peak=data['peak_mm'],
                         zero=folders[0], trained=folders[1], **same,
                         **{prefix+'_'+name:v for prefix, info in zip(('base', 'new'), values)
                            for name, v in info.items()}))
    sets = dict(all=rows, development=[r for r in rows if r['label'][0] == 'd'],
                extra=[r for r in rows if r['label'][0] == 'r'],
                low_risk=[r for r in rows if r['small']],
                high_hint_low_risk=[r for r in rows if r['small'] and r['large']],
                rises=[r for r in rows if r['rise'] and r['old_peak'] <= 2.],
                small_motion=[r for r in rows if not r['rise']])
    check(len(sets['rises']) == 32 and len(sets['high_hint_low_risk']) == 8, 'Incomplete controls')
    output.mkdir(exist_ok=False)
    write(output/'summary.json', {k:summary(v) for k, v in sets.items()})
    csv_rows(output/'specificity.csv', rows)


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('root', type=Path)
    cli.add_argument('nominal', type=Path)
    cli.add_argument('--domain', type=int, default=71)
    cli.add_argument('--first', type=int, default=1)
    cli.add_argument('--last', type=int, default=63)
    mode = cli.add_mutually_exclusive_group(required=True)
    mode.add_argument('--plan', action='store_true')
    mode.add_argument('--lock', action='store_true')
    mode.add_argument('--report', type=Path)
    mode.add_argument('--run', type=Path, nargs='+')
    args = cli.parse_args()
    if args.plan:
        plan(args.root, args.nominal, True)
    elif args.lock:
        groups(args.root, args.nominal, True)
    elif args.report:
        report(args.root, args.nominal, args.report)
    else:
        if not 1 <= args.first <= args.last <= 63:
            cli.error('Expected a nonempty interval of cases 1 to 63')
        run(args.root, args.nominal, args.run, args.domain, args.first, args.last)
