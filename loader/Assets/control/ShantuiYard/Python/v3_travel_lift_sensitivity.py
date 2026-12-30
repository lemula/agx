"""Post-development check of the lift ranking's sensitivity to process exits.

Freeze before running any known or fresh cases. Keep the selected variant and
every original outcome. Test the next counterfactual ranking with the same
parents, protocols and zero controls. Never feed these outcomes into selection.
"""
import argparse
from pathlib import Path

import numpy as np

from v3_collect import write
from v3_trace import check
from v3_travel_backend import configured
from v3_travel_data import validate
from v3_travel_lift import ledger, lock, order, prepare
from v3_travel_lift_fit import extend, read, verify
from v3_travel_lift_report import (aggregate, comparison, decision, metadata,
                                   outcome, sections, stroke)
from v3_travel_report import csv_rows
from v3_travel_run import digest, freeze, run_queue
from v3_travel_runtime import LIFT


def alternative(scores):
    """Remove only the process-status tie-breaker on a copy of development scores."""
    actual = order(scores)
    other = order({k: dict(v, bad_exit=0) for k, v in scores.items()})
    return actual, other


def pairs(entries):
    """Match every held-out task in both original arms, including recovery probes."""
    for name, info in entries.items():
        _, group, arm, *rest = name.split('/')
        if group not in ('known', 'test') or arm != 'zero':
            continue
        check(len(rest) == 1, 'Unexpected scope')
        variant = f'lift/{group}/trained/{rest[0]}'
        target = f'lift/{group}/sensitivity/{rest[0]}'
        check(all(info[k] == entries[variant][k] for k in ('parent', 'tasks', 'role', 'source')),
              'Unpaired counterfactual')
        yield target, name, variant


def manifest(root, nominal, create=False):
    base, design = prepare(root, nominal)
    src = lock(root, nominal)
    selection = read(base/'selection.json')
    actual, other = alternative(selection['scores'])
    method = other[0]
    check(actual == selection['ranking'] and selection['winner'] == actual[0] != method,
          'Need different rankings before testing a sensitivity arm')
    plans = list(pairs(src))
    folder = base/'sensitivity'
    if create:
        check(not any(list((root/g).glob('*.run.json')) or list((root/g).glob('*.exec.csv'))
                      for triplet in plans for g in triplet[1:]), 'Already observed an assigned test')
        folder.mkdir()
    weights = design['methods'][method]
    groups, verified = {}, set()
    for label, anchor, selected in plans:
        orig = src[anchor]
        parent = root/orig['parent']/'actor.npz'
        model = 'lift/actors/'+method+'/m'+digest(parent)[:18]
        actor = root/model/'actor.npz'
        if actor not in verified:
            if create and not actor.exists():
                extend(parent, actor, nominal, weights)
            verify(parent, actor, nominal, weights)
            verified.add(actor)
        if create:
            freeze(root/label, actor, nominal, orig['tasks'], orig['role'], runtime=LIFT)
        p = read(root/label/'protocol.json')
        check(p['role'] == orig['role'] and p['trials'] == orig['tasks']
              and p['nominal_sha256'] == digest(nominal) and p['actor_sha256'] == digest(actor)
              and all(p[k] == v for k, v in design['runtime'].items()), 'Changed sensitivity case')
        groups[label] = dict(model=model, actor=digest(actor), parent=orig['parent'], source=orig['source'],
                             method=method, tasks=orig['tasks'], role=orig['role'], anchor=anchor,
                             selected=selected, protocol=digest(root/label/'protocol.json'))
    check(len(groups) == 21 and sum(len(g['tasks']) for g in groups.values()) == 88,
          'Need all 16 historical and 72 fresh sensitivity cases')
    record = dict(study=digest(base/'manifest.json'), code=digest(Path(__file__)), ranking=actual,
                  without_exit=other, groups=groups)
    if create:
        write(folder/'manifest.json', record)
    check(read(folder/'manifest.json') == record, 'Changed sensitivity test')
    return groups


def execute(root, nominal, projects, domain, group):
    entries = manifest(root, nominal)
    chosen = {k:v for k, v in entries.items()
              if (group == 'known' and k.startswith('lift/known/'))
              or k == 'lift/test/sensitivity/'+group}
    check(chosen and 1 <= domain <= 102-len(projects), 'Invalid task selection')
    todo = [(root/k, root/v['model']/'actor.npz', task) for k, v in chosen.items() for task in v['tasks']
            if not (root/k/(task+'.run.json')).exists()]
    if todo:
        with configured(projects, LIFT):
            run_queue(todo, nominal, projects, domain)
    for name, entry in chosen.items():
        if not (root/name/'evaluation.json').exists():
            validate(root/name, root/entry['model']/'actor.npz', nominal)
        ledger(root, name, entry)


def report(root, nominal, output):
    entries = manifest(root, nominal)
    episodes, windows, against_zero, against_selected = [], [], [], []
    for name, entry in entries.items():
        folder = root/name
        parent = root/entry['parent']/'actor.npz'
        with np.load(root/entry['model']/'actor.npz', allow_pickle=False) as params:
            kernel = params['lift_kernel']
        for key, row in ledger(root, name, entry).items():
            meta = metadata(name, key, entry, row)
            _, _, offset, delta, details = decision(folder, key, row, parent, kernel, nominal)
            episodes.append(dict(**meta, **outcome(row), **details))
            for label, sub in sections(row).items():
                windows.append(dict(**meta, **stroke(folder, key, sub, offset, delta, label)))
            against_zero.append(comparison(root, meta, row, entry['anchor']))
            against_selected.append(comparison(root, meta, row, entry['selected']))
    check(len(episodes) == len(against_zero) == len(against_selected) == 88, 'Incomplete sensitivity study')
    totals = {}
    for group in ('known', 'test'):
        def subset(rows):
            return [r for r in rows if r['group'] == group]
        for label, controls in [('zero', against_zero), ('selected', against_selected)]:
            totals[group+'/'+label] = aggregate(subset(episodes), subset(windows), subset(controls))
    output.mkdir(exist_ok=False)
    write(output/'summary.json', dict(totals=totals))
    for k, records in [('missions', episodes), ('windows', windows), ('zero', against_zero),
                       ('selected', against_selected)]:
        csv_rows(output/(k+'.csv'), records)


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('root', type=Path)
    cli.add_argument('nominal', type=Path)
    action = cli.add_mutually_exclusive_group(required=True)
    action.add_argument('--freeze', action='store_true')
    action.add_argument('--run', type=Path, nargs='+')
    action.add_argument('--report', type=Path)
    cli.add_argument('--domain', type=int, default=71)
    cli.add_argument('--group', choices=('known', 'empty', 'pose', 'haul', 'loop', 'noise'))
    args = cli.parse_args()
    if args.freeze:
        manifest(args.root, args.nominal, create=True)
    elif args.run:
        execute(args.root, args.nominal, args.run, args.domain, args.group)
    else:
        report(args.root, args.nominal, args.report)
