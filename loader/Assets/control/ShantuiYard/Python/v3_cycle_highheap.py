"""Rebuild and audit post-hoc speed and steering settings on full cycles.

Use the same trained actor throughout. Never edits the original model, course,
test plan or action limits. After training, 'known' selects two earlier high
peaks plus the final development tasks. 'sealed' requires the full primary panel.
"""
import argparse
from concurrent.futures import ProcessPoolExecutor
from math import fsum, sqrt
from pathlib import Path

import numpy as np

from v3_cycle_courses import draws
from v3_cycle_design import read_plan
from v3_cycle_distance import evaluate
from v3_cycle_factor import metrics
from v3_cycle_force import episode
from v3_cycle_replay import load
from v3_cycle_run import CycleActor, digest, run_group
from v3_cycle_testbench import grid, pending, signature, verify_cell, verify_part
from v3_cycle_train import record_once
from v3_dataset import check

PARENTS = ((521, 4), (643, 5), (417, 8), (521, 8), (643, 8))
ARMS = ('original', 'blend', 'joint-high')


def settings(weights, arm):
    check(arm in ARMS[1:] and weights['slowdown'].dtype == np.float32 and
          np.array_equal(weights['slowdown'], np.array([.28, 0.], np.float32)), 'Unexpected speed prior')
    out = dict(weights, slowdown=np.asarray([.25, .32], np.float32))
    if arm == 'joint-high':
        out['log_turn'] = weights['log_turn'].copy()
        out['log_turn'][2] = np.log(.050)
    return out


def variant(source, nominal, target, arm, create=False):
    sha = digest(nominal)
    CycleActor(source, sha)
    with np.load(source, allow_pickle=False) as w:
        expected = settings(dict(w), arm)
    if create and not target.exists():
        target.parent.mkdir(parents=True, exist_ok=True)
        with target.open('xb') as out:
            np.savez_compressed(out, **expected)
    with np.load(target, allow_pickle=False) as z:
        check(set(z.files) == set(expected) and len(z.files) == len(expected), 'Changed parameter set')
        for k, x in expected.items():
            y = z[k]
            check(y.shape == x.shape and y.dtype == x.dtype and y.tobytes() == x.tobytes(),
                  'Unexpected edit in '+k)
    CycleActor(target, sha)


def order(tasks, part, arm):
    rng = np.random.default_rng(229401)
    other = np.random.default_rng(47730)
    for key in ('known', 'sealed'):
        keys = [(k, n) for k, rows in tasks.items() if (k == 'g4') == (key == 'sealed') for n in rows]
        indices = rng.permutation(keys).tolist()
        if arm == 'joint-high':
            indices = other.permutation(indices).tolist()
        if part == key:
            return indices
    raise ValueError('Unrecognized partition')


def allocation(book, nominal, part):
    plan = read_plan(book)
    tasks, paths, models = {}, {}, {}
    for seed, i in PARENTS:
        label = f's{seed}n{i:02}'
        base = book/str(seed)/'adaptive'
        src = base/f'save{i:02}'
        paths[label] = base/f'dev{i:02}'
        models[label] = src/'actor.npz'
        step = load(src/'step.json')
        check(step['advance'] and step['evaluation'] == digest(paths[label]/'evaluation.json') and
              load(src/'update.json')['actor'] == digest(models[label]), 'Wrong parent checkpoint')
        samples = draws(i, seed, True)
        verify_part(paths[label], digest(models[label]), nominal, samples, role='dev')
        signature(paths[label], samples)
        tasks[label] = {k:t for k, t in samples.items() if t['height'] > 1.05}
        check(len(tasks[label]) == 4 and {v['medium'] for v in tasks[label].values()} == {'sand', 'rock'},
              'Changed development allocation')
    tasks['g4'] = {n:v for n, v in plan['planned'].items() if n[:2] == 'g4'}
    paths['g4'] = book.parent/'confirm/g4/adaptive417'
    models['g4'] = models['s417n08']
    if part == 'sealed':
        grid(book, book.parent/'confirm', nominal)
    return tasks, paths, models


def collect(book, out, nominal, part, projects=(), jobs=4):
    tasks, paths, models = allocation(book, nominal, part)
    labels = [k for k in tasks if (k == 'g4') == (part == 'sealed')]
    role = 'negative' if part == 'sealed' else 'diagnostic'
    folders = {k:[paths[k]] for k in labels}
    for arm in ARMS[1:]:
        actors, todo = {}, {}
        for label in labels:
            dest = out/arm/label
            folders[label].append(dest)
            actor = out/arm/(('s417n08' if label == 'g4' else label)+'.npz')
            actors[label] = actor
            variant(models[label], nominal, actor, arm, create=bool(projects))
            if projects:
                todo[label] = pending(dest, actor, nominal, tasks[label], role)
        if projects:
            queue = [(out/arm/k, actors[k], [n]) for k, n in order(tasks, part, arm) if n in todo[k]]
            if queue:
                run_group(queue, nominal, projects)
        for label in labels:
            dest = out/arm/label
            if projects:
                verify_cell(dest, actors[label], nominal, tasks[label], jobs, role)
            verify_part(dest, digest(actors[label]), nominal, tasks[label], role=role)
            check(signature(dest, tasks[label]) == load(dest/'verified.json'), 'Changed trial')
    work = [(k, n, spec, folders[k]) for k in labels for n, spec in tasks[k].items()]
    with ProcessPoolExecutor(jobs) as pool:
        return summarize(list(pool.map(audit, work)))


def audit(job):
    label, name, spec, paths = job
    group = {}
    for arm, folder in zip(ARMS, paths, strict=True):
        row = load(folder/'evaluation.json')[name]
        check(row['spec'] == spec and row['actor'] == load(folder/'protocol.json')['actor'],
              'Changed trial pairing')
        travel = evaluate(folder/name)
        force = episode(folder, name, row)
        group[arm] = dict(row=row, both=force['both'], complete=travel['route_complete'],
                          loaded=travel['groups']['loaded_forward'])
    return label, name, group


def summarize(trials):
    groups = [g for _, _, g in trials]
    check(groups and len(set((k, n) for k, n, _ in trials)) == len(groups), 'Missing or duplicated trial')
    matched = [g for g in groups if all(g[a]['complete'] for a in ARMS)]
    result = {}
    for arm in ARMS:
        rows = [g[arm]['row'] for g in groups]
        length = fsum(g[arm]['loaded']['weight_m'] for g in matched)
        square = fsum(g[arm]['loaded']['integral_m3'] for g in matched)
        result[arm] = dict(metrics(rows), drive=sum(r['drive']['drive_guard'] for r in rows),
                           simultaneous=sum(g[arm]['both'] or 0 for g in groups),
                           matched=len(matched), loaded_m=length,
                           loaded_mm=1000.*sqrt(square/length) if length else None)
    return result


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    for arg in ('book', 'out', 'nominal'):
        parser.add_argument(arg, type=Path)
    parser.add_argument('part', choices=('known', 'sealed'))
    parser.add_argument('projects', nargs='*', type=Path,
                        help='Only pass isolated copies to acquire trials. Omit to re-audit existing data.')
    args = parser.parse_args()
    result = collect(args.book, args.out, args.nominal, args.part, args.projects)
    record_once(args.out/('highheap-'+args.part+'.json'), result)
    for label, row in result.items():
        print(label, row)
