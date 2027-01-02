"""Measure repeatability *after* the locked panel. No replacement or new seed.

Two deployed policies, one extra launch per held-out physical assignment.
Matching the task and random seed need not reproduce every particle step.
"""
import argparse
from concurrent.futures import ProcessPoolExecutor
from contextlib import ExitStack
from math import fsum
from pathlib import Path

import numpy as np

from v3_cycle_archive import open_prefix
from v3_cycle_contrast import contrast
from v3_cycle_design import artifact, read_plan, SEEDS
from v3_cycle_material import _trial
from v3_cycle_replay import load
from v3_cycle_run import digest, run_group, write
from v3_cycle_testbench import grid, pending, signature, verify_cell, verify_part
from v3_cycle_train import record_once
from v3_dataset import check

LABELS = ('frozen', 'adaptive'+str(SEEDS[0]))
STREAMS = ('csv', 'exec.csv', 'obs.jsonl', 'fixture.csv', 'medium.csv', 'drive.csv', 'contact.csv')


def allocation(plan):
    """Block by physical assignment, randomize the two orders independently."""
    rng = np.random.default_rng(63916)
    trials = plan['groups']['unseen']
    tasks = []
    for name in rng.permutation(trials):
        tasks.extend([str(name), str(label)] for label in rng.permutation(LABELS))
    return dict(arms=list(LABELS), planned={k:plan['planned'][k] for k in trials}, sequence=tasks,
                scope='repeatability of one fixed training seed and its initial policy',
                rule='retain originals and repeat scores separately, no substitution or re-ranking')


def registration(book):
    return dict(allocation(read_plan(book)), design=digest(book/'evaluation-plan.json'),
                code=digest(Path(__file__)))


def first(a, b, period):
    """Do not count an identical, right-censored prefix as identical histories."""
    check(a.ndim == b.ndim == 2 and a.shape[1] == b.shape[1] and period > 0,
          'Incompatible comparison streams')
    n = min(len(a), len(b))
    changed = np.flatnonzero((a[:n] != b[:n]).any(1))
    tick = int(changed[0])*period if len(changed) else None
    return dict(first_different=tick, first_missing=n*period if len(a) != len(b) else None,
                identical=tick is None and len(a) == len(b))


def pair(task):
    label, name, left, right, original, repeat = task
    check(original['actor'] == repeat['actor'] and original['spec'] == repeat['spec']
          and original['spec']['sample'] is None, 'Changed policy or assignment')
    with ExitStack() as stack:
        a, b = [_trial(stack.enter_context(open_prefix(f, name))) for f in (left, right)]
    check(a['scene'] == b['scene'] and a['identity'] == b['identity'] and
          a['identity'][1] == original['actor'] and a['identity'][2] == -1,
          'Changed observation or actor identity')
    x, y = [load(f/(name+'.index.json'))['members'] for f in (left, right)]
    matches = {s:x[name+'.'+s] == y[name+'.'+s] for s in STREAMS}
    timelines = {k:first(a[k], b[k], dt) for k,dt in
                 [('force',1), ('pose',1), ('obs',5), ('goals',5), ('action',5), ('cmd',1)]}
    check(not all(matches.values()) or all(v['identical'] for v in timelines.values()),
          'Equal raw recordings produced different decisions')
    values = [original['kg'], repeat['kg']]
    delta = None if None in values else values[1]-values[0]
    return label, name, dict(
        exact_streams=matches, exact_raw=all(matches.values()), timelines=timelines,
        native_onsets=[r['native']['native_1n'] for r in (original, repeat)],
        strict=[original['passed'],repeat['passed']], scored_outcome_changed=original['passed'] != repeat['passed'],
        exit_codes=[original['unity'],repeat['unity']], seconds=[original['seconds'],repeat['seconds']],
        measured_kg=values, measured_delta_kg=delta)


def stats(cells):
    v = list(cells.values())
    deltas = [abs(r['measured_delta_kg']) for r in v if r['measured_delta_kg'] is not None]
    return dict(n=len(v), exact_raw=sum(r['exact_raw'] for r in v),
                same_actions=sum(r['timelines']['action']['identical'] for r in v),
                same_commands=sum(r['timelines']['cmd']['identical'] for r in v),
                flips=sum(r['scored_outcome_changed'] for r in v), measured_pairs=len(deltas),
                mean_abs_kg=fsum(deltas)/len(deltas) if deltas else None,
                max_abs_kg=max(deltas, default=None))


def execute(book, root, nominal, p, projects, jobs):
    actors = {k:artifact(book, k) for k in LABELS}
    to_do = {k:set(pending(root/k, actors[k], nominal, p['planned'], 'repeat')) for k in LABELS}
    queue = [(root/k, actors[k], [name]) for name,k in p['sequence'] if name in to_do[k]]
    if queue:
        run_group(queue, nominal, projects)
    for label in LABELS:
        verify_cell(root/label, actors[label], nominal, p['planned'], jobs, role='repeat')


def report(book, test, root, nominal, panel, spec, p, jobs):
    original, repeated, proof, tasks = {}, {}, {}, []
    cells = {label:{} for label in LABELS}
    for label in LABELS:
        folder = root/label
        verify_part(folder, digest(artifact(book, label)), nominal, p['planned'], 'repeat')
        proof[label] = signature(folder, p['planned'])
        check(proof[label] == load(folder/'verified.json'), 'Unverified repeat')
        original[label] = {k:panel[label][k] for k in p['planned']}
        repeated[label] = load(folder/'evaluation.json')
        check(set(repeated[label]) == set(p['planned']), 'Unbalanced repeats')
        for name, row in original[label].items():
            tasks.append((label,name,test/name[:2]/label,folder,row,repeated[label][name]))
    with ProcessPoolExecutor(max_workers=jobs) as pool:
        for label, name, row in pool.map(pair, tasks):
            cells[label][name] = row
    cluster = {k:spec['cluster'][k] for k in p['planned']}

    def compare(a, b):
        result = contrast({'left':a}, {'right':b}, cluster=cluster, bootstrap=10000, seed=4105)
        return dict(left=result['base']['qeff_tph'], right=result['candidate']['qeff_tph'],
                    left_pass=result['base']['passed'], right_pass=result['candidate']['passed'],
                    delta=result['paired']['qeff_diff_tph'], paired=result['cells'])

    base, target = LABELS
    outputs = dict(within={label:compare(original[label], repeated[label]) for label in LABELS},
                   original=compare(original[base], original[target]),
                   repeat=compare(repeated[base], repeated[target]))
    record_once(root/'report.json', dict(plan=digest(root/'plan.json'), evidence=proof,
                seal=digest(test/'sealed.json'), pairs=cells, contrasts=outputs,
                results={k:stats(v) for k,v in cells.items()}))


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    for field in ('book','test','root','nominal'):
        cli.add_argument(field, type=Path)
    cli.add_argument('projects', nargs='*', type=Path)
    cli.add_argument('--jobs', default=4, type=int)
    cli.add_argument('--prepare', action='store_true')
    args = cli.parse_args()
    plan = registration(args.book)
    if args.prepare:
        check(not args.test.exists() and not args.projects, 'Register before testing')
        args.root.mkdir(exist_ok=False, parents=True)
        write(args.root/'plan.json', plan)
    else:
        check(args.jobs > 0 and load(args.root/'plan.json') == plan, 'Invalid repeat protocol')
        panel, manifest = grid(args.book, args.test, args.nominal)
        if args.projects:
            execute(args.book, args.root, args.nominal, plan, args.projects, args.jobs)
        report(args.book, args.test, args.root, args.nominal, panel, manifest, plan, args.jobs)
