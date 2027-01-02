"""Supplementary high-heap 2 x 2 probe, separate from the primary panel.

Turn off ONLY the learned actor's fixed forward-bend cruise feature, both for
the initial actor and for each adaptive checkpoint. Reuse the declared first
seed's negative control, do not repeat it. No tuning on any of these outcomes.
"""
import argparse
from contextlib import ExitStack
from math import fsum
from pathlib import Path

import numpy as np

from v3_cycle_archive import open_prefix
from v3_cycle_arms import transform
from v3_cycle_design import artifact, read_plan, SEEDS
from v3_cycle_material import _trial
from v3_cycle_mechanism import MAIN, interventions
from v3_cycle_replay import load
from v3_cycle_run import digest, write
from v3_cycle_testbench import collect, grid, signature, verified_plan, verify_part
from v3_cycle_train import record_once
from v3_dataset import check

LABELS = ['frozen']+['adaptive'+str(s) for s in SEEDS]


def allocation(plan, mechanism):
    draws = interventions(plan)['no_preview']
    selected = next(row for row in mechanism['sequence'] if row['arm'] == 'no_preview')
    check(selected['assignment'] == draws and mechanism['main'] == MAIN, 'Unrelated lesion')
    rng = np.random.default_rng(43579)
    jobs = []
    for k in rng.permutation([label for label in LABELS if label != MAIN]):
        jobs.append(dict(arm=str(k), trials=[str(n) for n in rng.permutation(list(draws))]))
    return dict(arms=LABELS, jobs=jobs, assignment=draws, reuse=MAIN, limit_ticks=plan['max_ticks'],
                comparison='post-training preview ablation, no policy retuning',
                outcomes=['lift_mm', 'excess over 2 mm', 'complete haul time', 'strict Qeff'],
                limitations='Two clusters only. Missing haul stays missing. Keep every task failure.')


def registration(book, mechanism):
    return dict(allocation(read_plan(book), load(mechanism/'plan.json')),
                design=digest(book/'evaluation-plan.json'), mechanism=digest(mechanism/'plan.json'),
                script=digest(Path(__file__)))


def prepare(book, mechanism, root):
    record = registration(book, mechanism)
    root.mkdir(exist_ok=False, parents=True)
    write(root/'plan.json', record)


def checked(book, test, mechanism, root, nominal):
    _, key = verified_plan(book, test, nominal)
    p = load(root/'plan.json')
    check(p == registration(book, mechanism), 'Changed high-heap study')
    return p, key


def paths(root, mechanism, label):
    stem = mechanism/'no_preview' if label == MAIN else root/label
    return stem, stem.with_suffix('.npz'), stem.with_suffix('.json')


def verify_lesion(original, variant, meta, key):
    r = load(meta)
    check(r['parent'] == key == digest(original) and r['result'] == digest(variant)
          and r['changed'] == ['slowdown'] and r['intervention'] == 'no_preview',
          'Unexpected parameter change')
    with np.load(original, allow_pickle=False) as a, np.load(variant, allow_pickle=False) as b:
        check(set(a.files) == set(b.files) and
              np.array_equal(a['slowdown'], np.array([.28, 0.], np.float32)) and
              np.array_equal(b['slowdown'], np.zeros(2, np.float32)) and
              all(np.array_equal(a[k], b[k]) for k in a.files if k != 'slowdown'),
              'Intervention is not isolated')


def execute(book, test, mechanism, root, nominal, projects, start=0, count=3):
    p, key = checked(book, test, mechanism, root, nominal)
    check(0 <= start < start+count <= len(p['jobs']), 'Invalid group')
    for group in p['jobs'][start:start+count]:
        label = group['arm']
        folder, variant, meta = paths(root, mechanism, label)
        actor = artifact(book, label)
        assignment = {k:p['assignment'][k] for k in group['trials']}
        if not variant.exists():
            write(meta, transform(actor, nominal, variant, 'no_preview'))
        verify_lesion(actor, variant, meta, key['actors'][label])
        collect(folder, variant, nominal, assignment, projects, role='negative')


def first_shift(off, on):
    check(off['scene'] == on['scene'] and off['identity'][0] == on['identity'][0] and
          off['identity'][2] == on['identity'][2] == -1, 'Invalid prefix context')
    n = min(len(t['action']) for t in (off, on))
    changed = off['action'][:n] != on['action'][:n]
    indices = np.flatnonzero(changed.any(axis=1))
    m = min(len(t['cmd']) for t in (off, on))
    different = np.flatnonzero((off['cmd'][:m] != on['cmd'][:m]).any(axis=1))
    receipt = int(different[0]) if len(different) else None
    out = dict(speed_first=False, matched=False, command_tick=receipt, action_tick=None, axes=[])
    if len(indices):
        i = int(indices[0])
        axes = np.flatnonzero(changed[i]).tolist()
        same = (np.array_equal(off['obs'][:i+1], on['obs'][:i+1]) and
                np.array_equal(off['cmd'][:i*5], on['cmd'][:i*5]) and
                np.array_equal(off['grid'], on['grid']))
        out.update(action_tick=i*5, axes=axes, matched=same,
                   speed_first=bool(same and axes == [0] and receipt is not None and receipt >= i*5))
    return out


def metrics(rows):
    ok = [r for r in rows if r['passed']]
    measured = [r['physical']['lift_mm'] for r in rows if r['physical'].get('lift_mm') is not None]
    # A complete EnterDock leg is observable only after the supervisor
    # advances beyond it. No treating an aborted short leg as a time saving.
    legs = [r['drive']['stage_steps'] for r in rows]
    complete = [s for s in legs if s.get('ExitBay') and s.get('EnterDock') and s.get('Raise')]
    seconds = fsum(r['seconds'] if r['passed'] else 155. for r in rows)
    return dict(n=len(rows), passed=len(ok), qeff_tph=3.6*fsum(r['kg'] for r in ok)/seconds,
                measured=len(measured), excess=sum(x > 2. for x in measured),
                peak_mm=max(measured, default=None), complete=len(complete),
                mean_haul_s=fsum((s['ExitBay']+s['EnterDock'])*.01 for s in complete)/len(complete)
                if complete else None,
                motor_ticks=sum(r['drive']['motor_limit_any'] for r in rows),
                steps=sum(r['ticks'] for r in rows),
                corrected=sum(r['drive']['combined_outside'] for r in rows))


def summarize(book, test, mechanism, root, nominal):
    p, key = checked(book, test, mechanism, root, nominal)
    panel, _ = grid(book, test, nominal)
    result = {}
    for label in LABELS:
        folder, variant, meta = paths(root, mechanism, label)
        verify_lesion(artifact(book, label), variant, meta, key['actors'][label])
        verify_part(folder, digest(variant), nominal, p['assignment'], role='negative')
        check(signature(folder, p['assignment']) == load(folder/'verified.json'), 'Evidence changed')
        off = load(folder/'evaluation.json')
        on = {name:panel[label][name] for name in p['assignment']}
        check(set(on) == set(off) and all(off[name]['spec'] == on[name]['spec'] and
              off[name]['actor'] == digest(variant) for name in on), 'Unmatched high-heap trial')
        pairs = {}
        for name in on:
            with ExitStack() as stack:
                a, b = [_trial(stack.enter_context(open_prefix(src, name)))
                        for src in (folder, test/name[:2]/label)]
                evidence = first_shift(a, b)
            x, y = (data[name]['physical']['lift_mm'] for data in (off, on))
            pairs[name] = dict(evidence, off_mm=x, on_mm=y,
                               delta_mm=y-x if None not in (x, y) else None,
                               passed=[off[name]['passed'], on[name]['passed']])
        result[label] = dict(off=metrics(list(off.values())), on=metrics(list(on.values())),
                             pairs=pairs, speed_first=sum(v['speed_first'] for v in pairs.values()))
    record_once(root/'result.json', dict(plan=digest(root/'plan.json'), cells=result))
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for k in ('book', 'test', 'mechanism', 'root', 'nominal'):
        parser.add_argument(k, type=Path)
    parser.add_argument('projects', nargs='*', type=Path)
    parser.add_argument('--prepare', action='store_true')
    parser.add_argument('--start', type=int, default=0)
    parser.add_argument('--count', type=int, default=3)
    parser.add_argument('--summarize', action='store_true')
    a = parser.parse_args()
    if a.prepare:
        prepare(a.book, a.mechanism, a.root)
    args = (a.book, a.test, a.mechanism, a.root, a.nominal)
    if a.projects:
        execute(*args, a.projects, a.start, a.count)
    if a.summarize:
        summarize(*args)


if __name__ == '__main__':
    main()
