"""Audit correction exposure in closed high-heap panels without changing any command.

Report durations, locations and overlap, not hypothetical unprotected trajectories.
The denominators include failed attempts and retain the original physical clock.
"""
import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from v3_cycle_archive import open_prefix
from v3_cycle_replay import DELTA, arrays, load
from v3_cycle_run import digest
from v3_cycle_train import record_once
from v3_dataset import check
from v3_drive_audit import intervention
from v3_travel_capacity import runs

ARMS = {'factor': ('original', 'speed', 'return', 'joint'),
        'poses': ('original', 'joint', 'effort')}
WINDOWS = {'factor': 30, 'poses': 36, 'history': 3}


def profile(stages, locked, changed, lower, steering, gamma, requested):
    """Form a union on each accepted tick. Adjacent ticks can cross a stage boundary."""
    n = len(stages)
    check(n > 0 and all(x.dtype == bool and x.shape == (n,) for x in
          (locked, changed, lower, steering)) and not (steering & ~lower).any(),
          'Missing intervention or inconsistent steering event')
    check(np.shape(gamma) == np.shape(requested) == (n,) and
          np.isfinite(gamma).all() and np.isfinite(requested).all(), 'Bad steering clock')
    active = ~locked
    corrected = active & (changed | lower)
    steer = active & steering

    def spans(flags):
        return [[int(i), int(j)] for i, j in runs(flags)]

    def count(flags):
        return dict(Counter(np.asarray(stages)[flags].tolist()))

    events = spans(steer)
    peak = None
    if events:
        i, j = max(events, key=lambda x: x[1]-x[0])
        peak = dict(start=i, end=j, start_stage=stages[i], end_stage=stages[j-1],
                    max_abs_rad=float(np.max(np.abs(gamma[i:j]))),
                    outward=int(np.count_nonzero(gamma[i:j]*requested[i:j] > 0.)))
    return dict(ticks=n, locked=int(locked.sum()), upper_only=int((active & changed & ~lower).sum()),
                lower_only=int((active & ~changed & lower).sum()),
                overlap=int((active & changed & lower).sum()), lower_locked=int((locked & lower).sum()),
                corrected=int(corrected.sum()), steering=int(steer.sum()), stages=count(corrected),
                steering_stages=count(steer), corrections=spans(corrected),
                steering_runs=events, longest=peak)


def extract(folder, k, row):
    spec = load(folder/'protocol.json')
    check(spec['actor'] == row['actor'] and spec['trials'][k] == row['spec'] and
          row['name'] == k and not spec['teacher'] and row['scope'] == 'full' and
          row['spec']['sample'] is None, 'Only deterministic deployment histories')
    with open_prefix(folder, k) as path:
        history, sent, drive, _ = arrays(path, spec, row['spec'])
    n = len(sent)
    stage = [x['stage_pre'] for x in history[:n]]
    flags = [x['travel'] for x in history[:n]]
    upper = np.abs(np.array([x['raw'] for x in flags])-sent) / (5.*DELTA) > .01
    locked = np.array([x['lock'] for x in flags])
    gamma = np.array([x['obs']['gamma'] for x in history[:n]])
    keys = ('hinge_block', 'target_clamp', 'windup_clamp')
    steer = np.logical_or.reduce([drive[key] for key in keys])
    result = profile(stage, locked, upper.any(1), intervention(drive), steer, gamma, sent[:, 1])
    info = row['drive']
    check(n == row['ticks'] == info['steps'] and
          info['axis_outside'] == upper[~locked].sum(0).tolist() and info['lock'] == result['locked'] and
          info['stage_outside'] == result['stages'] and info['stage_steps'] == dict(Counter(stage)) and
          info['combined_outside'] == result['corrected'] and
          info['drive_guard'] == result['lower_only']+result['overlap']+result['lower_locked'] and
          info['upper_outside'] == result['upper_only']+result['overlap'] and
          all(info[key] == int(drive[key].sum()) for key in keys), 'Drive accounting disagrees')
    result.update(axis=info['axis_outside'], limits={key: int((drive[key] & ~locked).sum()) for key in keys},
                  motor=info['motor_limit_any'])
    return result


def sources(panel, conditional):
    """Join the pre-existing assignments by (part, seed, case, arm), never by position."""
    if conditional:
        return {'conditional': panel/'report.json'}
    return {name: panel/name/'report.json' for name in ('stress', 'effort')}


def assignments(panel, conditional=False):
    panel = panel.resolve()
    data = {}
    refs = sources(panel, conditional)
    if not conditional:
        check(load(refs['effort'])['previous'] == digest(refs['stress']), 'Changed pose study')
    for name, path in refs.items():
        report = load(path)
        check(report['plan'] == digest(path.parent/'plan.json'), 'Panel plan changed')
        for g in report['cases']:
            part, seed, k = g['part'], int(g['seed']), g['key']
            if conditional:
                check('conditional' in g['modes'], 'Missing conditional comparison')
            elif name == 'effort':
                check(part == 'poses' and set(g['modes']) == {'joint', 'effort'} and
                      data[part, seed, k, 'joint'][0] == g['modes']['joint'],
                      'Unmatched effort control')
            for mode, r in g['modes'].items():
                if mode == 'joint' and name == 'effort' or conditional and mode != 'conditional':
                    continue
                index = part, seed, k, mode
                check(index not in data, 'Duplicate deployment')
                source = (panel.parent if conditional else panel)/r['archive']
                check(source.name == k+'.tar.xz' and source.resolve().is_relative_to(panel)
                      and digest(source.parent/(k+'.index.json')) == r['evidence'], 'Different archive')
                data[index] = r, source.parent, g['spec']
    expected = {k: ('conditional',) for k in WINDOWS} if conditional else ARMS
    check({i[0] for i in data} == set(expected) and len({(p, k) for (_, _, k, _), (_, p, _) in
          data.items()}) == len(data), 'Repeated or missing physical data')
    for part, arms in expected.items():
        p = [(s, k, a) for tag, s, k, a in data if part == tag]
        tasks = {(s, k) for s, k, _ in p}
        check(len(tasks) == WINDOWS[part] and set(p) == {(s, k, a) for s, k in tasks for a in arms},
              'Unbalanced deployment')
    return data


def one(task):
    (part, seed, k, arm), (r, folder, spec) = task
    row = load(folder/'evaluation.json')[k]
    check(row['spec'] == spec and row['actor'] == r['actor'] and row['passed'] == r['passed'],
          'Unexpected case')
    result = extract(folder, k, row)
    check(r['ticks'] == result['ticks'] and r['corrected'] == result['corrected'] and
          r['motor'] == result['motor'] and
          r['drive'] == result['lower_only']+result['overlap']+result['lower_locked'],
          'Changed high-heap accounting')
    return dict(part=part, seed=seed, key=k, mode=arm, evidence=r['evidence'],
                passed=r['passed'], **result)


def totals(items):
    def stages(field):
        result = Counter()
        for r in items:
            result.update(r[field])
        return dict(result)
    def longest(field):
        return max((j-i for r in items for i, j in r[field]), default=0)
    fields = ('ticks', 'locked', 'upper_only', 'lower_only', 'overlap', 'lower_locked',
              'corrected', 'steering', 'motor')
    return dict(n=len(items), trials_with_steering=sum(r['steering'] > 0 for r in items),
                worst_steering=longest('steering_runs'), worst_correction=longest('corrections'),
                steering_stages=stages('steering_stages'), stages=stages('stages'),
                **{f: sum(r[f] for r in items) for f in fields})


def summarize(panel, out, jobs, conditional=False):
    check(jobs >= 1, 'Specify at least one worker')
    tasks = assignments(panel, conditional)
    with ProcessPoolExecutor(jobs) as pool:
        records = list(pool.map(one, sorted(tasks.items())))
    parts = {k: ('conditional',) for k in WINDOWS} if conditional else ARMS
    block = {p: {a: totals([r for r in records if r['part'] == p and r['mode'] == a])
                 for a in modes} for p, modes in parts.items()}
    record_once(out, dict(inputs={k: digest(v) for k, v in sources(panel, conditional).items()},
                          records=records, summary=block, script=digest(Path(__file__))))
    for part, modes in block.items():
        for label, item in modes.items():
            print(part, label, 'corrected, steering, longest run in ticks',
                  item['corrected'], item['steering'], item['worst_steering'])


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('panel', type=Path)
    cli.add_argument('out', type=Path)
    cli.add_argument('--jobs', type=int, default=3)
    cli.add_argument('--conditional', action='store_true')
    args = cli.parse_args()
    summarize(args.panel, args.out, args.jobs, args.conditional)
