"""Descriptive operating range of the *unchanged* V3 travel policy.

One row per assigned mission, even for the three-window circuit. Keep
the original acceptance ledger intact. Exclude development, disabled
axes, deliberate posture offsets and duplicate runs. Unique assignments
are not independent material/layout families or training seeds.
"""
import argparse
from collections import defaultdict
import json
from pathlib import Path

import numpy as np

from v3_collect import write
from v3_drive_audit import intervention
from v3_trace import check
from v3_travel_data import load
from v3_travel_report import by_direction, csv_rows, read
from v3_travel_run import digest

GROUPS = (
    'validation/policy', 'validation/extended', 'validation/circuit',
    'robustness/deterministic', 'robustness/noise', 'replicates/test/selected',
    'reverse/freshRef', 'tail/noise',
    *(f'approach/main-{g}' for g in ('route', 'loop', 'noise')),
    *(f'{p}/test/primary/{g}' for p in ('value', 'refine', 'confirm', 'pace')
      for g in ('route', 'loop', 'noise')),
    *(f'shock/test/primary/{g}' for g in ('empty', 'haul', 'loop', 'noise')),
)

TASKS = {'s': 'straight', 'f': 'straight', 'h': 'curve', 'hr': 'reversal',
         'long': 'long', 'haul': 'haul', 'circuit': 'circuit'}


def include(group, name, spec):
    if group == 'validation/extended' and spec['course'] in ('pose1', 'pose2'):
        return False
    return not (group == 'tail/noise' and name in ('w4', 'w5'))


def source_rows(root, group, nominal, actor_sha=None):
    path = root/group
    p = json.loads((path/'protocol.json').read_text())
    check(p['nominal_sha256'] == digest(nominal) and
          (actor_sha is None or actor_sha == p['actor_sha256']), 'Different policy or nominal model')
    _, rows = read(path, p['trials'], p['role'])
    return rows


def record(group, key, r):
    spec = r['spec']
    course = spec['course'].rstrip('0123456789')
    check(course in TASKS and spec['mode'] == 'policy', 'Unsupported intervention or course')
    drive, upper = r['drive'], r['corrections']
    sections = r.get('sections', {'travel': r})
    check(sum(s['steps'] for s in sections.values()) == drive['steps'] == r['steps'] and
          sum(s['drive']['combined_outside'] for s in sections.values()) == drive['combined_outside']
          and 0 <= upper['outside_lock_over_1pct'] <= drive['combined_outside'] <=
          drive['with_motor_outside'] <= r['steps'], 'Inconsistent correction ledger')
    lift, curl = (max(s['carry_peak_mm'][j] for s in sections.values()) for j in range(2))
    loaded = course in ('haul', 'circuit')
    material = r['material'] if loaded else 'empty'
    check(not loaded or material in ('gravel', 'sand'), 'Missing material record')
    return dict(group=group, trial=key, task=TASKS[course], name=spec['course'], seed=spec['seed'],
                sample=spec['sample'], program=spec['program'], fixture=spec['fixture'],
                height=spec['height'] if loaded else None, material=material,
                mode='mean' if spec['sample'] is None else 'sample',
                passed=r['passed'], physical=r['physical_passed'], unity=r['unity_exit'],
                fault=r['final'] == 'Fault', reason=r['reason'],
                steps=drive['steps'], locks=upper['intent_lock'],
                upper=upper['outside_lock_over_1pct'], drive=drive['drive_guard'],
                outside=drive['combined_outside'], motor=drive['motor_limit_any'],
                with_motor=drive['with_motor_outside'], lift_mm=lift, curl_mm=curl,
                hold_fail=max(lift, curl) > 2.)


def summarize(rows):
    check(rows, 'Empty operating group')
    def count(key):
        return sum(r[key] for r in rows)
    data = {k: count(k) for k in ('passed', 'physical', 'steps', 'locks', 'upper', 'drive',
                                    'outside', 'motor', 'with_motor', 'hold_fail', 'fault')}
    data.update(n=len(rows), corrected=sum(r['outside'] > 0 for r in rows),
                peak_lift=max(r['lift_mm'] for r in rows), peak_curl=max(r['curl_mm'] for r in rows),
                worst_pct=max(100.*r['outside']/r['steps'] for r in rows),
                pct=100.*data['outside']/data['steps'],
                clean_pass=sum(r['passed'] and r['with_motor'] == 0 for r in rows))
    return data


def check_assignments(rows):
    keys = [(r['name'], r['program'], r['fixture'], r['height'], r['seed'], r['sample']) for r in rows]
    check(len(set(keys)) == len(keys), 'Repeated assignment would inflate mission counts')
    return dict(assignments=len(keys), without_action_seed=len({k[:-1] for k in keys}),
                without_seeds=len({k[:-2] for k in keys}), sensor_seeds=len({k[-2] for k in keys}),
                action_seeds=len({k[-1] for k in keys if k[-1] is not None}))


def contiguous(ticks, mask):
    """Runs on the physical clock. Never join different control windows."""
    t, m = np.asarray(ticks), np.asarray(mask, dtype=bool)
    check(t.ndim == 1 and t.shape == m.shape and np.all(np.diff(t) > 0), 'Invalid control clock')
    positions = np.flatnonzero(m)
    if not positions.size:
        return []
    return np.split(positions, np.flatnonzero(np.diff(t[positions]) != 1)+1)


def bursts(e, row):
    t, d = e.ticks, e.drive
    lock = np.array([e.rows[k]['travel']['lock'] for k in t], dtype=bool)
    lower, upper = intervention(d)[t], e.delta > .01
    combined = (upper.any(1) | lower) & ~lock
    check(len(t) == row['steps'] and combined.sum() == row['outside'] and
          (upper.any(1) & ~lock).sum() == row['upper'] and lower.sum() == row['drive'],
          'Episode differs from the correction totals')
    results = []
    for positions in contiguous(t, combined):
        ticks = t[positions]
        start, end = int(ticks[0]), int(ticks[-1])
        q = dict(group=row['group'], trial=row['trial'], mode=row['mode'],
                 task=row['task'], material=row['material'], stage=e.rows[start]['stage_pre'],
                 first=start, last=end, steps=len(ticks), drive=int(lower[positions].sum()),
                 upper=int(upper[positions].any(1).sum()),
                 peak_abs_gamma_rad=max(abs(e.rows[i]['obs']['gamma']) for i in ticks),
                 peak_abs_mps=max(abs(e.rows[i]['obs']['speed']) for i in ticks))
        for j, key in enumerate(('velocity', 'rate', 'lift', 'curl')):
            q[key] = int(upper[positions, j].sum())
        for key in ('hinge_block', 'target_clamp', 'windup_clamp'):
            q[key] = int(d[key][ticks].sum())
        results.append(q)
    check(sum(r['steps'] for r in results) == row['outside'], 'Missing intervention interval')
    return results


def pair_family(data, ref, label):
    check(set(data) == set(ref), 'Missing LPV pair')
    for key, a in data.items():
        b = ref[key]
        check(dict(a['spec'], mode='lpv') == b['spec'] and a['material'] == b['material'],
              'Different assigned LPV case or actual material')
    comparisons = []
    for material in ('sand', 'gravel'):
        x = {k: t for k, t in data.items() if t['spec']['course'] == 'haul' and t['material'] == material}
        y = {k: ref[k] for k in x}
        check(len(x) == 4 and sorted(t['spec']['program'] for t in x.values()) == ['R', 'R', 'S', 'S'],
              'Unbalanced assignment')
        joint = sum(r['passed'] and y[k]['passed'] for k, r in x.items())
        same = sum(r['prefix_sha256'] == y[k]['prefix_sha256'] and r['t0'] == y[k]['t0']
                   for k, r in x.items())
        for direction, scores in by_direction(x, y).items():
            u, v = scores['joint_time_s']
            a, b = scores['rmse_m']
            comparisons.append(dict(group=label, material=material, direction=direction, assigned=len(x),
                                    joint_pass=joint, prefix_match=same, reach=scores['legs'],
                                    bins=scores['bins'], policy_s=u, lpv_s=v,
                                    time_pct=100.*(u/v-1.) if v else None,
                                    delta_mm=1000.*(a-b) if scores['bins'] else None))
    return comparisons


def report(root, nominal, output):
    actor = digest(root/'selected/actor.npz')
    rows, groups, pairs, events = [], defaultdict(list), [], []
    for group in GROUPS:
        for key, trial in source_rows(root, group, nominal, actor).items():
            if not include(group, key, trial['spec']):
                continue
            row = record(group, key, trial)
            spans = (bursts(load(root/group, key, root/'selected/actor.npz', nominal), row)
                     if row['outside'] else [])
            row['episodes'] = len(spans)
            row['longest'] = max((s['steps'] for s in spans), default=0)
            events.extend(spans)
            rows.append(row)
            for suffix in ('all', row['task'], row['task']+'/'+row['material']):
                groups[row['mode']+'/'+suffix].append(row)
    coverage = check_assignments(rows)
    check(len(rows) == 340 and sum(r['group'] == 'validation/policy' for r in rows) == 28,
          'Missing main or supplementary trials')
    for label in ('validation', 'primary', 'fitted', 'trained'):
        main = label == 'validation'
        x = source_rows(root, 'validation/policy' if main else f'pace/test/{label}/route',
                        nominal, actor if main or label == 'primary' else None)
        y = source_rows(root, 'validation/lpv' if main else 'pace/test/lpv/route', nominal)
        pairs.extend(pair_family(x, y, label))
    output.mkdir(exist_ok=False)
    write(output/'summary.json', dict(actor=actor, coverage=coverage,
                                      summary={k: summarize(v) for k, v in groups.items()}))
    csv_rows(output/'missions.csv', rows)
    csv_rows(output/'materials.csv', pairs)
    csv_rows(output/'intervals.csv', events)


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    for arg in ('root', 'nominal', 'output'):
        cli.add_argument(arg, type=Path)
    args = cli.parse_args()
    report(args.root, args.nominal, args.output)
