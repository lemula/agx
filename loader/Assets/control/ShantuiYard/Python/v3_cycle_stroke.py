"""Separate measured low-carry error into setpoint and following terms.

No command output. Use the accepted command immediately before each 100 Hz
pose measurement, never the new command computed using that measurement.
"""
import argparse
from concurrent.futures import ProcessPoolExecutor
import csv
import json
from math import fsum, isclose, sqrt
from pathlib import Path

import numpy as np

from v3_cycle_archive import open_prefix
from v3_cycle_design import artifact
from v3_cycle_factor import checked, paths, verify_lesion
from v3_cycle_force import episode
from v3_cycle_interactions import FIXED, complete
from v3_cycle_replay import file, load
from v3_cycle_run import digest
from v3_cycle_testbench import signature, verify_part
from v3_cycle_train import record_once
from v3_dataset import check
from v3_travel_capacity import force_mask, runs


def deviation(ticks, pose, previous, target, saturated):
    check(0 < len(ticks) and ticks[0] > 0 and np.all(np.diff(ticks) == 1) and
          ticks.shape == pose.shape == previous.shape == saturated.shape and pose.ndim == 1 and
          saturated.dtype == bool and np.isfinite([pose, previous]).all() and np.isfinite(target),
          'Expected aligned low-carry measurements')
    actual = (pose-target)*1000.
    accepted = (previous-target)*1000.
    following = (pose-previous)*1000.
    check(np.allclose(actual, accepted+following, atol=1.e-10, rtol=0.), 'Unbalanced stroke')
    i = int(np.argmax(abs(actual)))
    near = np.flatnonzero(saturated[:i+1])
    over = abs(actual) > 2.
    return dict(tick=int(ticks[i]), peak_mm=float(abs(actual[i])), signed_mm=float(actual[i]),
                command_at_peak_mm=float(accepted[i]), following_at_peak_mm=float(following[i]),
                command_max_mm=float(max(abs(accepted))), following_max_mm=float(max(abs(following))),
                actual_ss=float(actual @ actual), command_ss=float(accepted @ accepted),
                following_ss=float(following @ following), twice_cross=float(2.*(accepted @ following)),
                peak_limited=bool(saturated[i]), limited_ticks=int(saturated.sum()),
                since_limit_ticks=i-int(near[-1]) if len(near) else None,
                over_ticks=int(over.sum()), over_command_ticks=int((abs(accepted)>2.).sum()),
                longest_over_ticks=int(max((b-a for a,b in runs(over)), default=0)))


def read_window(task):
    mode, label, folder, name, row = task
    p = row['physical']
    # The full independent replay also verifies end-of-window geometry.
    check_force = episode(folder, name, row)
    n = int(check_force['steps'])
    result = dict(mode=mode, actor=label, template=name, steps=n, passed=row['passed'],
                  model=row['actor'], source=digest(folder/(name+'.index.json')))
    if not n:
        return result
    with open_prefix(folder, name) as prefix:
        start = None
        with file(prefix, 'obs.jsonl').open() as src:
            for i, line in enumerate(src):
                event = json.loads(line)
                if event['stage_pre'] == 'ExitBay' and start is None:
                    start = i
                if start is not None:
                    check(event['tick'] == i and event['stage_pre'] in ('ExitBay', 'EnterDock'),
                          'Broken transport interval')
                    if i+1 == start+n:
                        break
            check(start is not None and i+1 == start+n, 'Missing low-carry history')
        with file(prefix, 'exec.csv').open() as src:
            log = list(csv.DictReader(src))
    ticks = np.arange(start, start+n)
    check(start > 0 and ticks[-1] < row['ticks'] and
          all(int(log[k]['tick']) == k and int(log[k-1]['tick']) == k-1 and
              log[k-1]['accepted'] == '1' for k in ticks), 'Shifted transport receipt')
    forces = np.asarray([[float(log[k][f]) for f in ('left_n','right_n','curl_n')] for k in ticks])
    limit = force_mask(forces)
    result['first_tick'] = start
    for axis, ref, hit in [('lift', .070, limit[:, :2].all(1)), ('curl', .112, limit[:, 2])]:
        x = np.array([float(log[k][axis]) for k in ticks])
        target = np.array([float(log[k-1][axis+'_cmd']) for k in ticks])
        v = deviation(ticks, x, target, ref, hit)
        check(v['tick'] == p[axis+'_tick'] and isclose(v['peak_mm'], p[axis+'_mm'], abs_tol=1.e-7),
              'Independent pose peak mismatch')
        result[axis] = v
    check(result['lift']['limited_ticks'] == check_force['both'] and
          result['lift']['command_at_peak_mm'] == check_force['previous_command_mm'] and
          result['lift']['following_at_peak_mm'] == check_force['following_error_mm'],
          'Different lift-force window')
    return result


def stats(rows, axis):
    values = [r[axis] for r in rows if r['steps']]
    n = sum(r['steps'] for r in rows)
    result = dict(n=len(rows), observed=len(values), steps=n, passed=sum(r['passed'] for r in rows))
    if not n:
        return result
    peak = max((r for r in rows if r['steps']), key=lambda r:r[axis]['peak_mm'])
    sums = {k:fsum(t[k] for t in values) for k in ('actual_ss','command_ss','following_ss','twice_cross')}
    check(isclose(sums['actual_ss'], sums['command_ss']+sums['following_ss']+sums['twice_cross'],
                  abs_tol=1.e-8), 'Unbalanced tracking error')
    return dict(result, max_case=[peak['actor'], peak['template']], max_peak=peak[axis],
                actual_rmse_mm=sqrt(sums['actual_ss']/n), command_rmse_mm=sqrt(sums['command_ss']/n),
                following_rmse_mm=sqrt(sums['following_ss']/n), twice_cross_mm2=sums['twice_cross']/n,
                command_max_mm=max(r['command_max_mm'] for r in values),
                following_max_mm=max(r['following_max_mm'] for r in values),
                over=sum(r['over_ticks']>0 for r in values),
                over_command=sum(r['over_command_ticks']>0 for r in values),
                over_ticks=sum(r['over_ticks'] for r in values),
                limited_ticks=sum(r['limited_ticks'] for r in values),
                limited_at_peak=sum(r['peak_limited'] for r in values))


def selected(book, nominal):
    root, _, panel, plan, sources = complete(book, nominal)
    d = root.parent
    p, seal = checked(book, d/'confirm', d/'interventions', d/'high', nominal)
    target = p['assignment']
    check(len(target) == 10 and target == {k:v for k,v in plan['planned'].items() if k.startswith('g4')},
          'Unmatched maximum-height comparison')
    for label in FIXED:
        folder, actor, meta = paths(d/'high', d/'interventions', label)
        verify_lesion(artifact(book, label), actor, meta, seal['actors'][label])
        verify_part(folder, digest(actor), nominal, target, role='negative')
        check(signature(folder, target) == load(folder/'verified.json'), 'Changed preview ablation')
        off = load(folder/'evaluation.json')
        for name, spec in sorted(target.items()):
            check(off[name]['spec'] == spec and off[name]['actor'] == digest(actor),
                  'Different high-heap trial')
            yield 'off', label, folder, name, off[name]
            for mode, who in [('preview', label), ('joint', 'joint-'+label)]:
                check(panel[who][name]['spec'] == spec, 'Unmatched physical assignment')
                yield mode, label, sources[who][name], name, panel[who][name]


def summarize(book, nominal, output, jobs):
    tasks = list(selected(book, nominal))
    check(len(tasks) == 120 and jobs > 0, 'Incomplete high-heap comparison')
    with ProcessPoolExecutor(jobs) as pool:
        cases = list(pool.map(read_window, tasks))
    groups = {}
    for mode in ('off', 'preview', 'joint'):
        for frozen in (True, False):
            rows = [r for r in cases if r['mode'] == mode and (r['actor']=='frozen') == frozen]
            key = mode+('-frozen' if frozen else '-trained')
            groups[key] = {name:stats(rows,name) for name in ('lift','curl')}
    d = book.parent
    record_once(output, dict(cases=cases, groups=groups, exposure=digest(d/'confirm/sealed.json'),
                high=digest(d/'high/plan.json'), interaction=digest(d/'interaction/evidence.json'),
                units='mm; count at 100 Hz. Signed values at peak and whole-window maxima differ.'))


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    for slot in ('book', 'nominal', 'output'):
        cli.add_argument(slot, type=Path)
    cli.add_argument('--jobs', type=int, default=4)
    opt = cli.parse_args()
    summarize(opt.book, opt.nominal, opt.output, opt.jobs)
