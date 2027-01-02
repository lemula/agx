"""Matched guard exposure for the four penetration readouts after test closure.

Keep the same seed and pose support across the four arms. Alongside the full
denominator, show the common-success subset because early weight rejections
can remove most of the time at risk for steering. Never use this subset for
credited throughput or for admission.
"""
import argparse
from concurrent.futures import ProcessPoolExecutor
from math import hypot, pi
from pathlib import Path

import numpy as np

from v3_cycle_archive import open_prefix
from v3_cycle_audit import _at, _read, _stop
from v3_cycle_guard_profile import extract, totals
from v3_cycle_replay import load
from v3_cycle_run import digest
from v3_cycle_testbench import signature, verify_part
from v3_cycle_train import record_once
from v3_dataset import check

MODES = ('original', 'level', 'response', 'updated')


def compare(records, seeds, keys):
    expected = {(s, k, m) for s in seeds for k in keys for m in MODES}
    cohort = {(x['seed'], x['key'], x['mode']): x for x in records}
    check(len(cohort) == len(records) == len(expected) and expected == set(cohort) and
          all(type(x['passed']) is bool and x['ticks'] > 0 for x in records),
          'Need all four readouts, once per cell')
    common = [(s, k) for s in seeds for k in keys if all(cohort[s, k, m]['passed'] for m in MODES)]

    def table(pairs):
        if not pairs:
            return None
        result = {}
        for m in MODES:
            v = [cohort[s, k, m] for s, k in pairs]
            u = totals(v)
            worst = max(v, key=lambda r: max((j-i for i, j in r['steering_runs']), default=0))
            where = [worst['seed'], worst['key']] if u['worst_steering'] else None
            result[m] = dict(u, worst_subject=where, passed=sum(r['passed'] for r in v),
                             per10k=10000.*u['corrected']/u['ticks'])
        return result

    return dict(seeds=list(seeds), n=len(expected)//4, common=len(common),
                assigned=table([(s, k) for s in seeds for k in keys]), successes=table(common))


STOP_ERROR = 'No verified discharge posture, room or stop'


def stop_window(rows, exe, k):
    """Thirty causal observer samples and the native 26-sample audit at the release edge."""
    check(29 <= k < len(rows) and len(exe) >= len(rows) and
          all(rows[t]['tick'] == t for t in range(k-29, k+1)), 'Missing dock samples')
    sub = [r['obs'] for r in rows[k-29:k+1]]
    coordinates = np.array([[v[z] for z in ('x', 'y', 'yaw')] for v in sub], dtype=float)
    coordinates[:, 2] = np.unwrap(coordinates[:, 2])
    span = np.ptp(coordinates, axis=0)
    estimate = max(abs(v['speed']) for v in sub)
    body, wheel = [[float(v[a]) for v in exe[k-25:k+1]] for a in ('speed', 'wheel_speed')]
    check(np.isfinite(coordinates).all() and np.isfinite([body,wheel]).all() and
          all(np.isfinite(v['speed']) for v in sub), 'Nonfinite stopping speed or pose')
    offending = [k-25+i for i, (v,w) in enumerate(zip(body,wheel)) if abs(v) >= .025 or abs(w) >= .035]
    native = not offending
    observed = bool(hypot(*span[:2]) < .005 and span[2] < .002 and estimate < .025)
    passed = _stop(rows, exe, k, 30)
    check(passed == (observed and native), 'Independent stopping windows disagree')
    future = next((i-k for i in range(k+1, min(k+6,len(rows))) if _stop(rows,exe,i,30)),None)
    return dict(tick=k, span=span.tolist(), observed_peak=estimate, body=body, wheel=wheel,
                failed_ticks=offending, observation_ok=observed, native_ok=native, stop_ok=passed,
                extra_samples=(offending[-1]-(k-25)+1 if offending else 0),
                next_stop_offset=None if passed else future)


def discharge(folder, k, row):
    with open_prefix(folder, k) as prefix:
        step, rows, exe, _, _, _ = _read(prefix, folder/('plan_'+row['spec']['program']+'.json'))
    events = [i for i, r in enumerate(rows) if r['stage_pre'] == 'Dock' and r['cmd']['stage'] == 'Tip']
    failed_at = row['physical']['errors'].get(STOP_ERROR)
    check(len(events) <= 1 and len(exe)-1 == row['ticks'] and
          (events or (failed_at is None and not row['physical']['tipped'])), 'Missing discharge edge')
    if not events:
        return None
    i = events[0]
    check(i < row['ticks'] and rows[i]['supervisor']['hopper_verified'], 'Bad release event')
    result = stop_window(rows, exe, i)
    def ready(frame):
        m = frame['obs']
        return (frame['stage_pre'] == 'Dock' and m['hopper_id'] == step['hopper'] and
                abs(m['speed']) <= .04 and abs(m['wheel_speed']) <= .045 and m['free_height'] >= .07 and
                min(m['lip_height'], m['heel_height']) >= 1.75 and abs(m['x']-8.70) <= .10 and
                abs(m['y']-step['dock_y']) <= .10 and abs(m['yaw']) <= pi/60 and abs(m['gamma']) <= .07)
    m = rows[i]['obs']
    result.update(ready=all(ready(q) for q in rows[i-29:i+1]), posture=_at(m, (.40, .095)),
                  room=-25. <= m['hopper_kg'] <= 3150. and m['free_height'] >= .26)
    ok = all(result[name] for name in ('stop_ok','room','ready','posture'))
    check((ok and failed_at is None) or (not ok and failed_at == i and not row['passed']),
          'Independent receipt and score disagree')
    return result


def one(task):
    phase, s, k, m, folder, row, pin = task
    return dict(phase=phase, seed=s, key=k, mode=m, evidence=pin, passed=row['passed'],
                dock=discharge(folder, k, row), **extract(folder, k, row))


def inputs(book, nominal, aux, pilot, phase, seeds):
    a, c = load(aux/'plan.json'), load(pilot/'plan.json')
    old, new = load(aux/'sealed.json'), load(pilot/'sealed.json')
    update = load(pilot/'update.json')
    first, second = load(aux/'report.json'), load(pilot/'report.json')
    check(a[phase] == c[phase] and old['plan'] == digest(aux/'plan.json') == c['source'] and
          new['plan'] == digest(pilot/'plan.json') and new['update'] == digest(pilot/'update.json') and
          new['previous'] == digest(aux/'sealed.json') == first['seal'] and
          second['seal'] == digest(pilot/'sealed.json') and second['source'] == digest(aux/'report.json')
          and set(new['seeds']) <= set(old['seeds']), 'Unclosed or different test panels')
    tasks = []
    for s in seeds:
        for m in MODES:
            label = m+s
            predefined = phase == 'dev' and m == 'original'
            if m == 'updated':
                actor = update['models'][s]
                folder = pilot/phase/s
                proof = new['development'][s]['proof'] if phase == 'dev' else second['evidence'][label]
            elif predefined:
                actor = a['actors'][label]
                folder = book/s/'adaptive/dev08'
                proof = signature(folder, c[phase])
                check(proof['results'] == a['original_dev'][s]['results'], 'Mismatched developer baseline')
            else:
                actor = a['actors'][label]
                folder = aux/phase/label
                proof = old['development'][label]['proof'] if phase == 'dev' else first['evidence'][label]
            verify_part(folder, actor, nominal, c[phase], phase)
            if not predefined:
                check(proof == load(folder/'verified.json') == signature(folder, c[phase]), 'Changed panel')
            data = load(folder/'evaluation.json')
            check(set(data) == set(c[phase]) and all(v['physical']['lpv_solves'] == 0 for v in data.values()),
                  'Incomplete or mixed support')
            tasks.extend((phase, s, k, m, folder, data[k], proof['archives'][k]) for k in sorted(data))
    return tasks


def run(book, nominal, aux, pilot, jobs):
    plan = load(pilot/'plan.json')
    check(jobs > 0, 'Use at least one process')
    parts = {'dev':plan['seeds'], 'test':load(pilot/'sealed.json')['seeds']}
    tasks = [job for phase, roster in parts.items() for job in inputs(book, nominal, aux, pilot, phase, roster)]
    with ProcessPoolExecutor(max_workers=jobs) as pool:
        rows = list(pool.map(one, tasks))
    groups = {}
    for phase, seeds in parts.items():
        subset = [r for r in rows if r['phase'] == phase]
        groups[phase] = compare(subset, seeds, sorted(plan[phase]))
        for m, v in (groups[phase]['assigned'] or {}).items():
            print(phase, m, v['n'], v['corrected'], v['steering'], v['worst_steering'])
    record_once(pilot/'exposure.json', dict(records=rows, groups=groups, source=digest(Path(__file__)),
                profile=digest(Path(__file__).with_name('v3_cycle_guard_profile.py')),
                base=digest(aux/'report.json'), pilot=digest(pilot/'report.json')))


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    for name in ('book', 'nominal', 'aux', 'pilot'):
        cli.add_argument(name, type=Path)
    cli.add_argument('--jobs', type=int, default=3)
    run(**vars(cli.parse_args()))
