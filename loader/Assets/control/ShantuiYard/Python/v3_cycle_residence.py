"""Post hoc dwell-time accounting from 100 Hz command receipts.

Only matched successful rollouts have complete durations. Preserve the
preallocated denominator and list exclusions. No rewards are reassigned.
"""
import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
import csv
from math import isclose, isfinite
from pathlib import Path
from statistics import fmean, median

from v3_cycle_archive import open_prefix
from v3_cycle_run import digest
from v3_cycle_testbench import grid
from v3_cycle_train import record_once
from v3_dataset import check

GROUP = {
    'approach': ('Prepare', 'ToBay', 'Start', 'Lower', 'Scan', 'Approach'),
    'work': ('Probe', 'Cut', 'Fill', 'Breakout', 'Reverse', 'Weigh', 'Seal'),
    'depart': ('ExitBay',),
    'enter': ('EnterDock',),
    'align': ('Raise', 'Dock'),
    'discharge': ('Tip', 'RollBack'),
    'withdraw': ('BackClear',),
    'settle': ('LowerClear',),
    'check': ('Verify',),
    'return': ('ReturnPark', 'Parking'),
}

STAGES = tuple(k for keys in GROUP.values() for k in keys)


def suffix(mask):
    """Length in 10 ms frames of the final uninterrupted qualifying interval."""
    return next((i for i, ok in enumerate(reversed(mask)) if not ok), len(mask))


def lower(rows):
    """Descriptive thresholds on physical telemetry. Not a replay of permission logic."""
    check(len(rows) > 0, 'No lowering samples')
    data = [(float(r['lift']), float(r['curl']), abs(float(r['speed'])),
             abs(float(r['speed_cmd'])), abs(float(r['rate_cmd']))) for r in rows]
    check(all(isfinite(x) for row in data for x in row), 'Nonfinite lowering telemetry')
    pose = [abs(l-.070) < .0015 and abs(c-.095) < .002 for l,c,*_ in data]
    slow = [v < .025 for _,_,v,_,_ in data]
    still = [v <= .001 and w <= .01 for _,_,_,v,w in data]
    n = len(rows)
    end = suffix(pose)
    return dict(ticks=n, to_pose=n-end, after_pose=end, after_slow=suffix(slow),
                pose_and_slow=suffix([a and b for a,b in zip(pose, slow)]),
                pose_but_request=sum(not x for x in still[n-end:]),
                pose_but_fast=sum(not x for x in slow[n-end:]),
                start_speed=data[0][2], stop_speed=data[-1][2], start_lift_mm=1000.*data[0][0])


def steps(stream, expected, ticks):
    previous = 'Prepare'
    order, lower_rows = [], []
    terminal = None
    for i,row in enumerate(stream):
        check(terminal is None and int(row['tick']) == i and row['accepted'] == str(int(i < ticks)),
              'Inconsistent 100 Hz boundary')
        if i == ticks:
            terminal = row['stage']
            continue
        order.append(previous)
        if previous == 'LowerClear':
            lower_rows.append(row)
        previous = row['stage']
    check(terminal == 'Complete' and len(order) == ticks and
          tuple(dict.fromkeys(order)) == STAGES and Counter(order) == expected and
          sum(a != b for a,b in zip(order,order[1:])) == len(STAGES)-1,
          'Unaccounted stage, changed receipt, or incomplete task')
    return lower(lower_rows)


def trace(args):
    folder, arm, name, record = args
    p = record['physical']
    n = record['ticks']
    check(name == record['name'] and record['scope'] == 'full' and record['passed'] and
          record['exit_ok'] and p['pass'] and isclose(n*.01, record['seconds']),
          'Only strict successes have comparable durations')
    with open_prefix(folder, name) as prefix:
        with Path(str(prefix)+'.exec.csv').open() as fp:
            last = steps(csv.DictReader(fp), p['stage_steps'], n)
    totals = {key:sum(p['stage_steps'][k] for k in names) for key,names in GROUP.items()}
    check(sum(totals.values()) == n and last['ticks'] == totals['settle'], 'Stage sum')
    data = dict(steps=p['stage_steps'], grouped=totals, ticks=n, lower=last,
                input=digest(folder/(name+'.index.json')))
    return arm, name, data


def contrast(base, actors, tasks):
    pairs, excluded = [], []
    for arm, cohort in actors.items():
        for name in tasks:
            a,b = base.get(name), cohort.get(name)
            if not a or not b:
                excluded.append([arm, name])
                continue
            pairs.append((a,b))
    check(pairs, 'No completed pairs')

    def summary(query):
        values = [(query(a),query(b)) for a,b in pairs]
        delta = [v-u for u,v in values]
        return dict(base=fmean(u for u,v in values), trained=fmean(v for u,v in values),
                    mean=fmean(delta), median=median(delta), longer=sum(v > 0 for v in delta),
                    total=sum(delta))

    groups = {k:summary(lambda r:r['grouped'][k]) for k in GROUP}
    lower_time = {k:summary(lambda r:r['lower'][k]) for k in pairs[0][0]['lower']}
    whole = summary(lambda r:r['ticks'])
    check(sum(v['total'] for v in groups.values()) == whole['total'] and
          lower_time['to_pose']['total']+lower_time['after_pose']['total'] == groups['settle']['total'],
          'Non-additive dwell times')
    return dict(assigned=len(pairs)+len(excluded), matched=len(pairs), excluded=excluded,
                whole=whole, groups=groups, lower=lower_time)


def analyze(book, nominal, out, jobs):
    path = book.parent/'confirm'
    data, plan = grid(book,path,nominal)
    tasks = plan['groups']['unseen']
    ppo = ['adaptive'+str(s) for s in plan['seeds']]
    bases = ('reference','frozen','prior')
    records = {a:{} for a in [*bases,*ppo]}
    assignments = [(path/k[:2]/a,a,k,data[a][k]) for a in records for k in tasks
                   if data[a][k]['passed']]
    with ProcessPoolExecutor(max_workers=jobs) as pool:
        for a,k,r in pool.map(trace,assignments):
            records[a][k] = r
    results = {}
    for b in bases:
        actors = {a:records[a] for a in ppo}
        results[b] = dict(all=contrast(records[b],actors,tasks),
                          per_seed={a:contrast(records[b],{a:records[a]},tasks) for a in ppo})
    result = dict(source=digest(path/'sealed.json'), code=digest(Path(__file__)),
                  status='Post hoc, both passed. Excludes failed assignments. Durations in 10 ms ticks.',
                  groups={k:list(seq) for k,seq in GROUP.items()}, tasks=tasks,
                  success=records, comparisons=results)
    record_once(out, result)
    for b,item in results.items():
        q = item['all']
        print(b,q['matched'],'of',q['assigned'],'matched. Mean seconds',q['whole']['mean']*.01)


if __name__ == '__main__':
    ap = argparse.ArgumentParser(description=__doc__)
    for arg in ('book','nominal','out'):
        ap.add_argument(arg,type=Path)
    ap.add_argument('--jobs', type=int, default=2)
    analyze(**vars(ap.parse_args()))
