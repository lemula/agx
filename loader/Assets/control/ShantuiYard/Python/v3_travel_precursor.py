"""Offline lead time of observed speed divergence and bucket motion.

This audit never changes a command. Only causal, 20 Hz policy inputs enter
the signals. Use objective 100 Hz cylinder travel for the later event.
Count the *first* detection on each incoming loaded leg. Report early and
late detections, misses and false alarms. Do not count ticks as replicates.
"""
import argparse
import csv
import json
from pathlib import Path

import numpy as np

from v3_collect import write
from v3_trace import check
from v3_travel_capacity import evaluation_groups
from v3_travel_report import csv_rows
from v3_travel_run import digest


def future(group):
    return group.startswith(('approach/', 'value/test/', 'speed/', 'guard/test/', 'confirm/test/',
                             'pace/test/'))


def groups(root):
    return [s for s in evaluation_groups(root) if s != 'pace/test/lpv/route']


def freeze(root, create=False):
    signatures = {}
    for key in groups(root):
        if future(key):
            folder = root/key
            if create:
                check(not any(folder.glob('*.run.json')), 'Future outcomes already recorded')
            signatures[key] = digest(folder/'protocol.json')
    plan = dict(signal='joint', ticks=[10, 80], observation_hz=20,
                code=digest(Path(__file__)), unseen_protocols=signatures)
    path = root/'precursor_plan.json'
    if create:
        check(not path.exists(), 'Diagnostic already fixed')
        write(path, plan)
    check(json.loads(path.read_text()) == plan, 'Changed forward test conditions')
    return plan


def detection(x):
    """Positive wheel minus vehicle speed and common upward motion over 0.20 s."""
    check(x.ndim == 2 and x.shape[1] == 160 and np.isfinite(x).all(), 'Invalid policy record')
    quality = (x[:, [75, 150, 152, 154]] == 1.).all(1)
    ready = quality & (x[:, 69] > 0.) & (30.*x[:, 68] >= 5.) & (abs(.415*x[:, 78]) >= .28)
    gap = (1.5*(x[:, 77]-x[:, 76]) >= .10) & ready
    rising = np.zeros(len(x), bool)
    rising[4:] = (3.*(x[4:, 92:94]-x[:-4, 92:94]) >= .025).all(1) & ready[4:] & quality[:-4]
    joint = gap & rising
    sustained = np.zeros(len(x), bool)
    sustained[2:] = joint[:-2] & joint[1:-1] & joint[2:]
    return dict(joint=joint, sustained=sustained, height=rising, speed=gap)


def grade(alarm, onset):
    if onset is None:
        return 'false_alarm' if alarm is not None else 'quiet'
    if alarm is None:
        return 'miss'
    lead = onset-alarm
    if lead > 80:
        return 'early'
    return 'timely' if lead >= 10 else 'late'


def sample(folder, key, row, label):
    start = row['legs'][1]['start_tick']
    ticks = np.arange(start, row['t1']+1)
    with np.load(folder/f'{key}.shadow.npz') as log:
        check(str(log['actor_sha256']) == row['actor_sha256'], 'Mismatched actor')
        obs = log['observation']
        ticks = ticks[30.*obs[ticks//5, 68] >= 5.]
        if not len(ticks):
            return None
        check(np.all(np.diff(ticks) == 1), 'Disjoint carry window')
        decisions = ticks[ticks % 5 == 0]
        alerts = detection(obs[decisions//5])
    with (folder/f'{key}.exec.csv').open() as fp:
        records = [q for i, q in enumerate(csv.DictReader(fp)) if ticks[0] <= i <= ticks[-1]]
    check(len(records) == len(ticks) and all(int(q['tick']) == i and q['accepted'] == '1'
          for i, q in zip(ticks, records)), 'Missing carry execution')
    offset = np.asarray([float(q['lift']) for q in records])-.070
    error = np.flatnonzero(abs(offset) > .002)
    onset = int(ticks[error[0]]) if len(error) else None
    peak = int(np.argmax(abs(offset)))
    data = dict(group=label, key=key, partition='future' if future(label) else 'prior',
                program=row['spec']['program'], sensor=row['spec']['seed'], action=row['spec']['sample'],
                height_scale=row['spec']['height'], material=row['material'], actor=row['actor_sha256'],
                start=int(ticks[0]), end=int(ticks[-1]), onset=onset, peak_tick=int(ticks[peak]),
                peak_mm=1000.*float(offset[peak]), peak_hinge_rad=float(records[peak]['gamma']),
                x_m=None, y_m=None, truth_tick=None)
    if onset is not None:
        with (folder/f'{key}.csv').open() as fp:
            frame = min(csv.DictReader(fp), key=lambda r: abs(int(r['tick'])-data['peak_tick']))
        check(abs(int(frame['tick'])-data['peak_tick']) <= 3, 'Missing location')
        data.update(x_m=float(frame['x']), y_m=float(frame['y']), truth_tick=int(frame['tick']))
    for kind, flag in alerts.items():
        alarm = int(decisions[np.argmax(flag)]) if np.any(flag) else None
        lead = None if onset is None or alarm is None else onset-alarm
        data.update({kind+'_alarm': alarm, kind+'_lead_ticks': lead, kind: grade(alarm, onset)})
    return data


def summarize(rows, kind):
    info = {k: sum(r[kind] == k for r in rows)
            for k in ('timely', 'early', 'late', 'miss', 'false_alarm', 'quiet')}
    check(sum(info.values()) == len(rows), 'Missing diagnostic label')
    lead = [r[kind+'_lead_ticks'] for r in rows if r[kind] == 'timely']
    return dict(n=len(rows), events=sum(r['onset'] is not None for r in rows),
                median_lead_ticks=float(np.median(lead)) if lead else None, **info)


def report(root, nominal, output):
    freeze(root)
    rows, skipped = [], []
    for label in groups(root):
        folder = root/label
        design = json.loads((folder/'protocol.json').read_text())
        results = json.loads((folder/'evaluation.json').read_text())
        check(design['nominal_sha256'] == digest(nominal) and set(results) == set(design['trials']),
              'Missing trials or wrong nominal response')
        for key, spec in design['trials'].items():
            if spec['course'] not in ('haul', 'circuit'):
                continue
            item = results[key]
            check(item['spec'] == spec, 'Changed design')
            row = item.get('sections', {}).get('haul') if 'sections' in item else item
            rec = sample(folder, key, row, label) if row and len(row['legs']) >= 2 else None
            if rec is None:
                check(not item['passed'], 'Passing trial without forward travel')
                skipped.append([label, key])
            else:
                rows.append(rec)
    result = {}
    for split in ('prior', 'future'):
        for program in ('both', 'S', 'R'):
            subset = [r for r in rows if r['partition'] == split and program in ('both', r['program'])]
            result[split+'/'+program] = {k: summarize(subset, k)
                                         for k in ('joint', 'sustained', 'speed', 'height')}
    output.mkdir(parents=True, exist_ok=False)
    write(output/'summary.json', dict(scores=result, skipped=skipped))
    csv_rows(output/'legs.csv', rows)


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    for field in ('root', 'nominal'):
        cli.add_argument(field, type=Path)
    cli.add_argument('output', nargs='?', type=Path)
    cli.add_argument('--freeze', action='store_true')
    args = cli.parse_args()
    if args.freeze:
        print('Future protocols:', len(freeze(args.root, True)['unseen_protocols']))
    elif args.output:
        report(args.root, args.nominal, args.output)
    else:
        cli.error('Supply --freeze or an output folder')
