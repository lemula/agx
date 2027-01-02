"""Derive a compact time-aligned engineering replay from already validated receipts."""
import csv
import json
from pathlib import Path

import numpy as np

from v3_cycle_archive import open_prefix
from v3_cycle_replay import load, file
from v3_dataset import check

# All numbers are exported in their physical SI units.
FIELDS = ('tick', 'stage', 'x', 'y', 'yaw', 'gamma', 'lip_x', 'lip_z', 'speed', 'rate',
          'lift', 'curl', 'bucket_kg', 'hopper_kg', 'goal', 'peak', 'penetration_kn',
          'drive', 'lift_cmd', 'curl_cmd')

STROKES = {'lift':.070, 'curl':.112}


def peak_ticks(physical, n, radius=50):
    """Capture one 100 Hz second around each audited peak, plus the preceding command."""
    out = {}
    for axis in STROKES:
        k = physical.get(axis+'_tick')
        if k is None:
            check(physical.get(axis+'_mm') is None, 'Missing low-carry peak time')
            continue
        check(0 < k < n, 'Peak outside accepted receipt interval')
        out[axis] = range(max(k-radius, 1), min(n, k+radius+1))
    return out


def stroke_detail(physical, windows, receipt):
    """Keep the actual measurement clock. No interpolation from 20 Hz telemetry."""
    result = {}
    for axis, ticks in windows.items():
        k = physical[axis+'_tick']
        samples = []
        for t in ticks:
            current, previous = receipt[t], receipt[t-1]
            check(previous['accepted'] == '1' and int(previous['tick']) == t-1 and
                  int(current['tick']) == t, 'Missing accepted pre-action command')
            signed = 1000.*(float(current[axis])-STROKES[axis])
            command = 1000.*(float(previous[axis+'_cmd'])-STROKES[axis])
            row = [round(v, 8) for v in (signed, command)]
            row.extend(float(current[key]) for key in ('speed','left_n','right_n','curl_n'))
            samples.append(row)
        check(np.isfinite(samples).all() and
              abs(abs(samples[k-ticks.start][0])-physical[axis+'_mm']) < 1.e-7,
              'Receipt peak does not match the measured low-carry error')
        result[axis] = dict(start=ticks.start, tick=k, target_mm=round(1000.*STROKES[axis]),
                            samples=samples)
    return result


def _read(prefix, summary, stride):
    n = summary['ticks']
    physical = summary['physical']
    events = {0, n}
    for key in ('contact_tick', 'cut_tick', 'reverse_tick', 'weigh_tick', 'lift_tick', 'curl_tick'):
        k = physical.get(key)
        if k is not None:
            events.add(int(k))
    with file(prefix, 'csv').open() as stream:
        rows = list(csv.DictReader(stream))
    check(int(rows[0]['tick']) == 0 and int(rows[-1]['tick']) == n, 'Bad trajectory extent')
    receiver = rows[0]['receiver'].lower()+'_kg'
    key = lambda row: int(row['tick'])
    stages = []
    for row in rows:
        if not stages or stages[-1][1] != row['stage']:
            stages.append([key(row), row['stage']])
            events.add(key(row))
    events.update(range(0, n, stride))
    windows = peak_ticks(physical,n)
    keep = events.union(*(range(q.start-1,q.stop) for q in windows.values()))
    with file(prefix, 'exec.csv').open() as stream:
        receipt = {key(row):row for row in csv.DictReader(stream) if key(row) in keep}
    with file(prefix, 'contact.csv').open() as stream:
        contact = {key(row):(round(float(row['penetration_n'])*.001, 3)
                             if row['penetration_valid'] == '1' else None)
                   for row in csv.DictReader(stream) if key(row) in events}
    paths = []
    with file(prefix, 'obs.jsonl').open('rb') as stream:
        for line in stream:
            if b'"geometry":{' not in line:
                continue
            record = json.loads(line)
            path = record['path_pre']
            if path and path.get('geometry'):
                pts = np.array(path['geometry']['poses'])[:, :2]
                sample = np.unique(np.r_[np.arange(0, len(pts), 25), len(pts)-1])
                paths.append([record['tick'], pts[sample].round(3).tolist()])
    with np.load(file(prefix, 'shadow.npz'), allow_pickle=False) as table:
        x = table['observation']
        goal = table['goals'][:, 1] if 'goals' in table else None
    frames = []
    for row in rows:
        k = key(row)
        if k not in events:
            continue
        e = receipt[k]
        i = k//5
        active = i < len(x) and x[i, 120] == 1.
        frame = [k, row['stage'], *[round(float(row[f]), 4) for f in
                                  ('x', 'y', 'yaw', 'gamma', 'lip_x', 'lip_z', 'speed')],
                 None if k == n else round(float(e['rate_cmd']), 5),
                 *[round(float(e[f]), 6) for f in ('lift', 'curl')],
                 round(float(row['bucket_kg']), 1), round(float(row[receiver]), 1),
                 round(float(goal[i]), 6) if active and goal is not None else None,
                 round(float(x[i, 97])*1.25, 5) if active else None, contact[k],
                 None if k == n else round(float(e['speed_cmd']), 4),
                 None if k == n else round(float(e['lift_cmd']), 6),
                 None if k == n else round(float(e['curl_cmd']), 6)]
        check(len(frame) == len(FIELDS), 'Invalid compact frame')
        frames.append(frame)
    check(frames and frames[-1][0] == n and all(a[0] < b[0] for a, b in zip(frames, frames[1:])),
          'Truncated or unordered preview')
    return dict(name=prefix.name, actor=summary['actor'], spec=summary['spec'],
                passed=summary['passed'], kg=summary['kg'], reason=summary['reason'],
                duration=n, fields=list(FIELDS), phases=stages, path=paths, frames=frames,
                stroke=stroke_detail(physical,windows,receipt),
                peak_lift_mm=physical.get('lift_mm'), peak_curl_mm=physical.get('curl_mm'),
                peak_lip_m=physical.get('native_lip_peak_m'), touch=physical.get('contact_tick'),
                bucket_kg=physical.get('minimum_bucket_kg'))


def extract(folder: Path, name, stride=20):
    check(stride > 0 and stride % 5 == 0, 'Use a stride on the 20 Hz output grid')
    row = load(folder/'evaluation.json')[name]
    p = load(folder/'protocol.json')
    check(p['actor'] == row['actor'] and p['trials'][name] == row['spec'], 'Wrong assignment')
    with open_prefix(folder, name) as prefix:
        return _read(prefix, row, stride)
