"""Independently replay the first weighing of an archived Shantui cycle.

Standard library only. Read a local *.index.json, its paired *.tar.xz and
evaluation.json. Audit two channels without dispatching, extracting to disk,
fitting a model, changing the controller or imputing a delivery. This is a
measurement check, not a substitute for the complete physics/exit audit.
"""
import argparse
import csv
from hashlib import sha256
from io import BytesIO
import json
import math
from pathlib import Path
from statistics import fmean
import tarfile

SCOOP = {'Start', 'Lower', 'Scan', 'Approach', 'Probe', 'Cut', 'Fill',
         'Breakout', 'Reverse', 'Weigh'}
LIMIT = 600.


def check(ok, message):
    if not ok:
        raise ValueError(message)


def finite(x):
    check(type(x) in (int, float) and math.isfinite(x), 'Invalid sensor value')
    return x


def force_reading(data):
    """Apply the 100 Hz causal force filter from the beginning of the scoop."""
    force = 0.
    stable = 0
    window = []
    for tick, line in enumerate(BytesIO(data)):
        row = json.loads(line)
        check(type(row['tick']) is int and row['tick'] == tick, 'Broken observation clock')
        stage = row['stage_pre']
        if stage not in SCOOP:
            check(not stable, 'Weighing interrupted')
            continue
        m = row['obs']
        force += .11*(finite(m['left_n'])+finite(m['right_n'])-force)
        if stage != 'Weigh':
            check(not stable, 'Weighing interrupted')
            continue
        if (abs(finite(m['lift'])-.070) >= .001 or abs(finite(m['curl'])-.095) >= .0015
                or abs(finite(m['speed'])) > .025):
            window.clear()
            stable = 0
            continue
        stable += 1
        if stable > 48:
            window.append(force)
        if len(window) == 100:
            return tick, max(0., (fmean(window)-46780.)/66.8)
    raise ValueError('Missing first stable lift-force reading')


def independent_reading(data, tick):
    """The decimated dispatch CSV labels the stage *after* the decision."""
    rows = csv.reader((s.decode('utf-8') for s in BytesIO(data)))
    header = next(rows)
    check(header[:3] == ['tick', 'cycle', 'stage'] and len(header) == len(set(header)),
          'Unexpected dispatch header')
    weigh = []
    terminal = None
    for r in rows:
        check(len(r) == len(header), 'Malformed dispatch row')
        k = int(r[0])
        if k >= tick:
            check(k == tick and r[2] != 'Weigh', 'Missing weighing transition')
            terminal = r[2]
            break
        if r[2] == 'Weigh':
            check(not weigh or k > weigh[-1][0], 'Repeated weighing clock')
            weigh.append((k, dict(zip(header, r))))
        else:
            check(not weigh, 'Noncontiguous weighing')
    check(weigh and terminal and 0 < tick-weigh[-1][0] <= 5, 'Missing dispatch samples')
    end = weigh[-1][0]
    window = [(k, r) for k, r in weigh if k > end-100]
    check(len(window) >= 20 and end-window[0][0] >= 95 and
          all(0 < b[0]-a[0] <= 5 for a, b in zip(window, window[1:])),
          'Incomplete independent weighing window')
    weights, bucket = [], []
    for k, r in window:
        check(abs(float(r['speed'])) < .025 and abs(float(r['lift'])-.070) < .002
              and abs(float(r['curl'])-.095) < .002, 'Nonstationary independent sample')
        carried = finite(float(r['carried_kg']))
        contained = finite(float(r['bucket_kg']))
        check(min(carried, contained) >= 0., 'Missing independent mass')
        weights.append(carried)
        bucket.append(contained)
    return dict(transition=terminal, start=window[0][0], end=end, samples=len(bucket),
                carried_mean_kg=fmean(weights), bucket_min_kg=min(bucket),
                bucket_below=sum(x < LIMIT for x in bucket), bucket_max_kg=max(bucket))


def audit(obs, csv_data, physical):
    tick, estimate = force_reading(obs)
    result = independent_reading(csv_data, tick)
    check(physical['weighed'] is True and physical['weigh_tick'] == tick, 'Weighing status mismatch')
    # The reference controller has no policy-specific sufficiency field.
    if 'sufficient_estimate' in physical:
        check(physical['sufficient_estimate'] is (estimate >= LIMIT), 'Load decision mismatch')
    for value, key in ((estimate, 'estimate_kg'), (result['carried_mean_kg'], 'payload_kg'),
                       (result['bucket_min_kg'], 'minimum_bucket_kg')):
        check(abs(finite(physical[key])-value) < 1.e-8, 'Inconsistent '+key)
    result.update(weigh_tick=tick, estimate_kg=estimate, force_ok=estimate >= LIMIT,
                  independent_ok=min(result['bucket_min_kg'], result['carried_mean_kg']) >= LIMIT)
    return result


def replay(path, physical=None):
    path = Path(path)
    name = path.name.removesuffix('.index.json')
    check(name.isascii() and name.isalnum() and path.name == name+'.index.json', 'Invalid archive name')
    index = json.loads(path.read_bytes())
    if physical is None:
        physical = json.loads(path.with_name('evaluation.json').read_bytes())[name]['physical']
    data = path.with_name(name+'.tar.xz').read_bytes()
    check(sha256(data).hexdigest() == index['sha256'], 'Unexpected archive digest')
    keys = (name+'.obs.jsonl', name+'.csv')
    streams = {}
    with tarfile.open(fileobj=BytesIO(data), mode='r:xz') as archive:
        for item in archive:
            if item.name not in keys:
                continue
            check(item.isfile() and item.name not in streams and 0 < item.size < 192*2**20,
                  'Invalid sensor stream')
            with archive.extractfile(item) as src:
                channel = src.read()
            check(sha256(channel).hexdigest() == index['members'][item.name], 'Sensor digest mismatch')
            streams[item.name] = channel
    check(len(streams) == 2, 'Missing sensor stream')
    return audit(streams[keys[0]], streams[keys[1]], physical)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('index', type=Path)
    args = parser.parse_args()
    print(json.dumps(replay(args.index), indent=2, allow_nan=False))
