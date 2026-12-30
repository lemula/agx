"""Negative controls for the offline auditor only. Never modify a source trial."""
import argparse
import csv
import json
from pathlib import Path
from shutil import copyfile
from tempfile import TemporaryDirectory

import numpy as np

from v3_collect import write
from v3_trace import check, fingerprint
from v3_travel_data import evaluate
from v3_travel_suite import verify


def change_csv(path, tick, column, value):
    with path.open() as f:
        reader = csv.DictReader(f)
        rows = list(reader)
    line, = [row for row in rows if int(row['tick']) == tick]
    check(column in line, 'Missing column for negative control')
    line[column] = value
    with path.open('w', newline='') as f:
        writer = csv.DictWriter(f, reader.fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def increment_suffix(path, tick, column, start):
    """Emulate one extra solve at takeover with a constant in-window counter."""
    with path.open() as f:
        reader = csv.DictReader(f)
        rows = list(reader)
    check(any(int(r['tick']) == start for r in rows) and start < tick, 'Invalid control onset')
    for row in rows:
        if int(row['tick']) >= start:
            row[column] = int(row[column])+1
    with path.open('w', newline='') as f:
        writer = csv.DictWriter(f, reader.fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def change_input(path, tick, field, value):
    lines = path.read_text().splitlines()
    row = json.loads(lines[tick])
    parent, key = field.split('.')
    check(key in row[parent], 'Missing input for negative control')
    row[parent][key] = value
    lines[tick] = json.dumps(row)
    path.write_text('\n'.join(lines)+'\n')


def change_archive(path, tick, field, value):
    with np.load(path, allow_pickle=False) as f:
        data = dict(f)
    check(data['tick'][tick//5] == tick, 'No proposal at requested perturbation')
    data[field][tick//5] = value
    np.savez_compressed(path, **data)


def probes(tick):
    return [
        ('future_sensor', 'obs.jsonl', change_input, 'sensor_ticks.imu', tick+1, 'Future sensor'),
        ('foreign_writer', 'obs.jsonl', change_input, 'travel.writer', 'prefix', 'No contiguous'),
        ('false_lock', 'obs.jsonl', change_input, 'travel.lock', True, 'Wrong guard classification'),
        ('hidden_reset', 'shadow.npz', change_archive, 'reset', True, 'Unexpected actor cadence'),
        ('wrong_policy_input', 'shadow.npz', change_archive, 'observation', 0., 'Shadow mismatch'),
        ('stale_density', 'shadow.npz', change_archive, 'logp', -20., 'Shadow mismatch'),
        ('drive_target', 'drive.csv', change_csv, 'target', .11, 'Electric drive replay'),
        ('clock_jump', 'exec.csv', change_csv, 'tick', tick+1, 'Physical tick gap'),
        ('different_receipt', 'exec.csv', change_csv, 'speed_cmd', .08, 'ROS/Unity action mismatch'),
        ('no_receipt', 'exec.csv', change_csv, 'accepted', 0, 'Unacknowledged command'),
        ('undisclosed_solve', 'csv', change_csv, 'solves', 1234, 'Teacher solve during policy'),
        ('unrecorded_contact', 'exec.csv', change_csv, 'hits', 1, 'Intervention at'),
        ('takeover_solve', 'csv', increment_suffix, 'solves', tick-50, 'Teacher solve during policy'),
    ]


def run(root):
    verify(root)
    src = root/'validation/policy'
    actor = root/'selected/actor.npz'
    nominal = root/'selected/nominal.json'
    name = 's1'
    good = evaluate(src, name, actor, nominal)
    check(good['passed'], 'Require a clean straight as the positive control')
    tick = good['t0']+50
    files = ['protocol.json', 'plan_S.json']+[f'{name}.{ext}' for ext in (
        'run.json', 'plan.json', 'csv', 'drive.csv', 'exec.csv', 'obs.jsonl', 'shadow.npz')]
    before = {p: fingerprint(src/p) for p in files}
    rejected = {}
    with TemporaryDirectory() as tmp:
        target = Path(tmp)
        for p in files:
            copyfile(src/p, target/p)
        check(evaluate(target, name, actor, nominal) == good, 'Copied input differs')
        for key, ext, change, field, value, expected in probes(tick):
            path = target/f'{name}.{ext}'
            change(path, tick, field, value)
            try:
                evaluate(target, name, actor, nominal)
            except ValueError as err:
                check(expected in str(err), f'Wrong rejection for {key}: {err}')
                rejected[key] = str(err)
            else:
                raise AssertionError(f'Undetected {key}')
            copyfile(src/path.name, path)
        check(evaluate(target, name, actor, nominal) == good, 'Negative control contaminated the input')
    check(all(fingerprint(src/p) == sha for p, sha in before.items()), 'Original trial changed')
    return dict(name=name, tick=tick, rejected=rejected, original=before, actor=fingerprint(actor))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('root', type=Path)
    parser.add_argument('output', type=Path)
    args = parser.parse_args()
    result = run(args.root)
    print('Detected offline faults', len(result['rejected']))
    write(args.output, result)
