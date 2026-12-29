"""Held-out AGX bucket mass sensitivity check. Does not fit or modify the nominal model."""
import argparse
import csv
from pathlib import Path

import numpy as np

from v3_calibrate import OBS, Nominal, check, fingerprint, read_empty, samples
from v3_collect import design
from v3_dataset import verify_fixture, write_json
from v3_findings import save_rows
from v3_validate import read


PROGRAMS = ('e11', 'e12', 'e13')
LEVELS = (0, 200, 400, 600)
POSES = ('low', 'carry', 'high', 'tip')


def stations(cmd):
    """Final 250 ms of a low hold, final carry, first raised hold and tip hold."""
    boundaries = np.r_[0, 1+np.flatnonzero((abs(np.diff(cmd, axis=0)) > 1.e-7).any(1)), len(cmd)]
    poses = {}
    for a, b in zip(boundaries, boundaries[1:]):
        if b-a < 55 or abs(cmd[a, 0]) > .001 or abs(cmd[a, 1]) > .001:
            continue
        lift, curl = cmd[a, 2:]
        if lift < -.02:
            key = 'low'
        elif abs(lift-.07) < .001 and abs(curl-.095) < .001 and b == len(cmd):
            key = 'carry'
        elif lift > .33:
            key = 'tip' if curl < -.10 else 'high'
        else:
            continue
        poses.setdefault(key, np.arange(b-25, b))
    check(set(poses) == set(POSES), 'Missing sustained pose')
    return poses


def ledger(path, extra, n):
    with path.open(newline='') as f:
        records = list(csv.DictReader(f))
    check([int(r['tick']) for r in records] == [0, n+1], 'Incomplete mass readback')
    base = float(records[0]['initial_kg'])
    check(base > 0. and all(int(r['extra_kg']) == extra and float(r['initial_kg']) == base and
                          abs(float(r['readback_kg'])-base-extra) < .001 for r in records),
          'Unexpected native mass')
    return base


def evidence(root, model, level, trial, actions):
    folder = root/'ballast'/str(level)
    check(read(folder/'design.json') == design(), 'Unexpected trial declarations')
    verify_fixture(folder, trial, design()[trial])
    obs, cmd, _ = read_empty(folder, trial, ballast_check=True)
    base = ledger(folder/f'{trial}.ballast.csv', level, len(cmd))
    check(np.array_equal(cmd, actions), 'Commands differ across mass conditions')
    stream = samples(trial, obs, cmd)
    error = stream.y-model.predict(stream.x)
    results = []
    for pose, ticks in stations(actions).items():
        idx = np.searchsorted(stream.ticks, ticks)
        check(np.all(idx < len(stream.ticks)) and np.array_equal(stream.ticks[idx], ticks),
              'Unusable sample in a sustained pose')
        actual_pose = obs[ticks][:, [OBS.index(k) for k in ('lift', 'curl')]]
        deviation = abs(actual_pose-actions[ticks, 2:]).max(0)
        speed = abs(obs[ticks][:, [OBS.index(k) for k in ('speed', 'wheel_speed')]]).max()
        check(speed < .025 and np.all(deviation < [.001, .0015]), 'Unsettled ballast hold')
        row = dict(trial=trial, extra_kg=level, base_kg=base, pose=pose,
                   start=int(ticks[0]), end_inclusive=int(ticks[-1]), samples=len(ticks),
                   lift_m=float(actual_pose[:, 0].mean()), curl_m=float(actual_pose[:, 1].mean()),
                   max_speed_mps=float(speed), max_lift_deviation_m=float(deviation[0]),
                   max_curl_deviation_m=float(deviation[1]))
        for k, label in ((4, 'lift'), (5, 'curl')):
            row[label+'_force_n'] = float(stream.y[idx, k].mean())
            row[label+'_residual_n'] = float(error[idx, k].mean())
            row[label+'_residual_std_n'] = float(error[idx, k].std(ddof=1))
        results.append(row)
    return results


def summarize(rows):
    results = {}
    for pose in POSES:
        chosen = sorted((r for r in rows if r['pose'] == pose), key=lambda r:(r['trial'], r['extra_kg']))
        check([(r['trial'], r['extra_kg']) for r in chosen] == [(t, w) for t in PROGRAMS for w in LEVELS],
              'Unpaired mass levels')
        results[pose] = {}
        for field in ('lift_force_n', 'curl_force_n', 'lift_residual_n', 'curl_residual_n'):
            a = np.asarray([r[field] for r in chosen]).reshape(len(PROGRAMS), len(LEVELS))
            change = a-a[:, [0]]
            results[pose][field] = dict(mean=a.mean(0).tolist(),
                                        mean_difference_from_zero=change.mean(0).tolist(),
                                        min_difference_from_zero=change.min(0).tolist(),
                                        max_difference_from_zero=change.max(0).tolist(),
                                        increasing_trials=int((np.diff(a, axis=1) > 0.).all(1).sum()),
                                        decreasing_trials=int((np.diff(a, axis=1) < 0.).all(1).sum()))
    return results


def audit(root):
    path = root/'nominal.json'
    digest = fingerprint(path)
    check(digest == read(root/'calibration.json')['model_sha256'], 'Changed calibration')
    model = Nominal.load(path)
    rows, controls = [], {}
    for name in PROGRAMS:
        _, original, _ = read_empty(root, name)
        controls[name] = {ext: fingerprint(root/f'{name}.{ext}') ==
                          fingerprint(root/'ballast'/'0'/f'{name}.{ext}')
                          for ext in ('csv', 'exec.csv', 'obs.jsonl', 'fixture.csv')}
        for level in LEVELS:
            rows.extend(evidence(root, model, level, name, original))
    check(fingerprint(path) == digest and len(set(r['base_kg'] for r in rows)) == 1,
          'Changed reference mass or model')
    report = dict(nominal_sha256=digest, programs=list(PROGRAMS), levels_kg=list(LEVELS),
                  base_kg=rows[0]['base_kg'], controls=controls, summary=summarize(rows))
    save_rows(root/'ballast/holds.csv', rows)
    write_json(root/'ballast/summary.json', report)
    return report


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('root', type=Path)
    print(audit(parser.parse_args().root)['summary']['carry']['lift_residual_n'])
