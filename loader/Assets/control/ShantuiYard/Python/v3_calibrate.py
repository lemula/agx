"""Fit a causal six-channel nominal model, using only verified empty sessions."""
import argparse
import csv
from dataclasses import dataclass
import json
from pathlib import Path
import sys

import numpy as np

from v3_trace import OBS, check, fingerprint, read_pairs

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/'ROS2/src/shantui_yard'))
from shantui_yard.v3_dynamics import History, Nominal, CHANNELS, FLOORS, INPUTS, ridge
from shantui_yard.v3_empty import experiments, program
sys.path.pop(0)


@dataclass
class Run:
    name: str
    role: str
    x: np.ndarray
    y: np.ndarray
    ticks: np.ndarray
    rows: int

    def summary(self):
        return dict(id=self.name, partition=self.role, ticks=self.rows, included=len(self.y),
                    excluded=self.rows-len(self.y), range_min=self.y.min(axis=0).tolist(),
                    range_max=self.y.max(axis=0).tolist())


def read_empty(folder, name, *, ballast_check=False):
    role, index, delay = experiments()[name]
    check((folder/f'{name}.ballast.csv').exists() == ballast_check,
          f'{name}: cannot mix ballast trials with the empty calibration')
    check(not ballast_check or role == 'test', 'Ballast is restricted to held-out motions')
    obs = folder/f'{name}.obs.jsonl'
    with obs.open() as f, (folder/f'{name}.exec.csv').open(newline='') as g:
        states, sent, valid, _, _, _ = read_pairs(f, csv.DictReader(g), empty=True)
    n = len(sent)
    request = np.asarray(program(index))
    check(len(request) == n and valid.all(), f'{name}: partial or untrusted session')
    expected = request[np.maximum(0, np.arange(n)-delay)]
    check(np.allclose(sent, expected, atol=2e-6, rtol=0), f'{name}: stimulus mismatch')
    with obs.open() as f:
        for k, line in enumerate(f):
            r = json.loads(line)
            check(r['supervisor']['teacher'] == 'empty-motion-v1' and
                  r['sensor_ticks']['imu'] == k and k-r['sensor_ticks']['scan'] <= 15 and
                  not r['cmd']['waiting'] and not r['cmd']['reason'] and
                  (k == n or r['request'] == request[k].tolist()), f'{name}: stale input or intervention')
    # Audit-only channels. Reject a whole session if it cannot be certified as empty.
    with (folder/f'{name}.csv').open(newline='') as f:
        audit = list(csv.DictReader(f))
    check([int(r['tick']) for r in audit] == list(range(0, n, 5)) + [n] and
          audit[-1]['stage'] == 'EmptyComplete' and all(
              int(r['sensor_seed']) == 20200+index and not int(r['moving']) and
              float(r['bucket_kg']) == 0 and float(r['lip_z']) < -6. and
              float(r['heel_y']) > .012 and int(r['hits']) == 0 and int(r['delivered']) == 0
              for r in audit), f'{name}: unverified air cut, payload or intervention')
    with (folder/f'{name}.exec.csv').open(newline='') as f:
        check(all(float(r['lip_z']) < -6. and float(r['lip_y']) > .012
                  for r in csv.DictReader(f)), f'{name}: cutting edge outside empty corridor')
    return states[:n], sent, request


def samples(name, states, actions):
    role = experiments()[name][0]
    history = History()
    ticks, x, y = [], [], []
    for k, state in enumerate(states):
        obs = dict(zip(OBS, state))
        s = history.push(k, obs, actions[k-1] if k else None)
        if s.valid.all():
            ticks.append(k)
            x.append(s.x)
            y.append(s.y)
    check(len(x) > .85*len(states), f'{name}: insufficient valid support')
    return Run(name, role, np.stack(x), np.stack(y), np.array(ticks), len(states))


def concatenate(runs):
    return np.concatenate([r.x for r in runs]), np.concatenate([r.y for r in runs])


def choose_penalty(runs):
    check(len(runs) >= 3 and all(r.role == 'fit' for r in runs), 'Only fit sessions may enter tuning')
    scores = {}
    for exponent in (-8, -7, -6, -5, -4, -3, -2):
        alpha = 10.**exponent
        folds = []
        for i, hold in enumerate(runs):
            x, y = concatenate(runs[:i]+runs[i+1:])
            w, b = ridge(x, y, alpha)
            folds.append(float(np.mean(((hold.y-(hold.x@w+b))/np.maximum(y.std(axis=0), FLOORS))**2)))
        scores[alpha] = float(np.mean(folds))
    return min(scores, key=scores.get), scores


def fit(train, scale):
    check(all(r.role == 'scale' for r in scale) and len(scale) >= 2 and
          len({r.name for r in train+scale}) == len(train+scale), 'Overlapping fit and scale data')
    alpha, folds = choose_penalty(train)
    w, b = ridge(*concatenate(train), alpha)
    x, y = concatenate(scale)
    sigma = (y-(x@w+b)).std(axis=0, ddof=1)
    return Nominal(w, b, sigma, alpha), folds


def rmse(a):
    return np.sqrt(np.mean(a*a, axis=0))


def metrics(model, x, y):
    error = y - model.predict(x)
    z = error / np.maximum(model.sigma, FLOORS)
    return dict(samples=len(y), rmse=rmse(error).tolist(), bias=error.mean(axis=0).tolist(),
                mae=np.abs(error).mean(axis=0).tolist(), p95_abs=np.percentile(abs(error), 95, axis=0).tolist(),
                persistence_rmse=rmse(y-x[:, :6]).tolist(),
                saturation_fraction=np.mean(abs(z) >= 5, axis=0).tolist())


def bins(model, runs):
    x, y = concatenate(runs)
    # The two pose fields immediately follow the sine/cosine pair in phi.
    lift = x[:, INPUTS.index('lift')]
    speed = y[:, 0]
    out = {}
    for p, pose in [('low', lift < .015), ('carry', (.015 <= lift) & (lift < .18)),
                    ('high', lift >= .18)]:
        for s, moving in [('reverse', speed < -.08), ('rest', abs(speed) <= .08),
                          ('forward', speed > .08)]:
            use = pose & moving
            if use.any():
                out[p+'_'+s] = metrics(model, x[use], y[use])
    return out


def delay_test(model, aligned, pending):
    # Test exactly the same ticks in the two time conventions.
    common, i, j = np.intersect1d(aligned.ticks, pending.ticks, return_indices=True)
    changing = np.max(abs(aligned.x[i, 6:10] - pending.x[j, 6:10]), axis=1) > 1e-5
    check(changing.any(), 'No actual command perturbation')
    i, j = i[changing], j[changing]
    return dict(aligned=metrics(model, aligned.x[i], aligned.y[i]),
                request_as_execution=metrics(model, pending.x[j], pending.y[j]))


def calibrate(folder):
    cases = experiments()
    groups = {role: [] for role in ('fit', 'scale', 'test', 'delay')}
    unaligned = {}
    hashes = {}
    for name, (role, _, _) in cases.items():
        states, cmd, requested = read_empty(folder, name)
        groups[role].append(samples(name, states, cmd))
        if role == 'delay':
            unaligned[name] = samples(name, states, requested)
        for suffix in ('obs.jsonl', 'exec.csv', 'csv'):
            file = folder/f'{name}.{suffix}'
            hashes[file.name] = fingerprint(file)
    model, scores = fit(groups['fit'], groups['scale'])
    path = folder/'nominal.json'
    path.write_text(json.dumps(model.to_dict(), indent=2, allow_nan=False)+'\n')
    frozen = Nominal.load(path)
    stats = dict(model_sha256=fingerprint(path), empty_sha256=hashes, channels=CHANNELS,
                 grouped_cv_loss=scores, selected_alpha=model.alpha,
                 raw_sigma=model.sigma.tolist(), effective_sigma=np.maximum(model.sigma, FLOORS).tolist(),
                 sessions=[r.summary() for group in groups.values() for r in group],
                 splits={key: metrics(frozen, *concatenate(group)) for key, group in groups.items()},
                 per_test_run={r.name: metrics(frozen, r.x, r.y) for r in groups['test']},
                 test_bins=bins(frozen, groups['test']),
                 delay={r.name: delay_test(frozen, r, unaligned[r.name]) for r in groups['delay']})
    (folder/'calibration.json').write_text(json.dumps(stats, indent=2, allow_nan=False)+'\n')
    return stats


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('folder', type=Path)
    result = calibrate(parser.parse_args().folder)
    print(json.dumps(result['splits']['test'], indent=2))
