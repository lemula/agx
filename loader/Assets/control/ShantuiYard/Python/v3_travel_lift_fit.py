"""Fit a causal lift feature inside one PPO actor, without reusing test outcomes.

Inputs are from the two completed AGX coefficient searches, including both
the 96+120 optimization trials and the 72 developmental comparisons. Labels
can use the later measured stroke only in this training program.
"""
import csv
import json
from pathlib import Path
import sys

import numpy as np

from v3_trace import check
from v3_travel_run import YARD, digest

sys.path.insert(0, str(YARD/'ROS2/src/shantui_yard'))
from shantui_yard.v3_lift_actor import (FORMAT, RESERVE, SHAPE, LIMIT_MM, TravelActor,
                                        causal_design, equilibrium_offset)
sys.path.pop(0)


def read(file):
    return json.loads(file.read_text())


def lift_window(folder, key, row):
    """Observed pre-lift decisions and 100 Hz truth, aligned at the intake leg."""
    first = row['legs'][1]['start_tick']
    t = np.arange(first, row['t1']+1)
    with np.load(folder/(key+'.shadow.npz'), allow_pickle=False) as log:
        check(str(log['actor_sha256']) == row['actor_sha256'], 'Wrong training actor')
        x = log['observation']
        t = t[30.*x[t//5, 68] >= 5.]
    check(len(t) and np.all(np.diff(t) == 1) and t[0] % 5 == 0, 'Missing carry window')
    with (folder/(key+'.exec.csv')).open() as f:
        lines = []
        for k, r in enumerate(csv.DictReader(f)):
            if k > t[-1]:
                break
            if k >= t[0]-1:
                check(k == int(r['tick']) and int(r['accepted']), 'Lift clock mismatch')
                lines.append([float(r['lift']), float(r['lift_cmd'])])
    check(len(lines) == len(t)+1, 'Incomplete lift samples')
    measured, target = np.asarray(lines).T
    error = 1000.*(measured[1:]-target[:-1])
    return t, x, error


def center(error, ids, first=5, last=37):
    """Midrange correction for predicted deviations, including zero error.

    A constant offset minimizing the maximum absolute travel error would
    center the future extrema. The actuator cannot apply an offset instantly.
    This is a hint for temporal training, not a simulation of its response.
    """
    check(len(error) and len(ids) and 0 <= first < last and ids.min() >= 0 and ids.max() < len(error)
          and np.isfinite(error).all(), 'Invalid trajectory horizon')
    ticks = ids[:, None]+np.arange(first, last+1)
    samples = np.pad(error, (0, last))[ticks]
    lo, hi = np.minimum(0., samples.min(axis=1)), np.maximum(0., samples.max(axis=1))
    return -.5*(lo+hi)


def examples(root):
    for study in ('refine', 'shock'):
        for i in range(5):
            for j in range(6):
                base = root/study/f'g{i:02}'/f'p{j}'/'rollouts'
                results = read(base/'evaluation.json')
                p = read(base/'protocol.json')
                check(p['role'] == 'fit' and set(results) == set(p['trials'])
                      and p['actor_sha256'] == digest(base.parent/'actor.npz'), 'Wrong fit source')
                for key, row in results.items():
                    check(p['trials'][key] == row['spec'] and row['spec']['course'] == 'haul'
                          and row['spec']['sample'] is None and p['actor_sha256'] == row['actor_sha256'],
                          'Training manifest mismatch')
                    t, obs, error = lift_window(base, key, row)
                    ii = t[t % 5 == 0]//5
                    features = causal_design(obs)[ii]
                    label = center(error, ii*5-t[0])
                    rise = 3.*np.min(obs[ii, 92:94]-obs[ii-3, 92:94], axis=1)
                    info = dict(source=str(base.relative_to(root))+'/'+key, frames=len(ii),
                                has_rise=bool((rise >= .040).any()), peak_mm=float(np.max(abs(error))),
                                active=int(np.sum(features.any(axis=(1, 2)))),
                                trace=digest(base/(key+'.exec.csv')), policy=digest(base/(key+'.shadow.npz')))
                    yield features, label, info


def solve(x, y, weight=6.):
    """Weighted ridge fit in inverse-tanh space with a temporal roughness penalty."""
    check(x.ndim == 3 and x.shape == (len(y), *SHAPE) and np.isfinite(x).all() and np.isfinite(y).all(),
          'Invalid temporal observations')
    b = np.arctanh(np.clip(y/LIMIT_MM, -.95, .95))
    design = x.reshape(len(b), -1)
    # Include small and absent responses. Give a larger weight to the rare
    # cases near the ±2 mm acceptance boundary, irrespective of final verdict.
    wt = (1.+weight*np.minimum(1., abs(y))**2)[:, None]
    eye = np.eye(design.shape[1])
    diff = eye[SHAPE[1]:]-eye[:-SHAPE[1]]
    reg = 6.*eye+30.*(diff.T@diff)
    w = np.linalg.solve(design.T@(design*wt)+reg, (design*wt).T@b)
    return w.reshape(SHAPE).astype(np.float32)


def fit(root):
    xs, ys, audit = [], [], []
    for x, y, record in examples(root):
        xs.append(x)
        ys.append(y)
        audit.append(record)
    check(len(audit) == 288 and len({a['source'] for a in audit}) == len(audit), 'Incomplete search set')
    x, y = np.concatenate(xs), np.concatenate(ys)
    active = x.any((1, 2))
    w = solve(x, y)
    pred = equilibrium_offset(x, w)
    for row, v in zip(audit, xs):
        row['peak_prediction_mm'] = float(abs(equilibrium_offset(v, w)).max())
    peak = np.concatenate([np.full(len(v), a['peak_mm']) for v, a in zip(xs, audit)])
    index = np.concatenate([np.full(len(v), i) for i, v in enumerate(xs)])
    held_out = []
    for j in np.unique(index[peak > 2.]):
        sel = index != j
        theta = solve(x[sel], y[sel])
        held_out.append(dict(source=audit[j]['source'], peak=float(equilibrium_offset(xs[j], theta).max())))
    weights = 1.+6.*np.minimum(1., abs(y[active]))**2
    def weighted(a):
        return float(np.average(a[active]**2, weights=weights)**.5)
    return dict(code=digest(Path(__file__)), offset_limit=LIMIT_MM, coefficients=w.tolist(), trials=audit,
                frames=len(y), active=int(active.sum()), large=sum(v['has_rise'] for v in audit),
                held_out=held_out, weighted_before=weighted(y), weighted_after=weighted(y-pred),
                low_weight=solve(x, y, 1.).tolist(), high_weight=solve(x, y, 16.).tolist(),
                before=float(np.mean(y[active]**2)**.5), after=float(np.mean((y-pred)[active]**2)**.5))


def extend(parent, dest, nominal, weights):
    kernel = np.asarray(weights, dtype=np.float32)
    with np.load(parent, allow_pickle=False) as source:
        check(str(source['format']) == RESERVE and 'lift_kernel' not in source.files, 'Wrong ancestor')
        params = {k:source[k] for k in source.files if k != 'format'}
    dest.parent.mkdir(parents=True, exist_ok=True)
    with dest.open('xb') as stream:
        np.savez_compressed(stream, format=FORMAT, lift_kernel=kernel, **params)
    verify(parent, dest, nominal, kernel)


def verify(parent, actor, nominal, weights):
    candidate = TravelActor(actor, digest(nominal))
    with np.load(parent, allow_pickle=False) as source:
        check(str(source['format']) == RESERVE and
              set(candidate.params) == (set(source.files)-{'format','schema','nominal_sha256'}) | {'lift_kernel'}
              and all(np.array_equal(source[k], v) for k, v in candidate.params.items() if k != 'lift_kernel')
              and np.array_equal(candidate.kernel, np.asarray(weights, np.float32)), 'Unapproved parameter change')
