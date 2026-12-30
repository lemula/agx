"""20 Hz identified chassis dynamics for optimizing the travel policy prior.

This is a training-only approximation. All reported policy trials, including
on-policy PPO sampling, must be run separately in the AGX editor fixture.
"""
import argparse
import csv
import json
from pathlib import Path

import numpy as np

from v3_trace import check, fingerprint
from v3_collect import write

DT = .05
TRAVEL = ('ToBay', 'ReturnPark', 'ExitBay', 'EnterDock')
SPLIT = {'fit': (1, 2, 3, 4, 9, 10), 'validation': (5, 6)}
NAMES = ('speed', 'average_forward', 'hinge_rate', 'lateral_slip', 'yaw_residual')


def samples(root, name, *, timing=False):
    with (root/f'{name}.csv').open(encoding='utf-8-sig') as f:
        records = list(csv.DictReader(f))
    with (root/f'{name}.exec.csv').open() as f:
        actions = np.array([[float(row['speed_cmd']), float(row['rate_cmd'])]
                            for row in csv.DictReader(f) if row['accepted'] == '1'])
    check(len(actions) == int(records[-1]['tick']), 'Discontinuous command record')
    data = np.array([[float(row[k]) for k in ('tick', 'x', 'y', 'yaw', 'gamma', 'speed')]
                     for row in records])
    stages = np.array([r['stage'] for r in records])
    idx = np.flatnonzero((np.diff(data[:, 0]) == 5) & np.isin(stages[:-1], TRAVEL) &
                         (stages[:-1] == stages[1:]) & (data[:-1, 0] >= 6))
    a, b = data[idx], data[idx+1]
    k = a[:, 0].astype(int)
    vel = a[:, 5]
    dx, dy = (b[:, 1]-a[:, 1])/DT, (b[:, 2]-a[:, 2])/DT
    yaw = np.arctan2(np.sin(b[:, 3]-a[:, 3]), np.cos(b[:, 3]-a[:, 3]))/DT
    psi = a[:, 3]+.5*yaw*DT
    forward = dx*np.cos(psi)+dy*np.sin(psi)
    lateral = dy*np.cos(psi)-dx*np.sin(psi)
    omega = (b[:, 4]-a[:, 4])/DT
    g = .5*(a[:, 4]+b[:, 4])
    residual = yaw-(np.sin(g)*forward-1.17*omega)/(1.17+1.48*np.cos(g))
    loaded = np.isin(stages[idx], ('ExitBay', 'EnterDock')).astype(float)
    # Actual mean for the LPV fits. For policy rollouts with an unmodified
    # five-point linear ramp this is exactly 0.4*previous + 0.6*endpoint.
    mean = actions[k[:, None]+np.arange(5)].mean(1)
    values = np.column_stack((vel, actions[k-6], actions[k-1], mean, loaded, g, b[:, 5],
                              forward, omega, lateral, residual))
    return (values, k, stages[idx]) if timing else values


def features(v, v0, w0, vp, wp, vc, wc, loaded, g, ops=np):
    # Separate columns for actuator lag and lateral slip. Vanish at rest.
    speed = ops.stack((v-vp, vp-v0, vc-vp, vp*g*g, vp, (vc-vp)*loaded), axis=-1)
    steering = ops.stack((wc-wp, wp-w0, wp, vp*g, wp*abs(vp)), axis=-1)
    return speed, steering


def slip_features(u, omega, loaded, g, ops=np):
    return ops.stack((u*g, abs(u)*g, u*g*loaded, abs(u)*g*loaded,
                      omega, omega*u, omega*abs(u), omega*loaded), axis=-1)


def ridge(x, y, penalty):
    return np.linalg.solve(x.T@x+penalty*np.eye(x.shape[1]), x.T@y)


def predict(weights, v, v0, w0, vp, wp, vc, wc, loaded, g0, ops=np):
    x, w = features(v, v0, w0, vp, wp, vc, wc, loaded, g0, ops)
    speed_pair = x@weights['speed']
    v1 = vp+speed_pair[..., 0]
    u = vp+speed_pair[..., 1]
    omega = wp+w@weights['steering']
    slip = slip_features(u, omega, loaded, g0+.5*DT*omega, ops)@weights['slip']
    return v1, u, omega, slip[..., 0], slip[..., 1]


def fit(root, dest):
    inputs, stats = {}, {}
    for split, pairs in SPLIT.items():
        names = [f'p{i:02}{suffix}' for i in pairs for suffix in 'ab']
        data = np.vstack([samples(root, name) for name in names])
        inputs[split] = {n: [fingerprint(root/f'{n}{s}') for s in ('.csv', '.exec.csv')] for n in names}
        v, v0, w0, vp, wp, vc, wc, loaded, g, v1, u, omega, lateral, residual = data.T
        g0 = g-.5*DT*omega
        if split == 'fit':
            x, w = features(v, v0, w0, vp, wp, vc, wc, loaded, g0)
            weights = dict(speed=ridge(x, np.column_stack((v1-vp, u-vp)), .05),
                           steering=ridge(w, omega-wp, .05),
                           slip=ridge(slip_features(u, omega, loaded, g),
                                      np.column_stack((lateral, residual)), .1))
        predictions = np.column_stack(predict(weights, v, v0, w0, vp, wp, vc, wc, loaded, g0))
        baseline = np.column_stack((vc, vc, wc, np.zeros_like(v), np.zeros_like(v)))
        def rms(error):
            return dict(zip(NAMES, np.sqrt(np.mean(error**2, axis=0)).tolist()))
        stats[split] = dict(count=len(data), rmse=rms(predictions-data[:, -5:]),
                            unmodeled_rmse=rms(baseline-data[:, -5:]))
    write(dest, dict(inputs=inputs, weights={k: v.tolist() for k, v in weights.items()}, statistics=stats))
    print(json.dumps(stats['validation'], indent=2))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('root', type=Path)
    parser.add_argument('dest', type=Path)
    args = parser.parse_args()
    fit(args.root, args.dest)
