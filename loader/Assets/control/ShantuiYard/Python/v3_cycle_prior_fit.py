"""Reproduce the three contact priors from existing first-bucket demonstrations.

Usage: python3 v3_cycle_prior_fit.py PHASE2 --output priors.json

Offline fitting needs NumPy and SciPy. The simulation and replay never import
this module and do not require SciPy.

This is an offline least-squares initialization diagnostic. The fitted late
braking curve is not the deployed internal goal. The speed head keeps the
feed terms and replaces that curve by a continuous goal-gap taper. Steering
is initialized separately. No PPO samples, evaluation buckets or other
stations' mass / material labels are used to train these priors.
"""
import argparse
import json
import math
from pathlib import Path
import sys

import numpy as np

from v3_dataset import ACTION_SCALE, ID, check, fingerprint, normalize, schema, write_json

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/'ROS2/src/shantui_yard'))
from shantui_yard.v3_bc_actor import FORMAT, SCHEMA_HASH
sys.path.pop(0)

# Pin the same paired split as v3_bc.py without importing PyTorch.
SPLITS = {role: [f'p{j:02}{suffix}' for j in pairs for suffix in ('a', 'b')]
          for role, pairs in [('fit', (1, 2, 3, 4, 9, 10)), ('development', (5, 6)), ('held_out', (7, 8))]}
FEED = ('base', 'force_slope', 'force_threshold', 'slip_slope', 'slip_threshold',
        'braking_midpoint_m', 'braking_gain_per_m')
STROKE = ('engagement_m', 'engagement_gain_per_m', 'base', 'advance_slope', 'force_slope',
          'slip_slope', 'ceiling')
INITIAL = {'speed': [.42, .20, .60, .4, .08, 1.24, 60.],
           'lift': [.30, 60., .015, .015, .015, .01, .046],
           'curl': [.30, 60., .015, .015, .015, .01, .075]}
BOUNDS = ([.35, .01, .25, .2, .04, 1., 10.], [.43, .50, 1., 2., .20, 1.33, 100.])
AXIS = {'speed': 0, 'lift': 2, 'curl': 3}
MAX_EVAL = 80


def _select(x, y, mask, reset):
    """Keep the first reset-delimited trajectory. All features are measured before action."""
    n = len(x)
    check(n > 0 and x.shape == (n, 160) and y.shape == mask.shape == (n, 4)
          and reset.shape == (n,) and mask.dtype == reset.dtype == np.bool_
          and reset[0] and np.isfinite(x).all() and np.isfinite(y).all(), 'Invalid prior samples')
    active = (np.cumsum(reset) == 1) & (x[:, ID['contact']] == 1.)
    check(active.any() and mask[active].any(axis=0).all(), 'No usable contact labels')
    measured = x[active].astype(float)
    advance = measured[:, ID['lip_peak_m']]
    force = (measured[:, ID['left_n']]+measured[:, ID['right_n']])/110000. - .4
    slip = measured[:, ID['slip']]*measured[:, ID['slip_valid']]
    inputs = np.column_stack((advance, force, slip))
    target = y[active].astype(float)
    # A velocity label is in m/s, while each stroke is a 50 ms setpoint change.
    target[:, 2:] /= .05
    return inputs, target, mask[active]


def _record(folder, name, protocol):
    record = json.loads((folder/f'{name}.quality.json').read_text())
    check(record['name'] == name and record['hashes']['nominal.json'] == protocol['nominal_sha256'],
          f'Different nominal model for {name}')
    policy = folder/f'{name}.policy.npz'
    signals = folder/f'{name}.signals.npz'
    for path in (policy, signals):
        check(fingerprint(path) == record['hashes'][path.name], f'Changed data product: {path.name}')
    check(protocol['sha256'][name] == record['hashes'][policy.name], f'Changed BC data for {name}')
    with np.load(policy, allow_pickle=False) as p, np.load(signals, allow_pickle=False) as s:
        tick, reset, cycles = p['tick'], p['reset'], s['cycle']
        check(np.array_equal(tick, 5*np.arange(record['windows'])) and tick.size > 0 and
              np.issubdtype(tick.dtype, np.integer) and
              len(cycles) == record['steps']+1 and tick[-1]+5 < len(cycles) and
              np.array_equal(np.cumsum(reset), cycles[tick]) and int(reset.sum()) == len(record['buckets']),
              f'Tick, reset or bucket mismatch for {name}')
        x, y = s['si'][tick], p['physical_target']
        check(np.array_equal(normalize(x), p['observation']) and
              np.array_equal((y/ACTION_SCALE).astype(np.float32), p['target']),
              f'Incorrect observation or action units for {name}')
        selected = _select(x, y, p['mask'], reset)
    digest = {path.name: record['hashes'][path.name] for path in (signals, policy)}
    digest[name+'.quality.json'] = fingerprint(folder/f'{name}.quality.json')
    return selected, record, digest


def _data(folder, protocol, split):
    check(split in ('fit', 'development'), 'Evaluation samples cannot be opened')
    samples, records, sources = [], {}, {}
    for name in SPLITS[split]:
        block, record, digest = _record(folder, name, protocol)
        samples.append(block)
        records[name] = record
        sources.update(digest)
    return tuple(np.vstack(part) for part in zip(*samples)), records, sources


def _predict(params, inputs, axis):
    advance, force, slip = inputs.T
    a, b, c, d, e, f, g = params
    if axis == 'speed':
        feed = a-b*np.maximum(force-c, 0.)-d*np.maximum(slip-e, 0.)
        return np.clip(feed, 0., .43)/(1.+np.exp((advance-f)*g))
    engage = 1./(1.+np.exp((a-advance)*b))
    return engage*np.clip(c+d*advance+e*force+f*slip, 0., g)


def _metrics(params, axis, data, constant):
    x, y, mask = data
    j = AXIS[axis]
    valid = mask[:, j]
    target = y[valid, j]
    error = _predict(params, x, axis)[valid]-target
    out = dict(samples=len(target), rmse_mps=float(np.mean(error**2)**.5),
               mae_mps=float(np.mean(abs(error))),
               fit_mean_baseline_rmse_mps=float(np.mean((target-constant)**2)**.5),
               maximum_slip=float(x[valid, 2].max()))
    if axis == 'speed':
        out['slip_active'] = int((x[valid, 2] > params[4]).sum())
    else:
        unsaturated = params[2]+x[valid]@params[3:6]
        out['ceiling_active'] = int((unsaturated >= params[6]).sum())
    return out


def _fit(axis, data):
    from scipy.optimize import least_squares
    x, y, mask = data
    j = AXIS[axis]
    valid = mask[:, j]
    target = y[valid, j]

    def residual(p):
        return _predict(p, x, axis)[valid]-target

    initial = INITIAL[axis]
    speed = axis == 'speed'
    names = FEED if speed else STROKE
    bounds = BOUNDS if speed else (-np.inf, np.inf)
    result = least_squares(residual, initial, bounds=bounds, method='trf', max_nfev=MAX_EVAL)
    p = result.x
    check(result.success and np.isfinite(p).all() and np.isfinite(result.fun).all()
          and np.linalg.norm(result.fun) <= np.linalg.norm(residual(initial)), 'Fit failed: '+axis)
    unsupported = [key for key, norm in zip(names, np.linalg.norm(result.jac, axis=0)) if norm == 0.]
    baseline = float(target.mean())
    return dict(parameters=dict(zip(names, p.tolist())), initial=initial,
                bounds=list(BOUNDS) if speed else None, nfev=int(result.nfev),
                jacobian_rank=int(np.linalg.matrix_rank(result.jac)),
                locally_inactive=unsupported, fit_mean_mps=baseline,
                fit=_metrics(p, axis, data, baseline))


def _timing(records):
    """Only single-bucket fitting runs determine the reference time and rate."""
    names = [k for k, q in records.items() if len(q['buckets']) == 1]
    times = [records[k]['duration_s'] for k in names]
    masses = [records[k]['buckets'][0]['scale_kg'] for k in names]
    check(len(names) == 8 and all(math.isfinite(v) and v > 0 for v in times+masses),
          'Expected eight complete single-bucket references')
    q95 = float(np.quantile(times, .95))
    return dict(names=names, seconds=sum(times), scale_kg=sum(masses),
                reference_tph=3.6*sum(masses)/sum(times), duration_p95_s=q95,
                timeout_s=math.ceil(1.5*q95))


def fit(folder: Path) -> dict:
    import scipy
    protocol_path = folder/'bc/protocol.json'
    protocol = json.loads(protocol_path.read_text())
    check(protocol['architecture'] == FORMAT and protocol['schema'] == SCHEMA_HASH and
          protocol['splits'] == SPLITS and protocol['nominal_sha256'] == fingerprint(folder/'nominal.json'),
          'Expected the original V3 BC protocol, schema and paired split')
    design = json.loads((folder/'schema.json').read_text())
    check(design == json.loads(json.dumps(dict(schema(), action_scale=ACTION_SCALE.tolist()))),
          'Changed observations or action scales')
    train, records, sources = _data(folder, protocol, 'fit')
    result = {axis: _fit(axis, train) for axis in AXIS}
    # Development labels are opened only after the final parameter values are fixed.
    dev, _, hashes = _data(folder, protocol, 'development')
    for axis, model in result.items():
        p = np.array(list(model['parameters'].values()))
        model['development'] = _metrics(p, axis, dev, model['fit_mean_mps'])
    sources.update(hashes)
    sources['bc/protocol.json'] = fingerprint(protocol_path)
    return dict(format='shantui-v3-cycle-prior-fit-v1', numpy=np.__version__, scipy=scipy.__version__,
                solver='scipy.optimize.least_squares/trf', max_nfev=MAX_EVAL, schema=SCHEMA_HASH,
                sha256=sources, first_bucket_only=True, split={k: SPLITS[k] for k in ('fit', 'development')},
                normalization='advance m, summed lift force / 110000 N - 0.4, valid slip fraction',
                units='m/s', timing=_timing(records), models=result,
                interpretation='Offline demonstration fit only. No PPO effect or closed-loop score. '
                               'Zero-Jacobian terms have no local data support. The controller uses a '
                               'goal gap in place of fitted late braking and separately initializes steering.')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('folder', type=Path)
    parser.add_argument('--output', type=Path)
    args = parser.parse_args()
    report = fit(args.folder)
    if args.output:
        write_json(args.output, report)
    print(json.dumps(report, indent=2, allow_nan=False))
