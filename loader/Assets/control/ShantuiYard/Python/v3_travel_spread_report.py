"""Motion, correction sensitivity and exploration exposure for the speed study.

Compare conditional and fixed draws on the same frozen parameters, then
examine different training endpoints on independent assignments. Do not
count a replay of one block as a dynamically realized alternative mission.
"""
import argparse
from pathlib import Path

import numpy as np

from v3_collect import write
from v3_trace import check
from v3_travel_data import load
from v3_travel_events import event_counts
from v3_travel_followup import summarize
from v3_travel_report import csv_rows, paired, read
from v3_travel_spread import (ARMS, MODELS, SPREAD, UPDATES, calibration, design,
                              lock, read as get, scale)
from v3_travel_run import digest

BINS = (.001, .09, .45, .9, 1.8, 4.5, 9.)
COLUMNS = ('linear_sq', 'physical_sq', 'raw_sq', 'latent_sq', 'entropy_delta', 'bias_abs')


def normal_motion(mu, sigma):
    """Mean absolute bias and second moment about the noise-free speed.

    Use quadrature in latent space and the actual tanh nonlinearity, not
    the derivative used by the training-only calibration.
    """
    g, w = np.polynomial.hermite.hermgauss(16)
    delta = 2000.*(np.tanh(mu[:, None]+np.sqrt(2.)*sigma[:, None]*g)-np.tanh(mu[:, None]))
    w = w/np.sqrt(np.pi)
    return abs(delta@w), (delta*delta)@w


def receipt_motion(e, signals):
    """Use the physical receipt and the same intervention ledger at every threshold."""
    replay, mean, raw, raw_mean, lock_flags, _ = np.asarray(signals, float).T
    sent = e.sent[e.ticks, 0]
    change = 90.*e.delta[:, 0]
    # The allowed replay tolerance of 0.002 mm/s is larger than the
    # smallest sensitivity threshold. Never substitute replay for sent.
    check(len(sent) == len(replay) and np.max(np.abs(replay-sent)) <= 2.e-6 and
          np.max(np.abs(1000.*abs(replay-raw)-change)) <= .002, 'Inconsistent speed correction')
    return (lock_flags == 0., change, 1000.*(sent-mean), 1000.*(raw-raw_mean),
            float(1000.*np.max(np.abs(replay-sent))))


def stats(e, model, label, key):
    """One noisy execution. Physical velocities reported in mm/s."""
    check(e.spec['sample'] is not None and e.runtime in (None, SPREAD), 'Expected a noisy policy')
    j = e.ticks[e.ticks % 5 == 0]//5
    x, mu, z = (e.shadow[k][j] for k in ('observation', 'mu', 'z'))
    rng = np.random.default_rng(e.spec['sample'])
    noise = rng.standard_normal(e.shadow['z'].shape, dtype=np.float32)[j]
    with np.load(model, allow_pickle=False) as model_data:
        std = np.exp(model_data['log_std'])
    factor = scale(x.astype(float), mu.astype(float)) if e.runtime == SPREAD else np.ones(len(j))
    spread = np.broadcast_to(std, noise.shape).copy()
    spread[:, 0] *= factor
    check(np.allclose(mu+noise*spread, z, rtol=0., atol=2.e-7), 'Unaligned Gaussian innovations')
    speed, sigma = mu[:, 0].astype(float), spread[:, 0].astype(float)
    bias, physical = normal_motion(speed, sigma)
    linear = 2000.*(1.-np.tanh(speed)**2)*sigma
    gap = 2000.*(np.tanh(z[:, 0].astype(float))-np.tanh(speed))
    active = []
    events, _ = event_counts(e, label, key, speed_pairs=active)
    check(events['decisions'] == len(j), 'Inconsistent decision count')
    # Each accepted counterfactual is reset at the next 20 Hz boundary to
    # the real pre-action history, including the reversal confirmation state.
    outside, change, movement, submitted, deviation = receipt_motion(e, active)
    rank = sensitivity(change, outside)
    check(rank['gt_0.900'] == events['speed'], 'Speed threshold accounting mismatch')
    result = dict(raw_sq=float(gap@gap), linear_sq=float(linear@linear),
                  latent_sq=float(sigma@sigma), physical_sq=float(physical.sum()),
                  bias_abs=float(bias.sum()), entropy_delta=float(np.log(factor).sum()),
                  submitted_sq=float(submitted@submitted), accepted_sq=float(movement@movement),
                  absolute=float(change[outside].sum()), max_mm_s=float(change[outside].max(initial=0.)),
                  receipt_replay_max_mm_s=deviation,
                  min_factor=float(factor.min()), max_factor=float(factor.max()),
                  **rank, **events)
    return result


def sensitivity(mm_s, mask):
    check(len(mm_s) == len(mask) and np.isfinite(mm_s).all() and (mm_s >= 0.).all(),
          'Invalid speed intervention history')
    return {f'gt_{b:.3f}': int(np.count_nonzero((mm_s > b) & mask)) for b in BINS}


def totals(rows):
    def total(k):
        return sum(r[k] for r in rows)
    n, steps = total('decisions'), total('steps')
    ids = ('speed', 'rate', 'lift', 'curl', 'outside', 'combined', 'combined_outside',
           'lower', 'mean_outside', 'lock', 'changed_lock', 'sample_only')
    return dict(n=len(rows), steps=steps, decisions=n, **{k:total(k) for k in ids},
                **{k[:-3]+'_rms':(total(k)/n)**.5 for k in COLUMNS if k.endswith('_sq')},
                **{k:total(k)/n for k in ('entropy_delta', 'bias_abs')},
                submitted_rms=(total('submitted_sq')/steps)**.5,
                accepted_rms=(total('accepted_sq')/steps)**.5,
                mean_adjustment=total('absolute')/(steps-total('lock')),
                maximum=max(r['max_mm_s'] for r in rows),
                receipt_replay_max_mm_s=max(r['receipt_replay_max_mm_s'] for r in rows),
                gt={f'{b:.3f}':total(f'gt_{b:.3f}') for b in BINS})


def run(root, group, actor, nominal):
    batch = root/group
    p = get(batch/'protocol.json')
    file = root/actor/'actor.npz'
    check(p['actor_sha256'] == digest(file) and p['nominal_sha256'] == digest(nominal),
          'Inconsistent study model')
    rows = []
    for key, task in p['trials'].items():
        e = load(batch, key, file, nominal)
        check(e.spec == task, 'Mismatched rollout')
        metrics = stats(e, file, group, key)
        rows.append(dict(group=group, key=key, model=actor, seed=task['seed'], sample=task['sample'],
                         course=task['course'], calibrated=e.runtime == SPREAD, **metrics))
    return rows


def report(root, nominal, output):
    base = lock(root, nominal)
    check(calibration(root) == get(base/'calibration.json'), 'Changed speed calibration')
    records, scores, paired_cases, traces, measured = {}, {}, {}, [], {}
    for arm in ARMS:
        paths = []
        for i in range(UPDATES):
            model = f'spread/{arm}/'+(f'ppo{i:02}' if i else 'initial')
            key = f'spread/{arm}/train{i:02}'
            block = run(root, key, model, nominal)
            paths.extend(block)
            measured[key] = totals(block)
        traces.extend(paths)
        measured['training/'+arm] = totals(paths)
    for name, model in MODELS.items():
        records[name], scores[name] = {}, {}
        for k, (role, cases) in design().items():
            group = f'spread/test/{name}/{k}'
            _, rows = read(root/group, cases, role)
            records[name][k] = rows
            scores[name][k] = summarize(rows, k == 'loop')
            if k == 'pose':
                scores[name][k]['recovered'] = sum(r['recovery']['met_probe'] for r in rows.values())
            if k not in ARMS:
                continue
            block = run(root, group, model, nominal)
            for q in block:
                v = rows[q['key']]
                check(q['combined_outside'] == v['drive']['combined_outside'] and
                      q['outside'] == v['corrections']['outside_lock_over_1pct'] and q['steps'] == v['steps'],
                      'Changed intervention record')
            traces.extend(block)
            measured[name+'/'+k] = totals(block)
            for flag in ('empty', 'haul'):
                portion = [r for r in block if (r['course'] == 'haul') == (flag == 'haul')]
                measured[name+'/'+k+'/'+flag] = totals(portion)
        paired_cases[name] = paired(records[name]['conditional'], records[name]['constant'])
    for k in ('route', 'constant', 'conditional'):
        paired_cases['endpoints/'+k] = paired(records['conditional'][k], records['constant'][k])
    check(len(traces) == 216, 'Missing training or noisy evaluation')
    output.mkdir(exist_ok=False)
    csv_rows(output/'exposure.csv', traces)
    write(output/'summary.json', dict(scores=scores, pairs=paired_cases, exposure=measured))


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('root', type=Path)
    cli.add_argument('nominal', type=Path)
    cli.add_argument('output', type=Path)
    args = cli.parse_args()
    report(args.root, args.nominal, args.output)
