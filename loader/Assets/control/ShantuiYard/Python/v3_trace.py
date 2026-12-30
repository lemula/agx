"""Join the simulation teacher with the Unity drive boundary by physical tick.

The returned NPZ is a four-channel demonstration, not the future 160-D policy
tensor. Unity truth is checked independently and never flattened into features.
"""
import argparse
import csv
import hashlib
from itertools import zip_longest
import json
import math
from pathlib import Path

import numpy as np


ACT = ('speed', 'rate', 'lift', 'curl')
LIMITS = ((-2, 2), (-.30, .30), (-.05, .52), (-.15, .115))
OBS = ('speed', 'wheel_speed', 'gamma', 'lift', 'curl', 'split', 'left_n', 'right_n',
       'curl_n', 'lip_height', 'heel_height', 'reach')
SAMPLES = 5
DELTA = np.array([1.8, 1.4, .084, .115]) * .01
# On the original indoor rig, vehicle speeds are estimates. The remaining
# channels below are mirrored at the same physics step, up to float printing.
MIRRORED = ('gamma', 'lift', 'curl', 'split', 'left_n', 'right_n', 'curl_n', 'lip_height')


def check(condition, text):
    if not condition:
        raise ValueError(text)


def fingerprint(path):
    with open(path, 'rb') as f:
        return hashlib.file_digest(f, 'sha256').hexdigest()


def read_pairs(observations, executions, *, empty=False, short=False, travel=False, rejected_fault=None):
    check(sum((short, empty, travel)) <= 1, 'Separate calibration, short and travel records')
    data, actions, valid, stages, events = [], [], [], [], []
    peak = np.zeros(4)
    terminal = False
    for i, (line, row) in enumerate(zip_longest(observations, executions)):
        # A fusion exception can stop the bridge before it logs a final
        # observation. Only the travel failure auditor may consume this
        # rejected, actionless tick. Never insert a state or a target.
        if travel and rejected_fault is not None and not terminal and line is None and row:
            check(int(row['tick']) == i and row['stage'] == 'Fault' and row['accepted'] == '0'
                  and all(row[k+'_cmd'] == '' for k in ACT)
                  and not any(int(row[k]) for k in ('hits', 'traffic_hits', 'emergency')),
                  'Unverified rejected terminal')
            rejected_fault(row)
            terminal = True
            continue
        check(not terminal and line and row, f'Unpaired tick or data after terminal at {i}')
        item = json.loads(line)
        obs, cmd = item['obs'], item['cmd']
        check(int(row['tick']) == item['tick'] == i and
              obs['stamp']['sec'] * 10**9 + obs['stamp']['nanosec'] == i * 10**7,
              f'Physical tick gap or wrong timestamp at {i}')
        check(item['sensor_ticks'] and all(0 <= t <= i for t in item['sensor_ticks'].values()),
              f'Future sensor frame at {i}')
        check(row['stage'] == cmd['stage'] and int(row['cycle']) == cmd['cycle'],
              f'Event mismatch at {i}')
        check(not any(int(row[k]) for k in ('hits', 'traffic_hits', 'emergency')),
              f'Intervention at {i}')
        check(all(math.isfinite(obs[k]) for k in OBS), f'Nonfinite observation at {i}')
        check(all(math.isfinite(float(row[k])) for k in ('speed', 'wheel_speed', 'lip_x', 'lip_z')),
              f'Nonfinite audit state at {i}')
        for key in MIRRORED:
            sample = float(row['lip_y' if key == 'lip_height' else key])
            tol = .01 if key.endswith('_n') else 1e-6
            check(math.isfinite(sample) and abs(obs[key] - sample) <= tol,
                  f'Pre-step {key} mismatch at {i}')
        data.append([obs[k] for k in OBS])
        valid.append(obs['enabled'] and obs['clear'] and obs['valid'] and not obs['stop'])
        stages.append(item['stage_pre'])
        terminal = cmd['done'] or cmd['hold']
        if terminal:
            finished = ((not cmd['success'] and cmd['stage'] == 'EmptyComplete' and cmd['delivered'] == 0)
                        if empty else (cmd['success'] and cmd['stage'] == 'Complete'))
            if short:
                # A guarded stop is a recorded failure. Never accept it for
                # the ordinary dispatch or empty identification datasets.
                finished = (not cmd['success'] and not cmd['delivered'] and
                            cmd['stage'] in ('EmptyComplete', 'Fault'))
            if travel:
                finished = ((cmd['stage'] == 'Complete' and cmd['success'] and cmd['delivered'] == 1)
                            or (cmd['stage'] == 'EmptyComplete' and not cmd['success']
                                and not cmd['delivered'])
                            or (cmd['stage'] == 'Fault' and not cmd['success']
                                and cmd['delivered'] in (0, 1)))
            check(finished and cmd['done'] and cmd['hold']
                  and row['accepted'] == '0' and all(row[k+'_cmd'] == '' for k in ACT),
                  f'Incomplete or mislabelled terminal at {i}')
            continue
        if empty:
            check(cmd['stage'] == 'EmptyMotion' and not cmd['delivered'], f'Unexpected pickup at {i}')
        if short:
            check(cmd['stage'] in ('Prepare', 'ToBay') and not cmd['delivered'], f'Unexpected short leg at {i}')
        check(row['accepted'] == '1', f'Unacknowledged command at {i}')
        sent = [float(row[k+'_cmd']) for k in ACT]
        error = np.abs(np.array(sent) - [cmd[k] for k in ACT])
        check(np.all(error < 2e-6), f'ROS/Unity action mismatch at {i}')
        check(all(lo-1e-7 <= v <= hi+1e-7 for v, (lo, hi) in zip(sent, LIMITS)),
              f'Command out of range at {i}')
        peak = np.maximum(peak, error)
        actions.append(sent)
        events.append(item['stage_pre'] != cmd['stage'] or item['cycle_pre'] != cmd['cycle']
                      or cmd['waiting'] or bool(cmd.get('reason')))
    check(terminal and len(actions) >= SAMPLES, 'Missing terminal or short trace')
    return (np.array(data), np.array(actions), np.array(valid), np.array(stages),
            np.array(events), peak)


def windows(states, sent, valid, stages, events, *, direction=None):
    """Keep exact five-tick targets as well as the approximate 50 ms ramp."""
    idx = np.arange(0, len(sent)-SAMPLES+1, SAMPLES)
    ticks = idx[:, None] + np.arange(SAMPLES)
    exact = sent[ticks]
    previous = sent[idx-1].copy()
    previous[0] = [0., 0., states[0, OBS.index('lift')], states[0, OBS.index('curl')]]
    endpoint = exact[:, -1].copy()
    endpoint[:, 2:] -= previous[:, 2:]
    change = exact[:, -1] - previous
    mask = np.abs(change) <= DELTA * SAMPLES + 2e-6
    allowed = (valid[ticks].all(axis=1) & valid[idx+SAMPLES] & ~events[ticks].any(axis=1)
               & (stages[ticks] == stages[idx, None]).all(axis=1))
    mask &= allowed[:, None]
    # Invert a nominal five-step linear ramp by bounded least squares per
    # channel. This is an offline teacher fit, without a learned safety filter.
    tau = np.arange(1, SAMPLES+1)[None, :, None] / SAMPLES
    fit = ((exact - previous[:, None, :]) * tau).sum(axis=1) / (tau**2).sum()
    lo, hi = np.array(LIMITS).T
    fit = np.clip(fit, np.maximum(lo-previous, -DELTA*SAMPLES),
                  np.minimum(hi-previous, DELTA*SAMPLES))
    constrained = np.zeros(len(idx), dtype=bool)
    if direction is not None:
        check(len(direction) == len(states) and np.isin(direction, [-1, 0, 1]).all(),
              'Unknown direction permission')
        gear = np.asarray(direction)[idx]
        # Fitting a straight line to a deceleration followed by a stop may
        # cross zero despite every physical command having the right sign.
        # The constrained optimum is then zero. Actual reversals inside a
        # window cannot be represented by this ramp; mask their speed label.
        speed = exact[:, :, 0]
        violation = np.where(gear != 0, (speed*gear[:, None]).min(axis=1) < -1.e-6,
                             abs(speed).max(axis=1) > 1.e-6)
        mask[:, 0] &= ~violation & (previous[:, 0]*gear >= -1.e-6)
        end = previous[:, 0]+fit[:, 0]
        constrained = mask[:, 0] & ((end*gear < 0.) | ((gear == 0) & (abs(end) > 1.e-8)))
        fit[constrained, 0] = -previous[constrained, 0]
        mask[:, 0] &= abs(fit[:, 0]) <= DELTA[0]*SAMPLES+2.e-6
    ramp = previous[:, None, :] + tau * fit[:, None, :]
    # Stroke lead checks use the pre-command measurement at the same tick.
    actual = states[ticks][:, :, [OBS.index('lift'), OBS.index('curl')]]
    lead = np.maximum(abs(exact[:, :, 2:]-actual), abs(ramp[:, :, 2:]-actual))
    mask[:, 2:] &= (lead <= [.009, .014]).all(axis=1)
    target = fit.copy()
    target[:, :2] += previous[:, :2]
    result = dict(tick=idx, observation=states[idx], next_observation=states[idx+SAMPLES],
                  observation_fields=np.array(OBS), previous_command=previous,
                  control_fields=np.array(['speed_mps', 'rate_radps', 'delta_lift_m', 'delta_curl_m']),
                  target=target, endpoint_target=endpoint, mask=mask, sent_100hz=exact,
                  ramp_rmse=np.sqrt(np.mean((ramp-exact)**2, axis=1)),
                  ramp_max_error=np.max(np.abs(ramp-exact), axis=1))
    if direction is not None:
        result['stop_projection'] = constrained
    return result


def process(prefix, baseline=None):
    def file(suffix):
        return Path(str(prefix) + suffix)

    obs, exe = file('.obs.jsonl'), file('.exec.csv')
    with obs.open() as f, exe.open(newline='') as g:
        states, sent, valid, stages, events, peak = read_pairs(f, csv.DictReader(g))
    block = windows(states, sent, valid, stages, events)
    usable = block['mask'].all(axis=1)
    check(usable.any(), 'No usable four-dimensional windows')
    report = dict(channels=ACT, hz=100, accepted=len(sent), terminal_tick=len(sent),
                  teacher_vs_drive_max_abs=peak.tolist(), stages=sorted(set(stages.tolist())),
                  windows_20hz=len(usable), four_valid=int(usable.sum()),
                  valid_by_channel=block['mask'].sum(axis=0).tolist(),
                  tail_ticks=len(sent) % SAMPLES,
                  fit_rmse_usable=np.sqrt(np.mean(block['ramp_rmse'][usable]**2, axis=0)).tolist(),
                  max_ramp_error_usable=block['ramp_max_error'][usable].max(axis=0).tolist(),
                  target_min=sent.min(axis=0).tolist(), target_max=sent.max(axis=0).tolist(),
                  hashes={p.name: fingerprint(p) for p in (obs, exe)})
    if baseline is not None:
        # Compare *all* samples retained by the pre-existing independent logger.
        ref = Path(str(baseline)+'.csv')
        check(fingerprint(ref) == fingerprint(file('.csv')), 'Legacy audit CSV differs from baseline')
        check(fingerprint(str(baseline)+'.plan.json') == fingerprint(file('.plan.json')),
              'Dispatch plan differs from baseline')
        with ref.open(newline='') as f:
            audit = list(csv.DictReader(f))
        check(int(audit[-1]['tick']) == len(sent) and audit[-1]['stage'] == 'Complete',
              'Trace does not cover complete dispatch')
        for row in audit[:-1]:
            k = int(row['tick'])
            check(abs(float(row['cmd'])-sent[k, 0]) <= 5.1e-5 and
                  abs(float(row['rate'])-sent[k, 1]) <= 5.1e-5, f'Legacy command mismatch at {k}')
        report.update(legacy_audit_identical=True, legacy_rows=len(audit),
                      legacy_sha256=fingerprint(ref))
    np.savez_compressed(file('.demo.npz'), **block)
    report['hashes'][file('.demo.npz').name] = fingerprint(file('.demo.npz'))
    file('.quality.json').write_text(json.dumps(report, indent=2, allow_nan=False)+'\n')
    return report


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('prefix', type=Path)
    parser.add_argument('--baseline', type=Path, help='Require identical legacy audit and plan')
    args = parser.parse_args()
    print(json.dumps(process(args.prefix, args.baseline), indent=2))
