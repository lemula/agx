"""Account for the two incremental commands over a whole carry interval.

For each observation, sum each preceding 20 Hz proposal exactly once,
prorating a partly observed ramp. The remaining change in accepted target is
the combined effect of upper corrections and finite precision. It must not be
inferred by adding up deviations against the same ramp five times.
"""
import argparse
import csv
import json
from pathlib import Path

import numpy as np

from v3_collect import write
from v3_dataset import ACTION_SCALE
from v3_trace import check
from v3_travel_report import csv_rows, posture_trace, read
from v3_travel_run import digest


def attribution(ticks, action, measured, accepted):
    """All channels are in mm except the normalized network output."""
    check(len(ticks) and ticks[0] > 0 and ticks[0] % 5 == 0 and np.all(np.diff(ticks) == 1),
          'Expected one uninterrupted carry prefix')
    check(measured.shape == accepted.shape == (len(ticks), 2) and action.ndim == 2
          and action.shape[1] == 4 and len(action) > ticks[-1]//5,
          'Unaligned incremental signals')
    # Measurement k precedes action k. The last command contributing to
    # that measurement is k-1, never the remaining part of the current ramp.
    steps = action[ticks[:-1]//5, 2:].astype(float)*(1000.*ACTION_SCALE[2:]/5.)
    change = np.r_[np.zeros((1, 2)), steps]
    proposal = change.cumsum(0)
    distance = np.abs(change).cumsum(0)
    residual = accepted-accepted[0]-proposal
    tracking = measured-accepted
    check(np.allclose(accepted[0]+proposal+residual+tracking, measured, atol=1.e-9, rtol=0.),
          'Missing measured contribution')
    return proposal, distance, residual, tracking


def trial_rows(folder, name, r):
    check(r['spec']['mode'] == 'policy', 'Need four active channels')
    t, error, target, follow, _ = posture_trace(folder, name, r)
    with np.load(folder/f'{name}.shadow.npz', allow_pickle=False) as data:
        check(str(data['actor_sha256']) == r['actor_sha256'] and
              np.array_equal(data['tick'][t//5], t-t % 5), 'Unmatched shadow clock')
        u = data['action']
    net, total, residual, tracking = attribution(t, u, error, target)
    check(np.allclose(tracking, follow, rtol=0., atol=1.e-9), 'Wrong carry target')
    result = []
    for axis, label in enumerate(('lift', 'curl')):
        peak = int(np.argmax(abs(error[:, axis])))
        entry = float(target[0, axis])
        def fields(i):
            return dict(measured=float(error[i, axis]), net=float(net[i, axis]),
                        residual=float(residual[i, axis]), tracking=float(tracking[i, axis]),
                        target=float(target[i, axis]), variation=float(total[i, axis]))
        info = dict(axis=label, entry_target_mm=entry, peak_tick=int(t[peak]), last_tick=int(t[-1]),
                    observations=len(t), target_peak_mm=float(abs(target[:, axis]).max()),
                    max_abs_residual_mm=float(abs(residual[:, axis]).max()))
        for point, i in (('peak', peak), ('end', -1)):
            info.update({f'{point}_{k}_mm':v for k,v in fields(i).items()})
        result.append(info)
    return result


def deadband(average, split, curl, lift_cmd, curl_cmd, threshold=1.e-4):
    """Sensitivity to float rounding in the existing low-speed servo.

    Left and right strokes were logged as their float32 mean and difference.
    Enumerate adjacent float32 pairs consistent with both measurements. This
    is an estimate on accepted targets, not a measured zero-speed lock flag.
    """
    mean, gap, c, lift, target = [np.asarray(v, dtype=np.float32)
                                  for v in (average, split, curl, lift_cmd, curl_cmd)]
    def neighbors(a):
        return (np.nextafter(a, np.float32(-np.inf)), a, np.nextafter(a, np.float32(np.inf)))
    consistent = np.zeros_like(mean, dtype=bool)
    possible = np.zeros_like(consistent)
    certain = np.ones_like(consistent)
    curl_in = abs(16.*(target-c)) < threshold
    for left in neighbors(mean+.5*gap):
        for right in neighbors(mean-.5*gap):
            ok = ((left+right)*.5 == mean) & (left-right == gap)
            slow = ((abs(16.*(lift-.5*gap-left)) < threshold) &
                    (abs(16.*(lift+.5*gap-right)) < threshold) & curl_in)
            consistent |= ok
            possible |= ok & slow
            certain &= ~ok | slow
    check(consistent.all(), 'Unreconstructable paired lift positions')
    return certain, possible


def servo_summary(folder, key, r):
    with (folder/f'{key}.exec.csv').open() as f:
        data = list(csv.DictReader(f))
    t = np.arange(r['t0'], r['t1']+1)
    check(all(data[j]['accepted'] == '1' and int(data[j]['tick']) == j for j in t),
          'Discontinuous command interval')
    check(not any(r['drive']['range_stop_axis'][1:]), 'Stroke limit needs separate accounting')
    fields = ('lift', 'split', 'curl', 'lift_cmd', 'curl_cmd')
    signals = np.asarray([[data[j][field] for field in fields] for j in t], np.float32).T
    info = dict(steps=len(t), changed_outside=r['corrections']['changed_outside_lock'],
                upper_1pct_outside=r['corrections']['outside_lock_over_1pct'])
    for speed in (80, 100, 120):
        lo, hi = deadband(*signals, threshold=speed*1.e-6)
        info[f'min_{speed}'] = int(lo.sum())
        info[f'max_{speed}'] = int(hi.sum())
    return info


def summarize(rows):
    result = {}
    for label in ('lift', 'curl'):
        axes = [r for r in rows if r['axis'] == label]
        result[label] = dict(n=len(axes), max_target_mm=max(r['target_peak_mm'] for r in axes),
                             max_raw_mm=max(abs(r['end_net_mm']) for r in axes),
                             max_residual_mm=max(r['max_abs_residual_mm'] for r in axes),
                             max_measured_mm=max(abs(r['peak_measured_mm']) for r in axes),
                             max_final_mm=max(abs(r['end_measured_mm']) for r in axes),
                             variation_mm=sum(r['end_variation_mm'] for r in axes))
    return result


def datasets():
    yield from ('holdBefore', 'holdAfter', 'validation/policy', 'validation/extended',
                'validation/circuit', 'robustness/deterministic', 'robustness/noise',
                'replaySelected', 'reverse/freshRef', 'reverse/freshNew')
    for study, models in [('confirm', ('primary', 'candidate')),
                          ('refine', ('primary', 'parent', 'refined')),
                          ('pace', ('primary', 'fitted', 'trained'))]:
        for name in models:
            labels = ('route', 'loop', 'noise') if study == 'refine' else ('route', 'loop', 'noise', 'pose')
            for key in labels:
                yield f'{study}/test/{name}/{key}'
    for i in range(5):
        for j in range(6):
            yield f'refine/g{i:02}/p{j}/rollouts'
            yield f'shock/g{i:02}/p{j}/rollouts'
    for name in ('primary', 'candidate'):
        for group in ('empty', 'pose', 'haul', 'loop', 'noise'):
            yield f'shock/test/{name}/{group}'


def report(root, nominal, target):
    details, groups, servo = [], {}, []
    for folder in datasets():
        path = root/folder
        protocol = json.loads((path/'protocol.json').read_text())
        check(protocol['nominal_sha256'] == digest(nominal), 'Wrong empty model')
        _, suite = read(path, protocol['trials'], protocol['role'])
        for key, result in suite.items():
            parts = result.get('sections', {'travel': result})
            for section, r in parts.items():
                category = folder
                if folder in ('validation/policy', 'validation/circuit', 'robustness/noise'):
                    servo.append(dict(group=folder, trial=key, section=section,
                                      **servo_summary(path, key, r)))
                if len(parts) > 1 or section != 'travel':
                    category += '/'+section
                if folder.endswith(('extended', '/route')):
                    category += '/'+('pose' if key.startswith('pose') else 'long' if key.startswith('long')
                                    else 'loaded' if key.startswith('l') else 'short')
                for row in trial_rows(path, key, r):
                    details.append(dict(group=category, trial=key, actor=r['actor_sha256'], **row))
                    groups.setdefault(category, []).append(row)
    target.mkdir(exist_ok=False)
    write(target/'summary.json', {k:summarize(rows) for k,rows in groups.items()})
    csv_rows(target/'strokes.csv', details)
    csv_rows(target/'deadband.csv', servo)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('root', 'nominal', 'target'):
        parser.add_argument(name, type=Path)
    a = parser.parse_args()
    report(a.root, a.nominal, a.target)
