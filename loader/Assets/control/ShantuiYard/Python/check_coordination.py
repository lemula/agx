"""Audit measured simultaneous motion, in addition to the indoor haul checks."""
import argparse
import json
from pathlib import Path

import numpy as np

from check_avoidance import ROOT, read
from check_docking import docking
from check_haul import require


REPORTS = ROOT/'Reports'
# Name, boundaries, required directions of travel and stroke, minimum overlap (s).
WINDOWS = (
    ('extract', 'Breakout', 'Weigh', -1, 1, .70),
    ('approach', 'Raise', 'Tip', 1, 1, 1.0),
    ('withdraw', 'RollBack', 'Verify', -1, -1, 2.0),
)


def first(data, cycle, stage):
    idx = np.flatnonzero((data['cycle'] == cycle) & (data['stage'] == stage))
    require(len(idx) > 0, f'Cycle {cycle} missing {stage}')
    return idx[0]


def segment(data, cycle, start, stop, travel_sign, lift_sign):
    """Use signed measurements at both ends, including irregular transition samples."""
    i, j = first(data, cycle, start), first(data, cycle, stop)
    require(j > i and not np.any(data['stage'][i:j] == 'Fault'), 'Invalid interval')
    speed, lift, tick, heel = (data[k][i:j+1] for k in ('speed', 'lift', 'tick', 'heel_y'))
    dt = np.diff(tick)*.01
    require(np.isfinite([speed, lift, tick, heel]).all() and dt.min() > 0 and dt.max() <= .05,
            'Invalid sampling')
    velocity = travel_sign*(speed[:-1]+speed[1:])*.5
    extension = lift_sign*np.diff(lift)
    mask = (velocity > .08) & (extension/dt > .01)
    metrics = dict(duration_s=round(float(dt.sum()), 2),
                   simultaneous_s=round(float(dt[mask].sum()), 2),
                   travel_m=round(float((velocity*dt)[mask].sum()), 4),
                   stroke_mm=round(float(extension[mask].sum()*1000), 2),
                   heel_change_m=round(float(np.diff(heel)[mask].sum()), 4))
    return metrics, mask, (tick-tick[0])*.01, speed, lift


def motion(data, cycle, enforce):
    result = {}
    for name, a, b, direction, lift, threshold in WINDOWS:
        metrics = segment(data, cycle, a, b, direction, lift)[0]
        if enforce:
            require(metrics['simultaneous_s'] >= threshold and lift*metrics['heel_change_m'] > .05,
                    f'Cycle {cycle} lacks concurrent {name} motion')
        result[name] = metrics
    return result


def clearance(data, cycle, *, rolling=False):
    mask = data['cycle'] == cycle
    for phase in ('Weigh', 'Verify'):
        tail = np.flatnonzero(mask & (data['stage'] == phase))[-20:]
        require(len(tail) == 20 and np.all(np.abs(data['speed'][tail]) < .025)
                and np.all(np.abs(data['lift'][tail]-.070) < .002)
                and np.all(np.abs(data['curl'][tail]-.095) < .002),
                'Unstable weighing posture in '+phase)
    raised = mask & np.isin(data['stage'], ('Dock', 'Tip', 'RollBack', 'BackClear'))
    low = np.minimum(data['heel_y'], data['lip_y'])
    reserve = float(low[raised].min()-1.45)
    require(reserve >= .30 and data['lift'][raised].min() >= .24, 'H03 clearance')
    require(np.abs(data['speed'][mask & (data['stage'] == 'Tip')]).max() <= .04,
            'Moving while tipping')
    lower = mask & (data['stage'] == 'LowerClear')
    front = np.maximum(data['x'][lower]+5.36, data['lip_x'][lower])
    corner = front+.24+1.20*np.abs(np.sin(data['yaw'][lower]+data['gamma'][lower]))
    require(lower.any() and np.all(corner <= 12.72) and np.all(data['x'][lower] <= 7.12)
            and np.all(data['curl'][lower] >= .09), 'Lowering before clearing the rim')
    if rolling:
        require(np.all(data['speed'][lower] < .025), 'Forward motion during withdrawal')
    else:
        require(np.all(np.abs(data['speed'][lower]) < .025), 'Lowering outside safe stop')
    return round(reserve, 4)


def batch(paths, *, rolling=False):
    runs = []
    for path in paths:
        report = docking(path, rolling=rolling)
        data = read(path)
        for c in report['cycles']:
            n = c['cycle']
            c['motion'] = motion(data, n, True)
            c['raised_min_margin_m'] = clearance(data, n, rolling=rolling)
        runs.append(report)
    seeds = {r['sensor_seed'] for r in runs}
    require(len(seeds) == len(runs) and len(runs) > 0, 'Expected distinct sensor seeds')
    cycles = [c for r in runs for c in r['cycles']]
    means = {name: round(float(np.mean([c['motion'][name]['simultaneous_s'] for c in cycles])), 3)
             for name, *_ in WINDOWS}
    return dict(passed=True, trials=len(runs), loads=len(cycles), mean_simultaneous_s=means,
                received_kg=round(sum(c['scale_gain_kg'] for c in cycles), 2),
                min_raised_margin_m=min(c['raised_min_margin_m'] for c in cycles),
                min_pallet_gap_m=min(r['avoidance']['min_sampled_gap_m'] for r in runs),
                runs=runs)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('traces', type=Path, nargs='*',
                        default=sorted(REPORTS.glob('coordination_run*.csv')))
    parser.add_argument('--output', type=Path)
    parser.add_argument('--rolling', action='store_true', help='Check moving station handoffs')
    args = parser.parse_args()
    result = json.dumps(batch(args.traces, rolling=args.rolling), indent=2, allow_nan=False)
    if args.output:
        args.output.write_text(result+'\n', encoding='utf-8')
    print(result)
