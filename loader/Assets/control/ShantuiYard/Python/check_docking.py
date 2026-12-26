"""Independent H03 alignment, native contact and repeated three-load checks."""
import argparse
import json
from pathlib import Path

import numpy as np

from check_avoidance import ROOT, evaluate, read
from check_haul import require


def physical(d):
    require(np.all(d['agx_active'] == 1) and np.all(d['moving'] == 1),
            'Missing native AGX obstacle')
    discrepancy = np.hypot(d['agx_x']-d['truth_x'], d['agx_y']-d['truth_y'])
    require(discrepancy.max() <= .001, 'AGX and lidar positions disagree')
    require(np.all(d['traffic_hits'] == 0), 'Vehicle contact with pallet')
    return round(float(discrepancy.max()), 6)


def impact(path):
    d = read(path)
    error = physical(d)
    require(d['tick'][0] == 0 and d['tick'][-1] >= 30 and np.ptp(d['agx_x']) > .1,
            'Incomplete moving obstacle impact test')
    require(d['probe_contacts'][0] == 0 and d['probe_contacts'][-1] > 0
            and d['probe_peak_n'][-1] > 0. and d['probe_vx'][0] < -1.9
            and d['probe_vx'][-1] > -1.8, 'No independent physical response')
    return dict(trace=path.name, contact_samples=int(d['probe_contacts'][-1]),
                peak_normal_n=float(d['probe_peak_n'][-1]), initial_vx=float(d['probe_vx'][0]),
                final_vx=float(d['probe_vx'][-1]), max_position_difference_m=error)


def docking(path, *, rolling=False):
    # Include weighing, localization, clearance and rejoining checks.
    report, _ = evaluate(path, rolling=rolling)
    d = read(path)
    error = physical(d)
    require(np.all(d['probe_contacts'] == 0) and np.all(d['probe_vx'] == 0),
            'Impact test cannot be counted as a haul')
    require(np.ptp(d['sensor_seed']) == 0, 'Sensor seed changed mid-run')
    report.update(trace=path.name, sensor_seed=int(d['sensor_seed'][0]),
                  max_position_difference_m=error, pallet_contacts=0)
    for c in report['cycles']:
        cycle = d['cycle'] == c['cycle']
        lift, begin, tip = (np.flatnonzero(cycle & (d['stage'] == s))[0]
                            for s in ('Raise', 'Dock', 'Tip'))
        dock = slice(begin, tip+1)
        peak_yaw = np.max(np.abs(d['yaw'][dock]))
        peak_lateral = np.max(np.abs(d['y'][dock]+7.8))
        require(peak_yaw < .09 and peak_lateral < .18 and np.max(np.abs(d['gamma'][dock])) < .07,
                'H03 corridor limit exceeded')
        require(d['solves'][tip]-d['solves'][begin] >= 30, 'Missing precision LPV solves')
        rest = (d['tick'] >= d['tick'][lift]-25) & (d['tick'] <= d['tick'][lift])
        drift = np.hypot(np.ptp(d['x'][rest]), np.ptp(d['y'][rest]))
        turn = np.ptp(d['yaw'][rest])
        if rolling:
            require(d['speed'][lift] > .08 and d['lift'][lift] >= .255
                    and min(d['heel_y'][lift], d['lip_y'][lift]) >= 1.85,
                    'Invalid moving H03 entry')
        else:
            require(abs(d['speed'][lift]) < .025 and drift < .005 and turn < .002,
                    'True motion at lift onset')
        c['alignment'] = dict(lift_speed_mps=float(d['speed'][lift]),
                              lift_yaw_rad=float(d['yaw'][lift]),
                              pre_lift_motion_m=round(float(drift), 6),
                              pre_lift_turn_rad=round(float(turn), 6),
                              dock_peak_yaw_rad=float(peak_yaw),
                              dock_peak_lateral_m=round(float(peak_lateral), 5))
    return report


def braked_contact(prefix):
    """The fixture moves towards the stopped bucket only after the stop test."""
    stop = read(prefix.with_suffix('.csv'))
    brake = read(prefix.with_name(prefix.name+'_braking.csv'))
    contact = read(prefix.with_name(prefix.name+'_contact.csv'))
    require(stop['stage'][-1] == 'Fault' and stop['clearance_m'][-1] <= 0.
            and stop['speed'][-1] > .1 and stop['cmd'][-1] == 0.
            and np.all(stop['agx_active'] == 1) and np.all(stop['traffic_hits'] == 0),
            'Unexpected near-field stop')
    require(np.array_equal(brake['tick'], stop['tick'][-1]+np.arange(1,131))
            and brake['gap_z_m'].min() > .2 and np.abs(brake['speed_mps'][-40:]).max() < .025
            and abs(brake['pallet_x'][-1]) < .01, 'Braking failed before contact test')
    require(len(contact['step']) > 1 and np.all(np.diff(contact['pallet_z']) < 0)
            and np.all(contact['traffic_hits'][:-1] == 0) and contact['traffic_hits'][-1] > 0
            and contact['peak_normal_n'][-1] > 0, 'No force on stationary vehicle')
    return dict(trace_prefix=prefix.name, brake_s=float(stop['tick'][-1]/100),
                initial_speed_mps=float(stop['speed'][-1]),
                braking_gap_m=float(brake['gap_z_m'].min()),
                stopped_speed_mps=float(brake['speed_mps'][-1]),
                contact_step=int(contact['step'][-1]), hits=int(contact['traffic_hits'][-1]),
                peak_normal_n=float(contact['peak_normal_n'][-1]))


def batch(paths, probe, contact, *, rolling=False):
    runs = [docking(p, rolling=rolling) for p in paths]
    require(len(runs) >= 2 and len({r['sensor_seed'] for r in runs}) == len(runs),
            'Use at least two different lidar seeds')
    cycles = [c for r in runs for c in r['cycles']]
    return dict(passed=True, trials=len(runs), loads=len(cycles), probe=impact(probe),
                separate_vehicle_test=braked_contact(contact),
                detours=sum(c['outbound']['detour'] for c in cycles),
                received_kg=round(sum(c['scale_gain_kg'] for c in cycles), 2),
                min_gap_m=min(r['avoidance']['min_sampled_gap_m'] for r in runs),
                peak_dock_yaw_rad=max(c['alignment']['dock_peak_yaw_rad'] for c in cycles),
                peak_tip_yaw_deg=max(abs(c['tip_yaw_deg']) for c in cycles),
                peak_tip_lateral_m=max(c['tip_lateral_m'] for c in cycles),
                runs=runs)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('traces', type=Path, nargs='*',
                        default=sorted((ROOT/'Reports').glob('docking_run*.csv')))
    parser.add_argument('--probe', type=Path, default=ROOT/'Reports'/'docking_probe.csv')
    parser.add_argument('--contact', type=Path, default=ROOT/'Reports'/'docking_stop')
    parser.add_argument('--output', type=Path)
    parser.add_argument('--rolling', action='store_true', help='Check moving station handoffs')
    args = parser.parse_args()
    result = json.dumps(batch(args.traces, args.probe, args.contact, rolling=args.rolling), indent=2, allow_nan=False)
    if args.output:
        args.output.write_text(result+'\n', encoding='utf-8')
    print(result)
