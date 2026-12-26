"""Independent four-load audit of an indoor dispatch CSV against its approved plan."""
import argparse
import csv
from itertools import groupby
import json
from math import cos, degrees, hypot, isfinite, remainder, sin, tau
from pathlib import Path
from statistics import fmean
import sys

from check_haul import require
from check_indoor import TRAVEL, rms, stream

# The plan contract has no ROS runtime, Unity, inference or model dependencies.
sys.path.insert(0, str(Path(__file__).resolve().parents[1]/'ROS2/src/shantui_agent'))
from shantui_agent import load_plan
sys.path.pop(0)

TEXT = {'stage', 'source', 'receiver'}
HOPPERS = ('H03', 'H04')
PHASES = ('Lower Scan Approach Probe Cut Fill Breakout Reverse Weigh Seal ExitBay '
          'EnterDock Raise Dock Tip RollBack BackClear LowerClear Verify').split()


def read_trace(path):
    with Path(path).open(encoding='utf-8-sig', newline='') as data:
        reader = csv.DictReader(data)
        fields = reader.fieldnames or []
        require(len(fields) == len(set(fields)) and TEXT.issubset(fields), 'Invalid dispatch header')
        rows = [{k: v if k in TEXT else float(v) for k, v in r.items()} for r in reader]
    require(rows and rows[0]['tick'] == 0, 'Missing initial frame')
    require(all(isfinite(v) for r in rows for k, v in r.items() if k not in TEXT),
            'Non-finite CSV data')
    require(all(r['tick'].is_integer() for r in rows) and
            all(0 < b['tick']-a['tick'] <= 5 for a, b in zip(rows, rows[1:])),
            'Missing, repeated or unordered frames')
    return rows


def lateral_errors(rows):
    # Independent rear-axle cross-track check from Unity truth and the logged reference.
    return [(r['y']-r['ref_y'])*cos(r['yaw']) - (r['x']-r['ref_x'])*sin(r['yaw'])
            for r in rows if r['stage'] in TRAVEL]


def fresh(row, tag):
    return row['marker'] == tag and row['tick'] == row['image_tick'] == row['cloud_tick']


def weighing(part):
    # Only use the last second of stationary measurements (100 Hz decimated up to 5:1).
    end = part[-1]['tick']
    window = [r for r in part if r['tick'] > end-100]
    require(window[0]['tick'] <= end-95 and len(window) >= 20, 'Missing weighing samples')
    require(all(abs(r['speed']) < .025 and abs(r['lift']-.070) < .002 and
                abs(r['curl']-.095) < .002 and r['carried_kg'] >= 0 for r in window),
            'Unstable weighing or missing independent carried mass')
    return window


def audit_cycle(rows, number, step):
    source, hopper = step['source'], step['hopper']
    expected = (['Start'] if number > 1 else []) + PHASES
    expected += ['ExitDock', 'EnterBay'] if number < 4 else ['Complete']
    groups = [(s, list(g)) for s, g in groupby(rows, key=lambda r: r['stage'])]
    require([s for s, _ in groups] == expected, 'Missing or out-of-order stages')
    part = dict(groups)
    # Start increments cycle before Unity changes the active receiver. The two
    # dedicated scale channels remain valid, including the handoff sample.
    active = rows[1:] if number > 1 else rows
    require(all(r['source'] == source and r['receiver'] == hopper for r in active),
            'Station channel disagrees with plan')
    require(all(r['delivered'] == number-1 + int(r['stage'] in ('ExitDock','EnterBay','Complete'))
                for r in rows), 'Incorrect delivery counter')

    entry, scan = rows[0], part['Approach'][0]
    lane = step['lane_x']
    require(abs(entry['x']-lane) <= .20 and abs(entry['y']-step['scan_y']) <= .30 and
            abs(entry['yaw']-step['scan_yaw']) <= .07 and entry['bucket_kg'] < 10,
            'Entry pose or empty bucket check failed')
    require(fresh(scan, int(source[1:])) and .4 <= scan['toe_m'] <= 5.8,
            'Missing synchronized material tag or pile profile')
    require(all(abs(r['x']-lane) <= .20 for stage in ('Scan','Probe','Cut','Fill')
                for r in part[stage]), 'Off the assigned loading lane')

    for stage in TRAVEL[:4 if number < 4 else 2]:
        leg = part[stage]
        require(leg[-1]['solves']-leg[0]['solves'] > 1, f'Missing LPV-MPC solves in {stage}')
        if stage in ('ExitBay','ExitDock'):
            require(abs(leg[-1]['speed']) < .025, f'Unstable reversal in {stage}')
    cross_track = rms(lateral_errors(rows))
    require(cross_track <= .15, 'Transit lateral RMSE exceeds 15 cm')

    gate = part['Raise'][0]
    require(abs(gate['x']-step['dock_x']) <= .10 and abs(gate['y']-step['dock_y']) <= .20,
            'Departure from planned docking gate')
    approach = part['Raise'] + part['Dock'][:1]
    dock = next((r for r in approach if fresh(r, 10+int(hopper[1:])) and
                 abs(r['face_m']-5.8) <= .22 and abs(r['center_m']) <= .20), None)
    require(dock is not None, 'Missing synchronized hopper tag or approach geometry')
    tip = part['Tip'][0]
    require(all(abs(r['speed']) <= .04 and abs(r['x']-8.70) <= .10 and
                abs(r['y']-step['dock_y']) <= .10 and
                abs(degrees(r['yaw']-step['dock_yaw'])) <= 3. for r in part['Tip']),
            'Unstable or misaligned tipping')
    require(min(r['curl'] for r in part['Tip']) <= -.13 and
            all(abs(r['lip_z']-step['hopper_y']) < 2.1 and
                abs(r['lip_x']-step['hopper_x']) < 1.6 for r in part['Tip']),
            'Incomplete tip or cutting edge outside hopper')
    margin = min(min(r['heel_y'], r['lip_y']) - 1.45
                 for s in ('Dock','Tip','RollBack','BackClear') for r in part[s]
                 if r['lip_x'] >= 12.8)
    require(margin >= .20, 'Insufficient hopper rim clearance')

    weight, check = weighing(part['Weigh']), weighing(part['Verify'])
    payload = fmean(r['carried_kg'] for r in weight)
    residual = max(fmean(r[k] for r in check) for k in ('carried_kg', 'bucket_kg'))
    require(payload >= 600 and min(r['bucket_kg'] for r in weight) >= 600, 'Underfilled bucket')
    require(residual <= .05*payload, 'Excess residual payload')
    scale, inside = hopper.lower()+'_kg', hopper.lower()+'_inside'
    measured = [r[scale] for r in check]
    gain = fmean(measured)-tip[scale]
    particles = fmean(r[inside] for r in check)-tip[inside]
    # A loose grain may fall into the *correct* receiver as the teeth pass
    # its rim. Report it separately, never credit it as a verified tip.
    early = tip[inside]-entry[inside]
    require(0. <= early <= .01*payload and
            all(abs(r[inside]-entry[inside]) < 1. for r in rows
                if r['tick'] < part['Dock'][0]['tick']),
            'Material arrived before docking or excessive pre-tip loss')
    require(abs(early-(tip[scale]-entry[scale])) < 25., 'Pre-tip scale mismatch')
    require(max(measured)-min(measured) < 25, 'Unsteady target scale')
    require(min(gain, particles) >= .90*payload and max(gain, particles) <= 1.03*payload,
            'Receipt outside 90–103% of independently measured payload')
    require(abs(gain-particles) < max(25., .05*gain), 'Scale and particle discrepancy')
    other = 'h04' if hopper == 'H03' else 'h03'
    # Catch transient cross-delivery even if the final weight happens to be correct.
    wrong = max(abs(r[other+'_inside']-entry[other+'_inside']) for r in rows)
    require(wrong < 1. and abs(check[-1][other+'_kg']-tip[other+'_kg']) < 25.,
            'Material appeared in the wrong hopper')
    return dict(source_image_tick=int(scan['tick']), receiver_image_tick=int(dock['tick']),
                toe_m=scan['toe_m'], measured_toe_xz=[scan['toe_x'],scan['toe_y']],
                pre_tip_particles_kg=round(early, 3), dock_face_m=dock['face_m'], tip_s=tip['tick']/100,
                tip_lateral_m=round(abs(tip['y']-step['dock_y']), 4),
                tip_yaw_deg=round(degrees(tip['yaw']), 3), rim_margin_m=round(margin, 3),
                truth_lateral_rmse_m=cross_track, carried_kg=round(payload, 2),
                scale_gain_kg=round(gain, 2), particles_gain_kg=round(particles, 2),
                receipt_percent=round(100*gain/payload, 2), residual_kg=round(residual, 2),
                other_hopper_peak_change_kg=round(wrong, 3))


def audit(trace, plan):
    approved = load_plan(plan)
    rows = read_trace(trace)
    end = rows[-1]
    result = dict(passed=False, instruction=approved['instruction'], version=approved['version'],
                  duration_s=end['tick']/100, final_stage=end['stage'], cycles=[], hoppers={})
    errors = []
    for n, step in enumerate(approved['steps'], 1):
        cycle = [r for r in rows if r['cycle'] == n]
        report = dict(cycle=n, source=step['source'], hopper=step['hopper'],
                      material=step['material'], lane_x=step['lane_x'], passed=False)
        try:
            report.update(audit_cycle(cycle, n, step))
            report['passed'] = True
        except ValueError as exc:
            report['error'] = str(exc)
            errors.append(f'Cycle {n}: {exc}')
        result['cycles'].append(report)
    for h in HOPPERS:
        key = h.lower()
        kg, inside = end[key+'_kg'], end[key+'_inside']
        target = [c for c in result['cycles'] if c['hopper'] == h and c['passed']]
        total = sum(c['scale_gain_kg'] for c in target)
        grains = sum(c['particles_gain_kg'] for c in target)
        early = sum(c['pre_tip_particles_kg'] for c in target)
        result['hoppers'][h] = dict(accepted_loads=len(target), final_scale_kg=kg,
                                    final_particles_kg=inside, pre_tip_particles_kg=round(early, 3),
                                    stable_gain_kg=round(total, 2))
        if len(target) == 2 and (abs(kg-total-early) >= 25. or abs(inside-grains-early) >= 1.):
            errors.append(f'{h}: final inventory disagrees with accepted deliveries')
    try:
        require([k for k, _ in groupby(r['cycle'] for r in rows)] == [1,2,3,4] and
                end['stage'] == 'Complete' and end['delivered'] == 4, 'Incomplete dispatch')
        require(all(r['hits'] == r['traffic_hits'] == 0 and r['clearance_m'] > 0 and
                    abs(r['split']) < .005 and abs(r['gamma']) <= .415 for r in rows),
                'Contact, obstacle clearance, lift mismatch or steering violation')
        require(abs(end['speed']) < .025 and abs(end['x']-6.45) < .10 and
                abs(end['lift']-.070) < .002 and abs(end['curl']-.095) < .002, 'Not parked')
        result['sensors'] = {s: stream(rows, s+'_tick', limit) for s, limit in
                             [('scan', 15), ('cloud', 15), ('image', 55)]}
        pos = [hypot(r['est_x']-r['x'], r['est_y']-r['y']) for r in rows]
        yaw = [abs(degrees(remainder(r['est_yaw']-r['yaw'], tau))) for r in rows]
        result.update(position_rmse_m=rms(pos), peak_yaw_error_deg=round(max(yaw), 5),
                      truth_lateral_rmse_m=rms(lateral_errors(rows)), lpv_solves=int(end['solves']))
        require(rms(pos) <= .05 and max(pos) <= .15 and max(yaw) <= 2., 'Localization error')
    except ValueError as exc:
        errors.append(str(exc))
    result['passed'] = not errors
    if errors:
        result['errors'] = errors
    return result


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('trace', type=Path)
    parser.add_argument('plan', type=Path)
    parser.add_argument('--output', type=Path)
    args = parser.parse_args()
    try:
        report = audit(args.trace, args.plan)
    except (OSError, KeyError, TypeError, ValueError, csv.Error) as exc:
        report = dict(passed=False, errors=[str(exc)])
    text = json.dumps(report, indent=2, ensure_ascii=False, allow_nan=False)
    if args.output:
        args.output.write_text(text+'\n', encoding='utf-8')
    print(text)
    raise SystemExit(0 if report['passed'] else 1)
