"""Audit a whole dispatch against the approved plan, including access and parking."""
import argparse
from collections import Counter, deque
import csv
from itertools import groupby
import json
from math import atan, cos, degrees, hypot, isfinite, pi, remainder, sin, tan, tau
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
TRANSIT = ('ToBay', 'ReturnPark')
# Surveyed rear-axle target, checked independently of the controller's CSV.
PARK = (-10., -12.8, 0.)
ROUTE_FIELDS = ('start_x','start_y','start_yaw','park_x','park_y','park_yaw')
FACE_FIELDS = ('entry_x','entry_y','entry_yaw','entry_curl','face_slope','face_tick')
ADAPTIVE_FIELDS = set(FACE_FIELDS) | {'capacity_stop', 'requested'}
HOME = ('ReturnPark', 'Parking', 'Complete', 'Full')
BAY_CENTER = {'S01': -12.3, 'S02': 0.}
RESERVE_LIMIT_KG, MIN_FREE_M = 4500.-1350., .26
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
            for r in rows if r['stage'] in TRAVEL + TRANSIT]


def pose(row):
    return row['x'], row['y'], row['yaw']


def error(row, target):
    return (hypot(row['x']-target[0], row['y']-target[1]),
            abs(remainder(row['yaw']-target[2], tau)))


def distance(rows):
    return sum(hypot(b['x']-a['x'], b['y']-a['y']) for a, b in zip(rows, rows[1:]))


def audit_transit(rows, first, *, prefilled=False, transit_evidence=None):
    require(set(ROUTE_FIELDS).issubset(rows[0]), 'Missing start and parking metadata')
    route = tuple(rows[0][k] for k in ROUTE_FIELDS)
    require(all(tuple(r[k] for k in ROUTE_FIELDS) == route for r in rows),
            'Start or parking target changed in flight')
    require(all(abs(x-y) <= 1.e-4 for x, y in zip(PARK, route[3:])), 'Unknown parking target')
    start = route[:3]
    offset, heading = error(rows[0], start)
    require(offset <= .05 and heading <= .03 and abs(rows[0]['speed']) < .025,
            'Initial rear axle disagrees with the requested pose')
    # A valid sensor stream alone does not rule out a teleport. Check elapsed
    # time across every adjacent pair, including material and direction changes.
    for a, b in zip(rows, rows[1:]):
        dt = .01*(b['tick']-a['tick'])
        dx, dyaw = error(b, pose(a))
        require(dx <= 2.2*dt and dyaw <= .70*dt, 'Discontinuous chassis pose')
    bay = first['lane_x'], first['scan_y'], first['scan_yaw']
    entry = next((r for r in rows if r['stage']=='Start'), None)
    require(prefilled or entry is not None, 'Missing first bay arrival')
    before = [r for r in rows if r['tick'] <= entry['tick']] if entry else []
    inbound = [r for r in before if r['stage']=='ToBay']
    home = [r for r in rows if r['stage']=='ReturnPark']
    initial_gap, initial_yaw = error(rows[0], bay)
    if not inbound and entry:
        require(initial_gap <= .20 and initial_yaw <= .07, 'Skipped first bay access')
    for leg in (inbound, home):
        if leg:
            require(rms(lateral_errors(leg)) <= .15,
                    f"{leg[0]['stage']}: transit lateral RMSE exceeds 15 cm")
            stage = leg[0]['stage']
            if transit_evidence is None:
                require(leg[-1]['solves'] > leg[0]['solves'] or distance(leg) < .10,
                        f"{stage}: missing LPV-MPC solves")
            else:
                require(not prefilled and stage in TRANSIT and len({r['solves'] for r in leg}) == 1
                        and transit_evidence(stage, leg), f'Invalid policy evidence in {stage}')
    require((home and (prefilled or distance(home) > 1.)) or
            (not entry and error(rows[0], PARK)[0] <= .15), 'Missing drive to parking')
    end = rows[-1]
    stop = [r for r in rows if r['stage'] == 'Parking']
    parked = [r for r in stop + [end] if r['tick'] >= end['tick']-50]
    require(stop and end['tick']-stop[0]['tick'] >= 50 and len(parked) >= 10 and all(
            abs(r['speed']) < .025 and error(r, PARK)[0] <= .15 and error(r, PARK)[1] <= .065
            and abs(r['lift']-.070) < .002 and abs(r['curl']-.095) < .002 for r in parked),
            'Unstable parking, wrong position, heading or bucket posture')
    require(all(error(r, pose(end))[0] < .01 and error(r, pose(end))[1] < .005 for r in parked),
            'Chassis drift during parking')
    pos, yaw = error(end, PARK)
    return dict(start_xzyaw=list(start), actual_start_xzyaw=pose(rows[0]),
                bay_arrival_s=entry['tick']/100 if entry else None, entry_distance_m=round(distance(before), 3),
                return_distance_m=round(distance(home), 3), total_distance_m=round(distance(rows), 3),
                park_target_xzyaw=list(PARK), parked_xzyaw=pose(end),
                parked_speed_mps=end['speed'], park_error_m=round(pos, 5),
                park_error_deg=round(degrees(yaw), 4), final_hold_s=(end['tick']-stop[0]['tick'])/100)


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


def audit_stop(rows, steps):
    """Verify a deliberate capacity cancellation independently of the success flag."""
    end = rows[-1]
    fields = ADAPTIVE_FIELDS.intersection(end)
    if not fields:
        require(end['stage'] != 'Full', 'Missing capacity evidence')
        return None
    require(fields == ADAPTIVE_FIELDS, 'Incomplete adaptive dispatch telemetry')
    require(all(r['requested'] == len(steps) for r in rows), 'Requested count changed')
    if end['stage'] != 'Full':
        require(not any(r['capacity_stop'] for r in rows), 'Unexpected capacity stop latch')
        return None
    n = int(end['delivered'])
    require(0 <= n < len(steps) and end['delivered'] == n, 'Invalid full-stop count')
    index = next((i for i, r in enumerate(rows) if r['capacity_stop']), None)
    require(index is not None and all(r['capacity_stop'] == 1 for r in rows[index:]),
            'Missing or interrupted capacity stop latch')
    trigger = rows[index]
    cycle = int(trigger['cycle'])
    require(trigger['cycle'] == cycle and 1 <= cycle <= len(steps) and cycle in (n,n+1),
            'Invalid capacity stop cycle')
    receiver = steps[cycle-1]['hopper']
    require(trigger['receiver'] == receiver, 'Wrong active receiver at capacity stop')
    free = trigger['depth_m']
    if 'capacity_id' in trigger:
        code = trigger['capacity_id']
        require(code in (3,4) and all(r['capacity_id'] == code for r in rows[index:]),
                'Missing or changed capacity receiver')
        target = f'H0{int(code)}'
        if target != receiver:
            require(index > 0 and rows[index-1]['stage'] == 'Review' and n == cycle
                    and any(s['hopper'] == target for s in steps[n:]),
                    'Stop for an unrelated receiver')
            receiver, free = target, None  # Only the current depth camera is active.
    kg = trigger[receiver.lower()+'_kg']
    require(-25. <= kg <= 4500. and (free is None or free >= 0.) and
            (kg > RESERVE_LIMIT_KG or (free is not None and free < MIN_FREE_M)),
            'No capacity evidence at return')
    if cycle == n:
        require(trigger['stage'] == 'ReturnPark', 'Late or premature capacity return')
    else:
        # The receiver may already be full at startup, or when the driver
        # switches to the other scale after a material change.
        empty = [r for r in rows if r['cycle'] == cycle]
        stages = [s for s,_ in groupby(r['stage'] for r in empty)]
        if 'Start' in stages:
            inbound = ['Prepare'] + (['ToBay'] if 'ToBay' in stages else []) if not n else []
            expected = inbound + ['Start','Prepare','ReturnPark','Parking','Full']
            after = next(i for i,r in enumerate(empty) if r['stage']=='Start') + 1
            require(after < len(empty) and trigger is empty[after],
                    'Capacity stop missing on receiver handoff')
        else:
            expected = ['Prepare'] + (['ReturnPark'] if 'ReturnPark' in stages else []) + ['Parking','Full']
            require(not n and trigger['stage'] in ('ReturnPark','Parking'),
                    'Invalid startup capacity stop')
        require(stages == expected and
                all(r['delivered'] == n and r['bucket_kg'] < 10 for r in empty),
                'Unexpected work with a prefilled receiver')
    return dict(cycle=cycle, receiver=receiver, trigger_s=trigger['tick']/100, scale_kg=kg, free_m=free,
                mass_limit_kg=RESERVE_LIMIT_KG, min_free_m=MIN_FREE_M)


def audit_bite(part, source):
    """Compare the fresh lidar target with the AGX cutting edge at the toe plane."""
    scan = part['Approach'][0]
    target = tuple(scan[k] for k in FACE_FIELDS)
    x, y, yaw, curl, slope, tick = target
    require(tick == scan['cloud_tick'] == scan['tick'], 'Stale pile profile')
    require(abs(x-BAY_CENTER[source]) <= 2.60 and abs(y-scan['toe_y']) <= .10
            and abs(y-scan['lip_z']-scan['toe_m']) <= .10 and abs(yaw-pi/2) <= .04
            and -.05 <= curl <= -.02 and .24 <= slope <= 1.12, 'Implausible entry target')
    gate = x+(y-scan['y'])*tan(yaw-pi/2)
    require(abs(gate-scan['x']) <= .20, 'Entry line does not pass through the survey gate')
    cut = part['Approach'] + part['Probe'] + part['Cut'] + part['Fill']
    require(all(tuple(r[k] for k in FACE_FIELDS) == target for r in cut),
            'Entry target changed during the cut')
    # Project the actual lip onto the planned entry axis. Nearest plane crossing
    # avoids treating the force-triggered Cut transition as the sensed toe.
    def along(r):
        return (r['lip_x']-x)*cos(yaw) + (r['lip_z']-y)*sin(yaw)
    def lateral(r):
        return (r['lip_z']-y)*cos(yaw) - (r['lip_x']-x)*sin(yaw)
    actual = min(part['Probe'] + part['Cut'], key=lambda r: abs(along(r)))
    heading = actual['yaw'] + actual['gamma']
    require(abs(along(actual)) <= .12 and abs(lateral(actual)) <= .20 and
            abs(remainder(heading-yaw, tau)) <= .07 and abs(actual['curl']-curl) <= .003,
            'Cutting edge missed the assigned entry pose')
    require(all(abs(lateral(r)) <= .25 for r in part['Cut']+part['Fill']),
            'Cut deviated from the entry line')
    return dict(cloud_tick=int(tick), gate_x=round(gate, 4),
                slope=slope, slope_deg=round(degrees(atan(slope)), 3),
                target_xz=[x,y], target_yaw_deg=round(degrees(yaw), 4), target_curl_m=curl,
                lip_xz=[actual['lip_x'],actual['lip_z']], actual_yaw_deg=round(degrees(heading), 4),
                actual_curl_m=actual['curl'], lateral_error_m=round(abs(lateral(actual)), 4),
                yaw_error_deg=round(abs(degrees(remainder(heading-yaw, tau))), 4),
                curl_error_mm=round(1000*abs(actual['curl']-curl), 3))


def audit_review(rows):
    """The vehicle must remain stopped in its empty carry pose during deliberation."""
    start = pose(rows[0])
    require(all(r['cmd'] == r['rate'] == 0. and abs(r['speed']) < .025
                and abs(r['lift']-.070) < .002 and abs(r['curl']-.095) < .002
                and error(r, start)[0] < .01 and error(r, start)[1] < .005
                for r in rows), 'Motion or unsafe posture during Review')


def audit_cycle(rows, number, step, count, legacy, terminal='Complete', *, policy_evidence=None):
    source, hopper = step['source'], step['hopper']
    require(rows, 'Missing cycle')
    expected = (['Start'] if number > 1 else []) + PHASES
    if number == 1 and not legacy:
        travel = ['ToBay'] if any(r['stage']=='ToBay' for r in rows) else []
        expected = ['Prepare'] + travel + ['Start'] + expected
    if not legacy and any(r['stage'] == 'Review' for r in rows):
        expected.append('Review')
    if number < count:
        expected += ['ExitDock', 'EnterBay']
    else:
        expected += ['Complete'] if legacy else ['ReturnPark', 'Parking', terminal]
    groups = [(s, list(g)) for s, g in groupby(rows, key=lambda r: r['stage'])]
    require([s for s, _ in groups] == expected, 'Missing or out-of-order stages')
    part = dict(groups)
    if 'Review' in part:
        audit_review(part['Review'])
    # Start increments cycle before Unity changes the active receiver. The two
    # dedicated scale channels remain valid, including the handoff sample.
    active = rows[1:] if number > 1 else rows
    require(all(r['source'] == source and r['receiver'] == hopper for r in active),
            'Station channel disagrees with plan')
    delivered = ('Review','ExitDock','EnterBay') + HOME
    require(all(r['delivered'] == number-1 + int(r['stage'] in delivered) for r in rows),
            'Incorrect delivery counter')

    entry, scan = part.get('Start', rows)[0], part['Approach'][0]
    adaptive = 'face_tick' in scan
    bite = audit_bite(part, source) if adaptive else None
    lane = bite['gate_x'] if adaptive and number > 1 else step['lane_x']
    require(abs(entry['x']-lane) <= .20 and abs(entry['y']-step['scan_y']) <= .30 and
            abs(remainder(entry['yaw']-step['scan_yaw'], tau)) <= .07 and entry['bucket_kg'] < 10,
            'Entry pose or empty bucket check failed')
    require(fresh(scan, int(source[1:])) and .4 <= scan['toe_m'] <= 5.8,
            'Missing synchronized material tag or pile profile')
    if not adaptive:
        require(all(abs(r['x']-lane) <= .20 for stage in ('Scan','Probe','Cut','Fill')
                    for r in part[stage]), 'Off the assigned loading lane')

    for stage in TRAVEL[:4 if number < count else 2]:
        leg = part[stage]
        if policy_evidence is None:
            require(leg[-1]['solves']-leg[0]['solves'] > 1, f'Missing LPV-MPC solves in {stage}')
        else:
            # V3 isolated single-bucket validation supplies a per-tick replay
            # proof. Never relax the solve check for ordinary dispatches.
            require(count == number == 1 and stage in ('ExitBay', 'EnterDock') and
                    len({r['solves'] for r in leg}) == 1 and
                    policy_evidence(stage, leg), f'Invalid policy evidence in {stage}')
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
    if adaptive:
        require(all(-25. <= r[scale] <= RESERVE_LIMIT_KG and r['depth_m'] >= MIN_FREE_M
                    for r in [scan, tip]), 'Started entry or tipping with insufficient capacity')
        if number < count:
            released = part['ExitDock'][0]
            require(released[scale] <= RESERVE_LIMIT_KG and released['depth_m'] >= MIN_FREE_M,
                    'Started another cycle after reaching receiver capacity')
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
    require(all(abs(r['delta_kg']-gain) < 25. for r in rows if r['stage'] in delivered),
            'Incorrect credited gain after verification')
    other = 'h04' if hopper == 'H03' else 'h03'
    # Catch transient cross-delivery even if the final weight happens to be correct.
    wrong = max(abs(r[other+'_inside']-entry[other+'_inside']) for r in rows)
    require(wrong < 1. and abs(check[-1][other+'_kg']-tip[other+'_kg']) < 25.,
            'Material appeared in the wrong hopper')
    return dict(**({'entry': bite} if adaptive else {}),
                source_image_tick=int(scan['tick']), receiver_image_tick=int(dock['tick']),
                toe_m=scan['toe_m'], measured_toe_xz=[scan['toe_x'],scan['toe_y']],
                pre_tip_particles_kg=round(early, 3), dock_face_m=dock['face_m'], tip_s=tip['tick']/100,
                tip_lateral_m=round(abs(tip['y']-step['dock_y']), 4),
                tip_yaw_deg=round(degrees(tip['yaw']), 3), rim_margin_m=round(margin, 3),
                truth_lateral_rmse_m=cross_track, carried_kg=round(payload, 2),
                scale_gain_kg=round(gain, 2), particles_gain_kg=round(particles, 2),
                receipt_percent=round(100*gain/payload, 2), residual_kg=round(residual, 2),
                other_hopper_peak_change_kg=round(wrong, 3))


def ordered_steps(approved, order):
    """Only permute the approved steps. Preserve each bay's survey references."""
    from shantui_agent.decision import validated_flexible
    original = [s['source'] for s in approved['steps']]
    require(Counter(order) == Counter(original), 'Changed material quotas')
    require(order[0] == original[0], 'Changed the first bay')
    require(list(order) == original or validated_flexible(approved['instruction']),
            'Rescheduling was not authorized')
    queues = {s: deque() for s in BAY_CENTER}
    for step in approved['steps']:
        queues[step['source']].append(step)
    return [queues[s].popleft() for s in order]


def audit(trace, plan, *, legacy=False, source_order=None, policy_evidence=None, transit_evidence=None):
    approved = load_plan(plan)
    rows = read_trace(trace)
    steps = approved['steps'] if source_order is None else ordered_steps(approved, source_order)
    requested = len(steps)
    if transit_evidence is not None:
        require(requested == 1 and not legacy and policy_evidence is not None,
                'Transit policy requires single-bucket replay evidence')
    if legacy:
        require(requested == 4 and not set(ROUTE_FIELDS).intersection(rows[0]),
                'Legacy mode is only for the original four-load traces')
    end = rows[-1]
    stop = audit_stop(rows, steps)
    count = int(end['delivered']) if stop else requested
    started = stop['cycle'] if stop else count
    terminal = 'Full' if stop else 'Complete'
    result = dict(passed=False, instruction=approved['instruction'], version=approved['version'],
                  requested=requested, delivered=int(end['delivered']), capacity_stop=stop,
                  remaining=requested-int(end['delivered']),
                  duration_s=end['tick']/100, final_stage=end['stage'], cycles=[], hoppers={})
    errors = []
    groups = [(n, list(part)) for n, part in groupby(rows, key=lambda r: r['cycle'])]
    for n, (step, (_, cycle)) in enumerate(zip(steps[:count], groups), 1):
        report = dict(cycle=n, source=step['source'], hopper=step['hopper'],
                      material=step['material'], lane_x=step['lane_x'], passed=False)
        try:
            report.update(audit_cycle(cycle, n, step, started, legacy, terminal,
                                      policy_evidence=policy_evidence))
            report['passed'] = True
        except ValueError as exc:
            report['error'] = str(exc)
            errors.append(f'Cycle {n}: {exc}')
        result['cycles'].append(report)
    initial = next((r for r in rows if r['stage'] != 'Prepare'), rows[0])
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
        stock = initial[key+'_inside']
        if abs(kg-stock-total-early) >= 25. or abs(inside-stock-grains-early) >= 1.:
            errors.append(f'{h}: final inventory disagrees with accepted deliveries')
    try:
        require([k for k, _ in groups] == list(range(1, started+1)) and
                end['stage'] == terminal and end['delivered'] == count, 'Incomplete dispatch')
        require(all(r['hits'] == r['traffic_hits'] == 0 and r['clearance_m'] > 0 and
                    abs(r['split']) < .005 and abs(r['gamma']) <= .415 for r in rows),
                'Contact, obstacle clearance, lift mismatch or steering violation')
        if legacy:
            require(abs(end['speed']) < .025 and abs(end['x']-6.45) < .10 and
                    abs(end['lift']-.070) < .002 and abs(end['curl']-.095) < .002, 'Not parked')
        else:
            result['transit'] = audit_transit(rows, steps[0], prefilled=count == 0,
                                              transit_evidence=transit_evidence)
        result['sensors'] = {s: stream(rows, s+'_tick', limit) for s, limit in
                             [('scan', 15), ('cloud', 15), ('image', 55)]}
        pos = [hypot(r['est_x']-r['x'], r['est_y']-r['y']) for r in rows]
        yaw = [abs(degrees(remainder(r['est_yaw']-r['yaw'], tau))) for r in rows]
        result.update(position_rmse_m=rms(pos), peak_yaw_error_deg=round(max(yaw), 5),
                      truth_lateral_rmse_m=rms(lateral_errors(rows) or [0.]), lpv_solves=int(end['solves']))
        require(rms(pos) <= .05 and max(pos) <= .15 and max(yaw) <= 2., 'Localization error')
    except ValueError as exc:
        errors.append(str(exc))
    result['passed'] = not errors
    result['task_completed'] = result['passed'] and stop is None
    if errors:
        result['errors'] = errors
    return result


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('trace', type=Path)
    parser.add_argument('plan', type=Path)
    parser.add_argument('--output', type=Path)
    parser.add_argument('--legacy', action='store_true', help='Recheck pre-parking four-load archives')
    args = parser.parse_args()
    try:
        report = audit(args.trace, args.plan, legacy=args.legacy)
    except (OSError, KeyError, TypeError, ValueError, csv.Error) as exc:
        report = dict(passed=False, errors=[str(exc)])
    text = json.dumps(report, indent=2, ensure_ascii=False, allow_nan=False)
    if args.output:
        args.output.write_text(text+'\n', encoding='utf-8')
    print(text)
    raise SystemExit(0 if report['passed'] else 1)
