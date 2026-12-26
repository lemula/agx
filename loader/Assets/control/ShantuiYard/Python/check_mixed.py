"""Independent acceptance of an alternating, obstacle-avoiding, capacity-limited run."""
import argparse
import base64
import csv
import json
from math import hypot, sin
from pathlib import Path
import sys
from types import SimpleNamespace

import numpy as np

from check_avoidance import MARGIN, REJOIN, gaps, path_distance, plan, xy
from check_dispatch import BAY_CENTER, audit as dispatch, read_trace
from check_haul import require
from shantui_planning.local import arrival

V_STAGES = (('ExitBay', 'EnterDock'), ('ExitDock', 'EnterBay'))
DOCK = {'H03': -7.8, 'H04': -12.8}


def check_task(report):
    """Require two revisited bays, real entry travel and a stop with unserved work."""
    require(report['passed'], 'Dispatch audit failed')
    cycles = report['cycles']
    require(report['final_stage'] == 'Full' and report['capacity_stop'] and
            report['remaining'] > 0 and len(cycles) == report['delivered'] >= 4,
            'Expected multiple deliveries of each material and a capacity return')
    start = report['transit']['actual_start_xzyaw']
    require(hypot(start[0]-gate(cycles[0]), start[1]+5.58) > .2 and
            report['transit']['entry_distance_m'] > .3, 'No initial access drive')
    route = [(c['source'], c['hopper']) for c in cycles]
    require(set(route) == {('S01', 'H04'), ('S02', 'H03')} and
            all(a != b for a, b in zip(route, route[1:])), 'Deliveries did not alternate')
    for source in BAY_CENTER:
        targets = [c['entry'] for c in cycles if c['source'] == source]
        require(np.ptp([e['target_xz'][0] for e in targets]) > .05 and
                np.ptp([e['target_yaw_deg'] for e in targets]) > 0.,
                'No lateral target and heading variation at '+source)


def gate(cycle):
    # audit_bite projects the blade onto the scan plane. S01 plans the
    # offset cutting edge, while S02 uses the chassis axis. Round to the
    # surveyed 5 cm grid to remove rounding in the independent pose log.
    x = cycle['entry']['gate_x'] + (.05 if cycle['source'] == 'S01' else 0.)
    return round(20*x)/20.


def replay(trace, rows, cycles):
    """Reconstruct both exposures per bite, using only logged sensors and map pose."""
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]/'ROS2/src/shantui_perception'))
    from shantui_perception import toe_range
    from shantui_perception.cloud import sand_ranges
    from shantui_perception.face import measure_face
    from shantui_planning.entry import EntryPlanner, GravelFace
    sys.path.pop(0)
    planner = EntryPlanner({'S01': GravelFace()})
    result = []
    for c in cycles:
        n, source = c['cycle'], c['source']
        center = BAY_CENTER[source]
        lane = planner.gate(source, center, c['lane_x'])
        require(abs(lane-gate(c)) < .001, f'Cycle {n}: lane disagrees with post-cut survey')
        for stage in ('Approach', 'Seal'):
            i = next(i for i,r in enumerate(rows) if r['cycle'] == n and r['stage'] == stage)
            row = rows[i]
            # The Seal command requests a survey on the next physics tick.
            tick = int(row['tick']) + int(stage == 'Seal')
            packet = json.loads(trace.with_name(f'{trace.stem}_frame_{tick}.json').read_text())
            require(packet['tick'] == tick, f'Wrong cloud at {tick}')
            points = np.frombuffer(base64.b64decode(packet['cloud'], validate=True), '<f4').reshape(-1,3)
            pose = np.array([row[k] for k in ('est_x','est_y','est_yaw')], dtype=float)
            if stage == 'Seal':
                nxt = rows[i+1]
                after = [nxt[k] for k in ('est_x','est_y','est_yaw')]
                pose += (after-pose)/(nxt['tick']-row['tick'])
            profile = [SimpleNamespace(x=x, toe_y=y, slope=s, height=h)
                       for x,y,s,h in measure_face(points, pose, center)]
            frame = SimpleNamespace(y=pose[1], profile=profile, face_source=source,
                                    tick=tick, face_tick=tick)
            if stage == 'Seal':
                planner.survey(frame, source, lane)
                result[-1].update(post_tick=tick, post_columns=len(profile))
                continue
            reach = packet['reach']
            toe = pose[1]+(reach+toe_range(sand_ranges(points, reach)))*sin(pose[2])
            e = planner.refine(frame, source, lane, center, toe)
            require(abs(e.x-row['entry_x']) < .005 and abs(e.y-row['entry_y']) < .005 and
                    abs(e.yaw-row['entry_yaw']) < .0005 and abs(e.curl-row['entry_curl']) < .0001
                    and abs(e.slope-row['face_slope']) < .005,
                    f'Cycle {n}: entry pose disagrees with raw lidar')
            result.append(dict(cycle=n, source=source, gate_x=gate(c), pre_tick=tick,
                               pre_columns=len(profile)))
    return result


def unmodified_gap(legs, sample_times, pallet):
    """Nominal timing replay only, not a second AGX run with avoidance disabled."""
    start = sample_times[0]
    minimum = float('inf')
    for leg in legs:
        t = start + arrival(leg.s, leg.s[-1], 0., leg.forward, .45)
        covered = t <= sample_times[-1]
        if not covered.any():
            break
        obstacle = np.column_stack([np.interp(t[covered], sample_times, v) for v in pallet.T])
        minimum = min(minimum, float(gaps(leg.states[covered], obstacle).min()))
        start = t[-1] + .25
    return minimum


def detour(leg, reference, end_stage):
    """Compare both rear-axle truth and the LPV reference to the original V route."""
    t = leg['tick']*.01
    local = leg['detour'] == 1
    first = int(np.flatnonzero(local)[0])
    pallet = xy(leg, 'agx_x', 'agx_y')
    seen = leg['obs_r'] > 0
    error = np.linalg.norm(xy(leg, 'obs_x', 'obs_y')-pallet, axis=1)
    estimate = xy(leg, 'obs_vx', 'obs_vy')
    velocity = np.diff(pallet, axis=0)/np.diff(t)[:, None]
    matched = seen[1:] & (error[1:] < .65) & (np.linalg.norm(velocity, axis=1) > .05)
    velocity_error = np.linalg.norm(estimate[1:]-velocity, axis=1)
    travel = np.linalg.norm(np.diff(pallet, axis=0), axis=1)
    require(seen[first] and error[first] < .65 and np.median(error[seen]) < .65,
            'Replan without matching pallet detection')
    require(travel[matched].sum() > .40 and np.median(velocity_error[matched]) < .20 and
            np.any(np.linalg.norm(estimate[1:][matched], axis=1) > .05),
            'No matched moving target')
    require(first > 0 and leg['replans'][first] > leg['replans'][first-1] and
            np.ptp(leg['solves'][local]) >= 2, 'Missing local replan or LPV tracking')
    rear = xy(leg, 'x', 'y')
    distance = path_distance(rear, reference)
    planned = path_distance(xy(leg, 'ref_x', 'ref_y'), reference)
    require(np.any(local & (distance > .40) & (planned > .40) & (np.abs(leg['speed']) > .20)),
            'No moving detour away from the global path')
    on_route = ((leg['stage'] == end_stage) & ~local & (distance <= REJOIN) & (planned <= .01))
    j = len(t)-int(np.cumprod(on_route[::-1]).sum())
    require(np.argmax(distance) < j < len(t) and t[-1]-t[j] >= .5 and
            np.linalg.norm(rear[-1]-rear[j]) >= .25, 'No sustained return to the global path')
    require(np.linalg.norm(rear[-1]-reference[-1]) <= .10, 'Missed global route endpoint')
    return dict(cycle=int(leg['cycle'][0]), stage=str(leg['stage'][0]),
                first_detour_s=round(float(t[first]), 2),
                peak_offset_m=round(float(distance.max()), 4),
                reference_offset_m=round(float(planned.max()), 4),
                tracked_motion_m=round(float(travel[matched].sum()), 4),
                tracked_dx_m=round(float(np.diff(pallet[:,0])[matched].sum()), 4),
                median_position_error_m=round(float(np.median(error[seen])), 4),
                moving_velocity_error_mps=round(float(np.median(velocity_error[matched])), 4),
                min_gap_m=round(float(leg['gap'].min()), 4),
                rejoin_s=round(float(t[j]), 2), rejoined_peak_offset_m=round(float(distance[j:].max()), 4),
                rejoined_travel_m=round(float(np.linalg.norm(np.diff(rear[j:], axis=0), axis=1).sum()), 4))


def traffic(rows, cycles, *, series=None):
    """Use AGX geometry across every stage, including initial access and parking."""
    fields = ('stage cycle tick speed solves x y yaw gamma est_y ref_x ref_y moving hits traffic_hits '
              'obs_x obs_y obs_vx obs_vy obs_r detour waiting replans truth_x truth_y agx_active agx_x agx_y')
    d = {k: np.array([r[k] for r in rows]) for k in fields.split()}
    require(np.all((d['moving'] == 1) & (d['agx_active'] == 1)) and
            np.all((d['traffic_hits'] == 0) & (d['hits'] == 0)), 'Disabled pallet or collision')
    pallet = xy(d, 'agx_x', 'agx_y')
    sync = np.linalg.norm(xy(d, 'truth_x', 'truth_y')-pallet, axis=1)
    require(sync.max() < .001, 'Pallet lidar collider disagrees with AGX body')
    d['gap'] = gaps(xy(d, 'x','y','yaw','gamma'), pallet)
    require(d['gap'].min() >= MARGIN, 'Insufficient vehicle/pallet separation')
    require(np.isin(d['detour'], [0,1]).all() and np.isin(d['waiting'], [0,1]).all() and
            d['replans'][0] == 0 and np.isin(np.diff(d['replans']), [0,1]).all(),
            'Invalid detour flags or replan counter')
    require(not np.any((d['detour'] == 1) & ~np.isin(d['stage'], V_STAGES)),
            'Detour outside a transfer leg')
    events = []
    for c in cycles:
        n = c['cycle']
        for outbound, stages in zip((True, False), V_STAGES):
            mask = (d['cycle'] == n) & np.isin(d['stage'], stages)
            if not mask.any() or (not outbound and n == len(cycles)):
                continue
            leg = {k: v[mask] for k,v in d.items()}
            # Return from the just-served hopper to the next bay, even when
            # they belong to different materials on the approved plan.
            target = c if outbound else cycles[n]
            legs = plan(outbound, leg['est_y'][0] if outbound else -5.58,
                        gate(target), dock_y=DOCK[c['hopper']])
            path = np.vstack((legs[0].states[:-1,:2], legs[1].states[:,:2]))
            if not leg['detour'].any():
                require(path_distance(xy(leg, 'x', 'y'), path).max() < .40,
                        f'Cycle {n}: undeclared route deviation in {stages[0]}')
                continue
            event = detour(leg, path, stages[1])
            nominal = unmodified_gap(legs, leg['tick']*.01, xy(leg, 'agx_x', 'agx_y'))
            event['nominal_replay_gap_m'] = round(nominal, 4)
            events.append(event)
            if series is not None:
                series.append((leg, path, events[-1]))
    require(events, 'No independently verified detour')
    require(any(e['nominal_replay_gap_m'] < MARGIN for e in events),
            'Moving target did not obstruct the unmodified route replay')
    closest = int(np.argmin(d['gap']))
    return dict(min_sampled_gap_m=round(float(d['gap'][closest]), 4),
                closest_s=float(d['tick'][closest])/100, max_sample_interval_ms=int(np.diff(d['tick']).max()*10),
                replans=int(d['replans'][-1]), detours=events,
                wait_s=float(np.diff(d['tick'])[d['waiting'][:-1] == 1].sum())/100)


def check_crossings(events, cycles):
    """Each first visit must avoid its own independently observed crossing."""
    for source, direction in (('S01', 1), ('S02', -1)):
        first = next(c['cycle'] for c in cycles if c['source'] == source)
        require(any(e['cycle'] == first and e['stage'] == 'ExitBay' and
                    e['nominal_replay_gap_m'] < MARGIN and direction*e['tracked_dx_m'] > .40
                    for e in events), f'Missing conflicting cross-traffic detour at {source}')


def audit(trace, approved, *, replay_clouds=False, series=None):
    result = dispatch(trace, approved)
    if not result['passed']:
        return result
    try:
        check_task(result)
        rows = read_trace(trace)
        result['avoidance'] = traffic(rows, result['cycles'], series=series)
        check_crossings(result['avoidance']['detours'], result['cycles'])
        if replay_clouds:
            result['lidar_replay'] = replay(Path(trace), rows, result['cycles'])
    except (ValueError, RuntimeError, KeyError, OSError, IndexError, StopIteration) as exc:
        result.update(passed=False, errors=[str(exc)])
    return result


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('trace', type=Path)
    parser.add_argument('plan', type=Path)
    parser.add_argument('--replay', action='store_true', help='Recompute gates and entries from YARD_CAPTURE=1')
    parser.add_argument('--output', type=Path)
    args = parser.parse_args()
    try:
        report = audit(args.trace, args.plan, replay_clouds=args.replay)
    except (OSError, ValueError, KeyError, TypeError, csv.Error) as exc:
        report = dict(passed=False, errors=[str(exc)])
    text = json.dumps(report, indent=2, ensure_ascii=False, allow_nan=False)
    if args.output:
        args.output.write_text(text+'\n', encoding='utf-8')
    print(text)
    raise SystemExit(0 if report['passed'] else 1)
