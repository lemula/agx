"""Audit detours from sampled Unity ground truth, independently of ROS tracks."""
import argparse
import csv
import json
from pathlib import Path
import sys

import numpy as np

from check_haul import require
from check_indoor import audit as indoor_audit

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT/'ROS2'/'src'/'shantui_planning'))
from shantui_planning import plan


LANES = (.05, -2.55, 2.55)
PALLET = .55  # half length and half width, axis aligned
MARGIN = .20
REJOIN = .10
SIGNS = np.array([[-1., -1.], [1., -1.], [1., 1.], [-1., 1.]])


def read(path):
    with Path(path).open(encoding='utf-8-sig') as f:
        rows = list(csv.DictReader(f))
    return {k: np.array([r[k] for r in rows], dtype=str if k == 'stage' else float)
            for k in rows[0]}


def xy(d, *keys):
    return np.column_stack([d[k] for k in keys])


def bodies(poses):
    """Two independent oriented rectangles including the articulated bucket."""
    x, y, yaw, gamma = poses.T
    rear = np.column_stack((x, y))
    hinge = rear + 1.48*np.column_stack((np.cos(yaw), np.sin(yaw)))
    for origin, a, start, end in [(rear, yaw, -2.10, 1.76),
                                  (hinge, yaw+gamma, -.28, 3.76)]:
        c, s = np.cos(a), np.sin(a)
        axes = np.stack((np.column_stack((c, s)), np.column_stack((-s, c))), axis=1)
        center = origin + .5*(start+end)*axes[:, 0]
        half = np.array([.5*(end-start), 1.48])
        yield center, axes, half


def corners(center, axes, half):
    return center[:, None, :] + (SIGNS*half) @ axes


def gaps(poses, pallet):
    """Euclidean rectangle distance in each recorded frame, zero on overlap.

    Test both rectangles' axes for crossing edges. For disjoint rectangles
    the nearest pair consists of a vertex and its projection on the other box.
    """
    gap = np.full(len(poses), np.inf)
    for center, axes, half in bodies(poses):
        delta = pallet-center
        local = np.einsum('nij,nj->ni', axes, delta)
        overlap = (np.all(np.abs(delta) <= PALLET + half @ np.abs(axes), axis=1) &
                   np.all(np.abs(local) <= half + PALLET*np.abs(axes).sum(axis=2), axis=1))
        body_world = corners(center, axes, half) - pallet[:, None, :]
        box_local = (delta[:, None, :] + PALLET*SIGNS) @ axes.transpose(0, 2, 1)
        for points, bounds in [(body_world, PALLET), (box_local, half)]:
            distance = np.linalg.norm(np.maximum(0., np.abs(points)-bounds), axis=2)
            gap = np.minimum(gap, distance.min(axis=1))
        gap[overlap] = 0.
    return gap


def path_distance(points, path):
    """Nearest distance to the original polyline, without time alignment."""
    delta = np.diff(path, axis=0)
    lengths_sq = np.einsum('ij,ij->i', delta, delta)
    projection = delta / lengths_sq[:, None]

    def distance(point):
        rel = point-path[:-1]
        t = np.clip(np.einsum('ij,ij->i', rel, projection), 0., 1.)
        diff = rel-t[:, None]*delta
        return np.sqrt(np.min(np.einsum('ij,ij->i', diff, diff)))
    return np.array([distance(p) for p in points])


def departure(d, n):
    return np.flatnonzero((d['cycle'] == n) & np.isin(d['stage'], ('ExitBay', 'EnterDock')))


def journey(d, baseline, n):
    """Compare one loaded transit with its unmodified route and prior clear run."""
    idx = departure(d, n)
    a = {k: v[idx] for k, v in d.items()}
    t = a['tick']*.01
    legs = plan(True, a['est_y'][0], LANES[n-1])
    path = np.vstack((legs[0].states[:-1, :2], legs[1].states[:, :2]))
    poses = xy(a, 'x', 'y', 'yaw', 'gamma')
    ref = xy(a, 'ref_x', 'ref_y')
    dist = path_distance(poses[:, :2], path)
    visible = a['moving'] == 1
    pallet = xy(a, 'truth_x', 'truth_y')
    detected = visible & (a['obs_r'] > 0)
    local = a['detour'] == 1
    summary = dict(peak_offset_m=round(float(dist.max()), 4), detour=bool(local.any()))
    if not local.any():
        require(n != 1, 'First load did not take a detour')
        require(dist.max() < .40, 'Undeclared route deviation')
        return summary, None

    require(visible.all() and np.any(local & detected), 'Missing obstacle truth or track')
    observed = xy(a, 'obs_x', 'obs_y')
    error = np.linalg.norm((observed-pallet)[detected], axis=1)
    observed_velocity = xy(a, 'obs_vx', 'obs_vy')
    moving_pairs = detected[1:] & visible[:-1]
    velocity = np.diff(pallet, axis=0)/np.diff(t)[:, None]
    velocity_error = np.linalg.norm((observed_velocity[1:]-velocity)[moving_pairs], axis=1)
    travel = np.linalg.norm(pallet[-1]-pallet[0])
    require(travel > .40 and np.any(np.hypot(a['obs_vx'], a['obs_vy'])[detected] > .05),
            'No evidence of obstacle movement')
    require(np.median(error) < .65 and len(velocity_error) and np.median(velocity_error) < .20,
            'Track not associated with visible pallet')
    require(a['replans'].max() >= 1 and np.any(local & (np.abs(a['speed']) > .2)) and
            np.ptp(a['solves'][local]) >= 2, 'No LPV tracking of a replanned route')
    ref_dist = path_distance(ref, path)
    require(dist[local].max() > .40 and ref_dist[local].max() > .40,
            'No material deviation from the original route')

    # Require sustained recovery on the final approach, not a crossing of
    # the original route far from the docking point or only after stopping.
    within = ((a['stage'] == 'EnterDock') & ~local & (dist <= REJOIN) & (ref_dist <= .01))
    j = len(t)-int(np.cumprod(within[::-1]).sum())
    require(j < len(t) and j > np.argmax(dist) and t[-1]-t[j] >= .5 and
            np.linalg.norm(poses[-1, :2]-poses[j, :2]) >= .25,
            'No sustained recovery before stopping')
    require(np.linalg.norm(poses[-1, :2]-path[-1]) <= .10 and
            abs(poses[-1, 2]) <= np.deg2rad(3.), 'H03 return pose')

    # Time-align the original no-obstacle log by the start of ExitBay.
    # This is a replay, not a second Unity run with avoidance switched off.
    clear = departure(baseline, n)
    elapsed = (baseline['tick'][clear]-baseline['tick'][clear[0]])*.01
    original = np.column_stack([np.interp(t-t[0], elapsed, baseline[k][clear])
                                for k in ('x','y','yaw','gamma')])
    gap = gaps(poses, pallet)
    compare = gaps(original, pallet)
    gap[~visible] = np.nan
    compare[~visible | (t-t[0] > elapsed[-1])] = np.nan
    require(np.isfinite(compare).any() and np.nanmin(compare) < MARGIN,
            'The moving target did not obstruct the clear-run replay')
    peak, closest = int(np.argmax(dist)), int(np.nanargmin(gap))
    trigger = int(np.flatnonzero(local)[0])
    require(detected[trigger] and np.linalg.norm(observed[trigger]-pallet[trigger]) < .65,
            'Detour did not start on a matched obstacle')
    lateral = ((poses[:, 1]-ref[:, 1])*np.cos(poses[:, 2]) -
               (poses[:, 0]-ref[:, 0])*np.sin(poses[:, 2]))
    summary.update(
        first_detour_s=round(float(t[trigger]), 2),
        peak_offset_s=round(float(t[peak]), 2),
        truth_lateral_rmse_m=round(float(np.sqrt(np.mean(lateral**2))), 6),
        track_coverage=round(float(detected.sum()/visible.sum()), 4),
        tracked_obstacle_median_error_m=round(float(np.median(error)), 4),
        median_velocity_error_mps=round(float(np.median(velocity_error)), 4),
        obstacle_displacement_m=round(float(travel), 4),
        clear_run_replay_gap_m=round(float(np.nanmin(compare)), 4),
        clear_run_replay_overlap_samples=int(np.sum(compare == 0.)),
        min_gap_m=round(float(gap[closest]), 4),
        min_gap_s=round(float(t[closest]), 2),
        rejoin_s=round(float(t[j]), 2),
        rejoined_travel_m=round(float(np.linalg.norm(np.diff(poses[j:, :2], axis=0), axis=1).sum()), 4),
        rejoined_peak_offset_m=round(float(dist[j:].max()), 4),
        final_offset_m=round(float(dist[-1]), 4),
        final_pose_error_m=round(float(np.linalg.norm(poses[-1, :2]-path[-1])), 4))
    series = dict(t=t, poses=poses, path=path, ref=ref, pallet=pallet,
                  visible=visible, observed=observed, detected=detected, gap=gap,
                  replay=compare, dist=dist, closest=closest, rejoin=j, peak=peak,
                  lateral=lateral)
    return summary, series


def evaluate(source, display_cycle=1, *, rolling=False):
    result = indoor_audit(source, rolling=rolling)
    d, baseline = read(source), read(ROOT/'Reports'/'indoor.csv')
    for key in ('moving', 'detour', 'waiting'):
        require(np.isin(d[key], [0, 1]).all(), 'Invalid '+key+' flag')
    visible = d['moving'] == 1
    require(visible.any(), 'No obstacle in scenario')
    require(d['replans'][0] == 0 and np.all(np.diff(d['replans']) >= 0) and
            np.all(d['replans'] == d['replans'].astype(int)), 'Invalid replan counter')
    gap = gaps(xy(d, 'x', 'y', 'yaw', 'gamma')[visible],
               xy(d, 'truth_x', 'truth_y')[visible])
    require(gap.min() >= MARGIN, 'Insufficient vehicle/pallet separation')
    result['avoidance'] = dict(
        min_sampled_gap_m=round(float(gap.min()), 4),
        max_sample_interval_ms=int(10*np.diff(d['tick']).max()),
        replans=int(d['replans'].max()),
        wait_s=round(float(np.diff(d['tick'])[d['waiting'][:-1] == 1].sum()*.01), 2))
    selected = None
    returning = bool(np.any(np.diff(d['truth_x'][visible]) > .001))
    result['avoidance']['return_crossing'] = returning
    require(np.all(np.isin(np.diff(d['replans']), [0., 1.])), 'Unexplained branch count')
    for cycle in result['cycles']:
        n = cycle['cycle']
        cycle['outbound'], series = journey(d, baseline, n)
        # A continuous cycle may pass the junction before the returning pallet.
        # The measured vehicle/pallet gap and route checks still apply throughout.
        if rolling and n == 2 and returning and not cycle['outbound']['detour']:
            # Verify the unobstructed reference independently of lateral drift.
            idx = departure(d, n)
            planned = xy(d, 'ref_x', 'ref_y', 'yaw', 'gamma')[idx]
            clear = gaps(planned, xy(d, 'truth_x', 'truth_y')[idx])
            require(clear.min() >= MARGIN, 'Missed returning pallet on the reference')
            cycle['outbound']['reference_gap_m'] = round(float(clear.min()), 4)
        else:
            require(cycle['outbound']['detour'] == (n == 1 or (n == 2 and returning)),
                    'Unexpected detour or missed crossing in cycle '+str(n))
        if n == display_cycle:
            selected = series
    require(selected is not None, 'Requested cycle does not have a detour')
    return result, selected


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('trace', type=Path, nargs='?', default=ROOT/'Reports'/'avoidance.csv')
    parser.add_argument('--output', type=Path)
    parser.add_argument('--rolling', action='store_true', help='Check moving station handoffs')
    args = parser.parse_args()
    report = json.dumps(evaluate(args.trace, rolling=args.rolling)[0], indent=2)
    if args.output:
        args.output.write_text(report+'\n', encoding='utf-8')
    print(report)
