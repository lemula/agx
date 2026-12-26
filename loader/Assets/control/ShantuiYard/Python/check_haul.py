"""Audit the simulator's CSV independently of the controller's force estimate."""
import argparse
import csv
import json
from math import degrees, sqrt, isfinite, sin
from pathlib import Path
from statistics import fmean


def require(ok, reason):
    if not ok:
        raise ValueError(reason)


def rolling_motion(rows, cycle, number):
    """Check physical motion across station transitions, including the previous return."""
    def overlap(part, direction, stroke, axes, minimum):
        seconds = 0.
        for a, b in zip(part, part[1:]):
            dt = .01*(b['tick']-a['tick'])
            if (direction*(a['speed']+b['speed'])*.5 > .08 and
                    all(stroke*(b[k]-a[k]) > .01*dt for k in axes)):
                seconds += dt
        require(seconds+1e-9 >= minimum, f"Cycle {number}: insufficient overlap in {part[0]['stage']}")
        return round(seconds, 2)

    def continuous(part, direction, label):
        require(part and all(direction*r['speed'] > .08 and direction*r['cmd'] > 0 for r in part),
                f'Cycle {number}: stopped or reversed at {label}')
        return min(direction*r['speed'] for r in part)

    # The return belongs to the preceding load. Only the first 0.25 s at
    # cold start may accelerate from rest inside the S02 gate.
    returning = [r for r in rows if r['cycle'] == number-1 and r['stage'] == 'EnterBay']
    entry = [r for r in cycle if r['stage'] == 'Lower'] if number == 1 else returning
    approach = [r for r in cycle if r['stage'] == 'EnterDock']
    rollback = [r for r in cycle if r['stage'] == 'BackClear']
    retreat = [r for r in cycle if r['stage'] == 'LowerClear']
    require(entry and retreat and approach and rollback, f'Cycle {number}: missing gate samples')
    bay = [r for r in returning if r['y'] >= -6.58]
    bay.extend(r for r in cycle if r['tick'] >= 25 and
               r['stage'] in ('Start', 'Lower', 'Scan', 'Approach', 'Probe'))
    dock = [r for r in cycle if r['stage'] in ('EnterDock', 'Raise', 'Dock') and 6. <= r['x'] <= 8.]
    back = [r for r in rollback+retreat if 6.55 <= r['x'] <= 8.45]
    require(all(r['x'] <= 7.12 and r['curl'] >= .09 and
                max(r['x']+5.36, r['lip_x'])+.24+1.20*abs(sin(r['yaw']+r['gamma'])) <= 12.72
                for r in retreat), 'Bucket corner not clear during lowering')
    require(all(r['speed'] < -.025 or abs(r['lift']-.070) < .002 for r in retreat),
            'Stopped to finish lowering after withdrawal')
    gate = next(r for r in cycle if r['stage'] == 'Raise')
    require(gate['lift'] >= .255 and min(gate['lip_y'], gate['heel_y']) >= 1.85,
            'H03 pre-lift not complete at the gate')
    require(all(min(r['heel_y'], r['lip_y']) >= 1.75 and r['lift'] >= .24
                for r in cycle if r['stage'] in ('Dock', 'Tip', 'RollBack', 'BackClear')),
            'Insufficient raised clearance')
    require(all(abs(r['speed']) <= .04 for r in cycle if r['stage'] == 'Tip'), 'Moving while tipping')
    require(all(abs(r['speed']) < .025 and abs(r['lift']-.070) < .002 and abs(r['curl']-.095) < .002
                for r in cycle if r['stage'] in ('Weigh', 'Verify')), 'Unstable weighing posture')
    return dict(entry_both_axes_s=overlap(entry, 1, -1, ('lift', 'curl'), .10 if number == 1 else .60),
                prelift_s=overlap(approach, 1, 1, ('lift',), 1.5),
                reverse_over_rim_s=overlap(rollback, -1, -1, ('lift',), 1.5),
                reverse_lower_s=overlap(retreat, -1, -1, ('lift',), 1.5),
                min_entry_mps=continuous(bay, 1, 'S02 entry'),
                min_dock_mps=continuous(dock, 1, 'H03 approach'),
                min_reverse_mps=continuous(back, -1, 'H03 withdrawal'))


def audit(source, *, rolling=False):
    with Path(source).open(encoding="utf-8") as stream:
        rows = [{key: (value if key == 'stage' else float(value)) for key, value in r.items()}
                for r in csv.DictReader(stream)]
    require(rows and rows[0]['tick'] == 0, 'incomplete trace')
    require(all(isfinite(v) for r in rows for k, v in r.items() if k != 'stage'), 'invalid value')
    require(all(0 < b['tick'] - a['tick'] <= 5 for a, b in zip(rows, rows[1:])), 'missing frames')
    require(rows[-1]['stage'] == 'Complete' and rows[-1]['delivered'] == 3,
            'mission incomplete: ' + rows[-1]['stage'])
    require(all(r['hits'] == 0 and abs(r['split']) < .005 and abs(r['gamma']) <= .415 for r in rows),
            'contact, lift split or steering violation')
    require(abs(rows[-1]['speed']) < .025 and rows[-1]['x'] < 7.12 and
            abs(rows[-1]['lift']-.07) < .002, 'not parked at carry height')
    increments = [r['delivered'] for a, r in zip(rows, rows[1:]) if a['delivered'] != r['delivered']]
    require(increments == [1., 2., 3.], 'duplicate or missed delivery')
    results = []
    movement = ('ExitBay','EnterDock','ExitDock','EnterBay')
    errors = [r['error_m'] for r in rows if r['stage'] in movement]
    rmse = sqrt(fmean(e*e for e in errors))
    require(rmse <= .15, 'transit cross-track error')
    for number in (1,2,3):
        cycle = [r for r in rows if r['cycle'] == number]
        stages = [r['stage'] for i,r in enumerate(cycle)
                  if not i or cycle[i-1]['stage'] != r['stage']]
        phases = ['Scan','Approach','Probe','Cut','Fill','Breakout','Reverse','Weigh','Seal',
                  'ExitBay','EnterDock','Raise','Dock','Tip','RollBack','BackClear','LowerClear','Verify']
        if number < 3:
            phases += ['ExitDock','EnterBay']
        require([s for s in stages if s in phases] == phases, 'cycle order')
        begin = next(r for r in cycle if r['stage'] == 'Scan')
        require(begin['bucket_kg'] < 10, 'not empty at entry')
        for stage in movement[:4 if number < 3 else 2]:
            part = [r for r in cycle if r['stage'] == stage]
            require(part[-1]['solves'] - part[0]['solves'] > 1, 'missing LPV solves in '+stage)
            if not rolling or stage in ('ExitBay', 'ExitDock'):
                require(abs(part[-1]['speed']) < .025, 'unstable turnaround in '+stage)
        weight = [r for r in cycle if r['stage']=='Weigh'][-20:]
        check = [r for r in cycle if r['stage']=='Verify'][-20:]
        require(len(weight) == len(check) == 20, 'missing one-second weight windows')
        avg = lambda records, key: fmean(r[key] for r in records)
        payload = avg(weight, 'carried_kg')
        residual = max(avg(check, 'carried_kg'), avg(check, 'bucket_kg'))
        require(min(r['carried_kg'] for r in weight+check) >= 0, 'invalid carried audit')
        tip = next(r for r in cycle if r['stage']=='Tip')
        scale = avg(check, 'scale_kg') - tip['scale_kg']
        retained = avg(check, 'inside_kg') - tip['inside_kg']
        margin = min(min(r['heel_y'],r['lip_y']) - 1.45 for r in cycle
                     if r['stage'] in ('Dock','Tip','RollBack','BackClear') and r['lip_x'] >= 12.8)
        require(min(r['bucket_kg'] for r in weight) >= 600, 'insufficient payload')
        require(min(scale, retained) >= .90 * payload and max(scale, retained) <= 1.03 * payload, 'inconsistent receipt')
        require(residual <= .05*payload, 'residual mass')
        require(abs(scale-retained) < max(25,.05*scale), 'scale / particle discrepancy')
        require(max(r['scale_kg'] for r in check)-min(r['scale_kg'] for r in check)<25., 'unsteady scale')
        require(abs(tip['y']+7.8) < .10 and abs(degrees(tip['yaw'])) <= 3 and margin>=.20,
                'dock alignment or edge clearance')
        results.append(dict(cycle=number, carried_kg=round(payload,2), inner_kg=round(avg(weight,'bucket_kg'),2),
            receipt_percent=round(100*scale/payload,2), scale_gain_kg=round(scale,2),
            particles_gain_kg=round(retained,2), residual_kg=round(residual,2),
            force_estimate_kg=weight[-1]['estimate_kg'], tip_lateral_m=round(abs(tip['y']+7.8),4),
            tip_yaw_deg=round(degrees(tip['yaw']),3), lip_heel_margin_m=round(margin,3)))
        if rolling:
            results[-1]['rolling'] = rolling_motion(rows, cycle, number)
    return dict(passed=True, duration_s=rows[-1]['tick']/100, cycles=results,
                final_scale_kg=rows[-1]['scale_kg'], final_particles_kg=rows[-1]['inside_kg'],
                solves=int(rows[-1]['solves']), lateral_rmse_m=round(rmse,5),
                peak_lateral_m=round(max(map(abs, errors)),5), structure_contacts=0)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('trace', nargs='?', type=Path,
                        default=Path(__file__).resolve().parents[1]/'Reports'/'haul.csv')
    parser.add_argument('--output', type=Path)
    parser.add_argument('--rolling', action='store_true', help='Require continuous S02 and H03 handoffs')
    args = parser.parse_args()
    result = json.dumps(audit(args.trace, rolling=args.rolling), indent=2)
    if args.output:
        args.output.write_text(result+'\n', encoding='utf-8')
    print(result)
