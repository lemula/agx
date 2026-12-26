"""Offline sensor and pose audit, in addition to the material balance checks."""
import argparse
import csv
import json
from math import cos, degrees, hypot, remainder, sin, sqrt, tau
from pathlib import Path
from statistics import fmean

from check_haul import audit as audit_haul, require


TRAVEL = ('ExitBay', 'EnterDock', 'ExitDock', 'EnterBay')


def rms(values):
    return round(sqrt(fmean(v*v for v in values)), 6)


def stream(rows, field, limit):
    # The trace is decimated. Check every logged frame and the gaps between
    # observed acquisition stamps, including the first and last frame.
    stamps = [r[field] for r in rows]
    ages = [r['tick']-s for r, s in zip(rows, stamps)]
    require(stamps[0] == 0 and all(s.is_integer() for s in stamps),
            f'{field}: missing initialization or non-integral stamp')
    require(all(0 <= b-a <= limit for a, b in zip(stamps, stamps[1:])) and
            0 <= min(ages) <= max(ages) <= limit, f'{field}: stale or out-of-order')
    return dict(observed_frames=len(set(stamps)), peak_age_ms=int(max(ages)*10))


def audit(source, *, rolling=False):
    # Reuse the 3-cycle state sequence, payload, contact and parking checks.
    result = audit_haul(source, rolling=rolling)
    with Path(source).open(encoding='utf-8') as data:
        rows = [{k: v if k == 'stage' else float(v) for k, v in row.items()}
                for row in csv.DictReader(data)]
    result['sensors'] = {name: stream(rows, name+'_tick', limit)
                         for name, limit in [('scan', 15), ('cloud', 15), ('image', 55)]}
    require(all(150 <= r['inliers'] <= 720 and 0 <= r['match_m'] <= .016 for r in rows),
            'Unreliable wall scan match')
    position = [hypot(r['est_x']-r['x'], r['est_y']-r['y']) for r in rows]
    angle = [abs(degrees(remainder(r['est_yaw']-r['yaw'], tau))) for r in rows]
    require(rms(position) <= .05 and max(position) <= .15 and max(angle) <= 2.,
            'Pose disagrees with independent reference')
    result['localization'] = dict(
        position_rmse_m=rms(position), peak_position_m=round(max(position), 6),
        heading_rmse_deg=rms(angle), peak_heading_deg=round(max(angle), 6),
        speed_rmse_mps=rms(r['est_speed']-r['speed'] for r in rows),
        min_inliers=int(min(r['inliers'] for r in rows)),
        peak_match_rmse_m=max(r['match_m'] for r in rows))

    # Project actual rear-axle displacement onto the actual vehicle left axis.
    # The planned normal is unavailable in the CSV. error_m is estimator based.
    lateral = [(r['y']-r['ref_y'])*cos(r['yaw']) - (r['x']-r['ref_x'])*sin(r['yaw'])
               for r in rows if r['stage'] in TRAVEL]
    result['truth_lateral_rmse_m'] = rms(lateral)
    result['truth_peak_lateral_m'] = round(max(map(abs, lateral)), 6)
    require(rms(lateral) <= .15, 'Truth transit tracking error')
    require(all(r['clearance_m'] > 0 for r in rows), 'Unsafe obstacle clearance')
    distances = [r['clearance_m'] for r in rows if r['clearance_m'] < 99.]
    result['min_clearance_m'] = min(distances, default=None)
    result['initial_free_height_m'] = rows[0]['depth_m']
    result['final_free_height_m'] = rows[-1]['depth_m']
    require(1.11 <= rows[0]['depth_m'] <= 1.31 and
            0 < rows[-1]['depth_m'] < rows[0]['depth_m']-.05,
            'Hopper depth does not reflect loading')
    for summary in result['cycles']:
        n = summary['cycle']
        cycle = [r for r in rows if r['cycle'] == n]
        scan = next(r for r in cycle if r['stage'] == 'Approach')
        raise_arm = [r for r in cycle if r['stage'] == 'Raise']
        if rolling:
            # The image and cloud triggered by Raise arrive one cycle later.
            raise_arm.append(next(r for r in cycle if r['stage'] == 'Dock'))
        dock = raise_arm[-1]
        require(scan['marker'] == 2 and .4 <= scan['toe_m'] <= 5.8 and
                scan['cloud_tick'] == scan['image_tick'] == scan['tick'],
                f'Cycle {n}: missing fresh S02 identification or pile profile')
        ids = [r['image_tick'] for r in raise_arm if r['marker'] == 13 and r['face_m'] > 0
               and r['cloud_tick'] == r['image_tick'] == r['tick']]
        require(ids and min(ids) > scan['image_tick'] and abs(dock['face_m']-5.8) <= .22
                and abs(dock['center_m']) <= .20,
                f'Cycle {n}: missing fresh H03 identification or range')
        summary.update(s02_image_tick=int(scan['image_tick']), toe_m=scan['toe_m'],
                       h03_image_tick=int(min(ids)), face_m=dock['face_m'],
                       center_m=dock['center_m'], free_height_m=cycle[-1]['depth_m'])
    return result


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('trace', nargs='?', type=Path,
                        default=Path(__file__).resolve().parents[1]/'Reports'/'indoor.csv')
    parser.add_argument('--output', type=Path)
    parser.add_argument('--rolling', action='store_true', help='Require continuous S02 and H03 handoffs')
    args = parser.parse_args()
    result = json.dumps(audit(args.trace, rolling=args.rolling), indent=2)
    if args.output:
        args.output.write_text(result+'\n', encoding='utf-8')
    print(result)
