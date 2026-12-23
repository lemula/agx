"""Acceptance uses measured AGX feedback, not command integration."""
import argparse
import json
import math
from pathlib import Path


def evaluate(summary, cycles):
    checks = {
        'mission_finished': summary.get('finished') is True,
        'clearance': summary.get('minimum_clearance', -1) >= .10 - .002,
    }
    for id_, value in summary.get('vehicles', {}).items():
        checks[id_ + '/cycles'] = value['completed'] >= cycles
        checks[id_ + '/no_fault'] = not value['fault']
        checks[id_ + '/contact_observed'] = value['contact_observed']
        checks[id_ + '/no_collision'] = value['obstacle_contacts'] == 0
        checks[id_ + '/tracking_rmse'] = value['tracking_rmse'] is not None and value['tracking_rmse'] <= .08
        checks[id_ + '/optimizer_p95'] = value['optimization_p95'] is not None and value['optimization_p95'] < .150
        checks[id_ + '/docking'] = len(value['cycles']) >= cycles and all(
            c['position_error'] <= .05 and c['yaw_error'] <= math.radians(3) for c in value['cycles'])
        checks[id_ + '/all_station_stops'] = bool(value.get('stops')) and all(
            c['position_error'] <= .05 and c['yaw_error'] <= math.radians(3) and abs(c['speed']) < .02
            for c in value.get('stops', []))
        if summary.get('material_profile') == 'dry_loose_zero_cohesion':
            material=value.get('material',{})
            checks[id_ + '/material_verified'] = (material.get('particle_cohesion') == 0 and
                                                  material.get('terrain_cohesion') == 0)
    checks['two_vehicles'] = len(summary.get('vehicles', {})) == 2
    if summary.get('fixture'):
        balance=(summary.get('fixture_added_mass',0)-summary.get('fixture_cleared_mass',0)-
                 summary.get('dynamic_soil_mass',0)-summary.get('solid_cargo_mass',0))
        checks['material_mass_balance'] = abs(balance) < .001
    return dict(passed=all(checks.values()), checks=checks, evidence=summary)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('summary', type=Path)
    parser.add_argument('--cycles', type=int, default=10)
    args = parser.parse_args()
    result = evaluate(json.loads(args.summary.read_text()), args.cycles)
    output = args.summary.with_name('acceptance.json')
    output.write_text(json.dumps(result, indent=2))
    print(json.dumps(result, indent=2))
    raise SystemExit(0 if result['passed'] else 1)
