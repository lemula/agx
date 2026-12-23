"""Recompute the dry-sand acceptance checks from an exported CSV and its JSON."""
import csv
import json
import math
from pathlib import Path
import sys


def require(condition, message):
    if not condition:
        raise ValueError(message)


def verify(path):
    summary = json.loads(path.read_text())
    with path.with_suffix(".csv").open(newline="") as f:
        rows = list(csv.DictReader(f))
    require(all(float(a['t_s']) < float(b['t_s']) for a, b in zip(rows, rows[1:])), 'Time reversed')
    require(all(math.isfinite(float(value)) for r in rows for key, value in r.items() if key != 'stage'),
            'Non-finite trace')
    if summary['reason'] == 'No traversable sand face in range':
        require(not summary['success'] and rows[-1]['stage'] == 'Fault' and
                all(float(r['cmd_mps']) == 0 and r['stage'] in ('Lower', 'Scan', 'Fault') for r in rows),
                'Empty lane permitted motion')
        print(path.name, 'stopped before approach')
        return
    require(summary['success'] and rows[-1]['stage'] == 'Complete', 'Trial did not complete')
    require(len(summary['scoops']) == summary['requested'], 'Missing scoop')
    require((summary['lpvSolves'] > 0) == (summary['tracker'] == 'LpvTracker'), 'Tracker mismatch')
    for i, item in enumerate(summary['scoops'], 1):
        group = [r for r in rows if int(r['cycle']) == i]
        phases = [r['stage'] for j, r in enumerate(group) if not j or group[j-1]['stage'] != r['stage']]
        expected = 'Lower Scan Approach Probe Cut Fill Breakout Reverse Weigh '.split()
        expected += ['Complete'] if i == summary['requested'] else 'ReturnLift ReturnAdvance Tip Recover BackAway'.split()
        require(phases == expected, f'Unexpected phases {phases}')
        require(max(float(r['inner_kg']) for r in group if r['stage'] == 'Scan') < 10, 'Not empty')
        weights = [r for r in group if r['stage'] == 'Weigh' and float(r['estimate_kg']) > 0]
        require(len(weights) >= 19 and item['samples'] == 100, 'Insufficient stationary measurements')
        measured = [float(r['inner_kg']) for r in weights]
        mean = sum(measured) / len(measured)
        require(min(measured) >= 600 and max(measured)-min(measured) < .05*mean, 'Insufficient retention')
        require(all(float(r['exit_m']) >= 1.70 and abs(float(r['v_mps'])) <= .025 for r in weights),
                'Not clear of the pile or still moving')
        require(abs(item['meanKg']-mean) < .01*mean and item['insideShellKg'] > .4*mean,
                'Independent particle audit disagrees')
        require(abs(item['estimateKg']-mean) < .20*mean and item['estimateKg'] >= 600, 'Bad scale estimate')
        require(max(abs(float(r['split_mm'])) for r in group) < 5 and
                min(float(r['edge_y_m']) for r in group) > .004, 'Actuator/ground limit')
        if i < summary['requested']:
            require(min(float(r['inner_kg']) for r in group if r['stage'] == 'BackAway') < 10,
                    'Sand not discharged before next cut')
        print(f"{path.name} #{i}   {mean:.1f} kg (trace)   {item['meanKg']:.1f} kg (100 Hz)")


if __name__ == '__main__':
    reports = Path(__file__).resolve().parents[1] / 'Reports'
    # The S02-to-H03 haul has a separate trace format and check_haul.py.
    paths = [Path(p) for p in sys.argv[1:]] or [
        reports / f'{name}.json' for name in ('empty', 'fixed', 'lpv', 'straight')]
    for source in paths:
        verify(source)
