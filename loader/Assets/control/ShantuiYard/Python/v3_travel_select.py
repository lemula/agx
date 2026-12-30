"""Select one common policy from complete development runs. Never open a test roll."""
import argparse
import json
from pathlib import Path

import numpy as np

from v3_travel_cases import development, regression
from v3_travel_run import digest, write


def aggregate(results):
    if not results:
        raise ValueError('No measurements')
    steps = sum(r['steps'] for r in results)
    rate = lambda k: sum(r['corrections'][k] for r in results)
    correction = None
    if all(r['corrections'] is not None for r in results):
        correction = dict(count_1pct=rate('any_over_1pct'), count_10pct=rate('any_over_10pct'),
                          outside_lock=rate('outside_lock_over_1pct'), locks=rate('intent_lock'),
                          pct_1=100.*rate('any_over_1pct')/steps, pct_10=100.*rate('any_over_10pct')/steps)
    drive = None
    if all(r.get('drive') for r in results):
        drive = {k: np.sum([r['drive'][k] for r in results], axis=0).tolist() for k in results[0]['drive']}
        if 'combined' in drive:
            for name in ('combined', 'combined_outside', 'with_motor', 'with_motor_outside'):
                drive[name+'_pct'] = 100.*drive[name]/steps
    return dict(attempts=len(results), completed=sum(r['complete'] for r in results),
                passed=sum(r['passed'] for r in results), total_steps=steps,
                total_s=steps/100., corrections=correction, drive=drive,
                mean_trajectory_rmse_m=float(np.mean([r['spatial_rmse'][0] for r in results])),
                peak_carry_mm=np.max([r['carry_peak_mm'] for r in results], axis=0).tolist(),
                peak_abs_hinge_rad=max(r['max_abs_hinge_rad'] for r in results))


def score(results):
    # Fixed development criteria. Penalties are dimensionless. Test layouts,
    # execution time on the host, and actual material identity play no role.
    if set(results) != set(development()):
        raise ValueError('Expected the complete development suite')
    scores = []
    for key, spec in development().items():
        r = results[key]
        if r['spec'] != spec or r['corrections'] is None or r['command_replay_error'] is None:
            raise ValueError('Incomplete or wrong development comparison')
        budget = dict(a=3., b=4., u=24., v=38., cr1=28., cr2=28., c1=8., c2=8.)[key]
        if not r.get('drive'):
            raise ValueError('Missing independent actuator trace')
        outside = r['drive']['combined_outside']/r['steps']
        hinge = max(0., (r['max_abs_hinge_rad']-.38)/.02)
        scores.append(r['duration_s']/budget + r['spatial_rmse'][0]/.05
                      + .25*max(r['carry_rms_mm'])/2.+10.*outside+.25*hinge**2)
    stats = aggregate(list(results.values()))
    eligible = stats['passed'] == len(results) and all(
        r['drive']['combined_outside'] <= .01*r['steps'] for r in results.values())
    return dict(eligible=eligible, cost=float(np.mean(scores)), summary=stats)


def select(candidates, output):
    ranks = {}
    code = None
    nominal = None
    for actor, folder, hard in candidates:
        p = json.loads((folder/'protocol.json').read_text())
        rows = json.loads((folder/'evaluation.json').read_text())
        name = digest(actor)
        if code is None:
            code, nominal = p['code'], p['nominal_sha256']
        if (p['role'] != 'dev' or p['trials'] != development() or p['code'] != code or
                p['nominal_sha256'] != nominal or name != p['actor_sha256'] or name in ranks
                or not all(r['actor_sha256'] == name for r in rows.values())):
            raise ValueError('Selection requires distinct, matched development runs')
        q = json.loads((hard/'protocol.json').read_text())
        probe = json.loads((hard/'evaluation.json').read_text())
        if (q['role'] != 'dev' or q['trials'] != regression() or q['code'] != code or
                q['nominal_sha256'] != nominal or name != q['actor_sha256'] or set(probe) != {'s'}):
            raise ValueError('Missing known-fault regression')
        r = probe['s']
        if (r['actor_sha256'] != name or r['spec'] != regression()['s'] or
                r['command_replay_error'] is None or not r['drive']):
            raise ValueError('Unverified regression episode')
        accept = r['passed'] and r['drive']['combined_outside'] <= .01*r['steps']
        baseline = score(rows)
        ranks[name] = dict(baseline, development_pass=baseline['eligible'],
                           eligible=baseline['eligible'] and accept, regression_pass=accept,
                           regression=aggregate([r]), regression_sha256=digest(hard/'evaluation.json'),
                           evaluation_sha256=digest(folder/'evaluation.json'), run=folder.name)
    accepted = [(row['cost'], name) for name, row in ranks.items() if row['eligible']]
    if not accepted:
        raise ValueError('No eligible model')
    winner = min(accepted)[1]
    write(output, dict(selected=winner, code=code, nominal_sha256=nominal, candidates=ranks,
                       selector_sha256=digest(Path(__file__))))
    return winner


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('output', type=Path)
    parser.add_argument('--candidate', type=Path, nargs=3, action='append', required=True,
                        metavar=('CHECKPOINT', 'DEVELOPMENT', 'REGRESSION'))
    args = parser.parse_args()
    print(select(args.candidate, args.output))
