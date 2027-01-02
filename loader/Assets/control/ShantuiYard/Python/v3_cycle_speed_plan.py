"""Exploratory transfer of speed-only control to the 36 existing stress assignments.

Registered after seeing the g4 steering interventions and during collection
of the original pose comparisons, before their scores and any speed-only
pose deployments. Neither a new training set nor an independent main test.
"""
import argparse
from pathlib import Path

import numpy as np

from v3_cycle_design import SEEDS
from v3_cycle_replay import load
from v3_cycle_run import digest, identity, write
from v3_cycle_stress import design
from v3_dataset import check


def allocate(poses):
    check(len(poses) == 36, 'Expected 36 assigned high-heap tasks')
    by_seed = {str(s): {} for s in SEEDS}
    clusters = {}
    for name, row in sorted(poses.items()):
        s = str(row['seed'])
        task = row['task']
        check(s in by_seed and not any(task[k] for k in ('sample','disable','goal')) and
              task['program'] in ('S','R') and task['medium'] in ('dirt','wet','lime') and
              1.065 <= task['height'] <= 1.100, 'Changed pose or use of overrides')
        by_seed[s][name] = task
        clusters.setdefault(name[:3], []).append(task)
    check(set(clusters) == {f'u{i}{p}' for i in range(1,7) for p in ('S','R')} and
          all(len(v) == 12 for v in by_seed.values()), 'Unbalanced weights or workstations')
    for name, cases in clusters.items():
        check(len(cases) == 3 and {x['medium'] for x in cases} == {'dirt','wet','lime'} and
              all(x['program'] == name[-1] for x in cases) and
              len({(x['height'],tuple(x['spawn'])) for x in cases}) == 1, 'Cluster mismatch')
    order = np.random.default_rng(2015071).permutation(sorted(poses)).tolist()
    return dict(cells=by_seed, order=[[str(poses[k]['seed']),k] for k in order])


def design_transfer(book, nominal, gate):
    stress = design(book, nominal)
    gate_plan = load(gate/'plan.json')
    layout = allocate(stress['poses'])
    actors = {str(s):stress['arms']['speed'+str(s)]['actor'] for s in SEEDS}
    parent = digest(book.parent/'stress/plan.json')
    check(parent == gate_plan['reference'] and gate_plan['assignments']['poses']['cells'] == layout['cells']
          and all(v == gate_plan['arms'][s]['actor'] for s,v in actors.items()),
          'Different gated assignments or weights')
    return dict(**layout, actors=actors, stress=parent, gate=digest(gate/'plan.json'),
                nominal=digest(nominal), code=identity(), registration=digest(Path(__file__)),
                status='post-g4 exploratory engineering contrast; no fitting or weight selection',
                scope='New speed-only drives for all 36 pose assignments. Original poses in progress at design.',
                settings=[.25,.32], steering='unaltered PPO08 on all ticks',
                reference=['joint','original','conditional'],
                primary='speed minus joint. 10000 * sum(combined_outside) / sum(all accepted 100 Hz ticks).',
                secondary='Same assignments: strict pass fraction, net t/h, drive and motor events, '
                          'measurable >2 mm, dual lift saturation and longest steering intervention. '
                          'Complete paired low-carry peak and haul differences. Do not fill missing windows.',
                resampling='Resample six pose clusters per station with replacement, preserve 3 materials '
                           'and paired treatment in every draw. Recompute ratios. Percentile 95%.',
                bootstrap_seed=773410, draws=10000, no_rollout_replacement=True)


def register(book, nominal, gate, out):
    root = book.parent
    spec = design_transfer(book, nominal, gate)
    check((root/'stress/factor').is_dir() and (root/'stress/poses').is_dir() and
          not (root/'stress/report.json').exists() and
          not list((root/'stress/poses').glob('*/evaluation.json')) and not (gate/'report.json').exists(),
          'Registration phase no longer open')
    out.mkdir(exist_ok=False)
    write(out/'plan.json', spec)
    check(load(out/'plan.json') == spec, 'Registration mismatch')
    print('Speed-only transfer', len(spec['order']), digest(out/'plan.json'))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    for field in ('book','nominal','gate','out'):
        parser.add_argument(field, type=Path)
    a = parser.parse_args()
    register(a.book, a.nominal, a.gate, a.out)
