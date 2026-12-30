"""Exploratory frozen stress pairs, kept out of the original evaluation.

All actuators, limits and execution code are identical to the main suite. The
stochastic arms use the SAME log standard deviations and random seed per case.
Noise begins on the 20 Hz grid at bucket start. A longer teacher prefix may
therefore shift noise at handover. Report that explicitly along with prefix
identity and shared distance. No parameter update uses these trajectories.
"""
import argparse
import csv
import json
from pathlib import Path

import numpy as np

from v3_collect import write
from v3_trace import check
from v3_travel_data import TravelActor, validate
from v3_travel_report import aggregate, flat_row, paired, read
from v3_travel_run import YARD, digest, freeze, run, source, trial
from v3_travel_suite import verify
from shantui_yard.v3_observation import GROUPS

ARMS = ('deterministic', 'noise', 'noPPO', 'noModulation', 'noResidual')


def design(noise):
    tasks = {}
    for i in range(10):
        settings = dict(seed=80101+i, sample=90101+i if noise else None)
        if i < 8:
            tasks[f'w{i+1}'] = trial('haul', **settings, height=(.94, 1.06)[i//4],
                                    fixture=('standard', 'cross')[(i//2) % 2],
                                    program=('S', 'R')[i % 2])
        else:
            tasks[f'q{i-7}'] = trial(f'long{i-7}', **settings)
    return tasks


def variant(main, label, calibrated=None):
    """Construct an offline comparison checkpoint. No input bypass in Unity."""
    source_params = calibrated if label == 'noPPO' else main
    check(label in ARMS and set(source_params) == set(main), 'Unexpected checkpoint structure')
    params = {k: v.copy() for k, v in source_params.items()}
    # Preserve the mean function of the calibrated comparator and match noise.
    params['log_std'] = main['log_std'].copy()
    if label == 'noModulation':
        for k in ('head.4.weight', 'head.4.bias'):
            params[k].fill(0.)
    if label == 'noResidual':
        # Equivalent to zeroing the 6 residuals and 6 validity bits, including
        # the entire history from tick zero. Raw mechanism channels are intact.
        base = GROUPS['history'][0]
        lo, hi = GROUPS['residual']
        params['enc.2.0.weight'][:, lo-base:hi-base] = 0.
    return params


def parameters(root, label):
    with np.load(root/'selected/actor.npz', allow_pickle=False) as main, \
            np.load(root/'calibrated/initial/actor.npz', allow_pickle=False) as calibrated:
        return variant(main, label, calibrated)


def actor(root, label):
    return root / {'deterministic': 'selected', 'noise': 'selected',
                   'noModulation': 'noModulation'}.get(label, 'robustness/actors/'+label) / 'actor.npz'


def role(label):
    return 'stress' if label != 'deterministic' else 'extended'


def prepare(root, nominal):
    verify(root)
    base = root/'robustness'
    base.mkdir()
    signatures = {}
    for label in ARMS:
        model = actor(root, label)
        if label in ('noPPO', 'noResidual'):
            model.parent.mkdir(parents=True)
            with model.open('xb') as f:
                np.savez_compressed(f, **parameters(root, label))
        group = base/label
        freeze(group, model, nominal, design(label != 'deterministic'), role(label))
        signatures[label] = digest(group/'protocol.json')
    write(base/'manifest.json', dict(main=digest(root/'validation/manifest.json'), groups=signatures))
    check_groups(root, nominal)


def check_groups(root, nominal):
    verify(root)
    base = root/'robustness'
    manifest = json.loads((base/'manifest.json').read_text())
    check(manifest['main'] == digest(root/'validation/manifest.json') and
          set(manifest['groups']) == set(ARMS), 'Unmatched stress design')
    for key, file in [('policy', 'selected'), ('noPPO', 'calibrated/initial')]:
        ref = json.loads((root/f'validation/{key}/protocol.json').read_text())
        check(ref['actor_sha256'] == digest(root/file/'actor.npz') and
              ref['nominal_sha256'] == digest(nominal) and ref['code'] == source(YARD),
              'Changed primary deployment')
    for label in ARMS:
        p = base/label/'protocol.json'
        model = actor(root, label)
        protocol = json.loads(p.read_text())
        check(digest(p) == manifest['groups'][label] and protocol['actor_sha256'] == digest(model)
              and protocol['role'] == role(label) and protocol['trials'] == design(label != 'deterministic')
              and protocol['nominal_sha256'] == digest(nominal) and protocol['code'] == source(YARD),
              'Changed stress experiment')
        TravelActor(model, digest(nominal))
        expected = parameters(root, label)
        with np.load(model, allow_pickle=False) as pack:
            check(set(pack.files) == set(expected) and all(np.array_equal(pack[k], v)
                  for k, v in expected.items()), 'Unintended parameter change')


def run_groups(root, nominal, labels, projects, domain):
    check_groups(root, nominal)
    for label in labels:
        directory = root/'robustness'/label
        todo = [k for k in design(label != 'deterministic') if not (directory/f'{k}.run.json').exists()]
        if todo and projects:
            run(directory, actor(root, label), nominal, projects, todo, first_domain=domain)
        validate(directory, actor(root, label), nominal)


def report(root, nominal, target):
    check_groups(root, nominal)
    base = root/'robustness'
    groups = {}
    rows = []
    for label in ARMS:
        _, cases = read(base/label, design(label != 'deterministic'), role(label))
        check(all(c['drive'] is not None for c in cases.values()), 'Missing actuator logs')
        groups[label] = cases
        rows.extend(flat_row(label, k, v, base/label) for k, v in cases.items())
    summary = {}
    for name, prefix in [('haul', 'w'), ('long', 'q'), ('all', '')]:
        subsets = {k: {s: v for s, v in g.items() if s.startswith(prefix)} for k, g in groups.items()}
        results = {k: aggregate(list(g.values())) for k, g in subsets.items()}
        for label, comparison in subsets.items():
            if label == 'noise':
                continue
            primary = subsets['noise']
            metrics = paired(primary, comparison)
            metrics['same_start_tick'] = [k for k in primary if primary[k]['t0'] == comparison[k]['t0']]
            metrics['same_noise_at_handover'] = (len(metrics['same_start_tick'])
                                                 if label != 'deterministic' else None)
            results['noise_vs_'+label] = metrics
        summary[name] = results
    target.mkdir(parents=True, exist_ok=False)
    with (target/'trials.csv').open('x', newline='', encoding='utf-8-sig') as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    write(target/'summary.json', summary)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ('root', 'nominal'):
        parser.add_argument(key, type=Path)
    action = parser.add_mutually_exclusive_group(required=True)
    action.add_argument('--freeze', action='store_true')
    action.add_argument('--run', nargs='+', type=Path)
    action.add_argument('--replay', action='store_true')
    action.add_argument('--report', type=Path)
    parser.add_argument('--arms', nargs='+', choices=ARMS, default=ARMS)
    parser.add_argument('--domain', type=int, default=91)
    args = parser.parse_args()
    if args.freeze:
        prepare(args.root, args.nominal)
    elif args.report:
        report(args.root, args.nominal, args.report)
    else:
        run_groups(args.root, args.nominal, args.arms, args.run, args.domain)
