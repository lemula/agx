"""Paired stress follow-up on two conditions chosen after observed failures.

The two previous seeds are diagnostic repeats. The other ten have new sensor
and action seeds but share these route templates. Neither group is a new blind
material or layout study. No optimization depends on these measurements.
"""
import argparse
import json
from pathlib import Path

import numpy as np

from v3_collect import write
from v3_trace import check
from v3_travel_data import validate
from v3_travel_followup import CANDIDATE, check_plan
from v3_travel_report import aggregate, csv_rows, flat_row, paired, read
from v3_travel_run import YARD, digest, freeze, run, source
from v3_travel_stress import actor, check_groups, design


LABELS = ('noise', 'noPPO', 'noModulation', 'noResidual', 'margin')


def cases():
    tasks = {}
    original = design(True)
    for i in range(6):
        for j, name in enumerate(('w4', 'w5')):
            key = name if not i else f'{name}r{i}'
            extra = {} if not i else dict(seed=136001+2*(i-1)+j, sample=146001+2*(i-1)+j)
            tasks[key] = dict(original[name], **extra)
    return tasks


def model(root, label):
    return root/CANDIDATE/'actor.npz' if label == 'margin' else actor(root, label)


def inputs(root, nominal):
    check_groups(root, nominal)
    check_plan(root, nominal)
    with np.load(model(root, 'noise'), allow_pickle=False) as p:
        for label in LABELS:
            with np.load(model(root, label), allow_pickle=False) as alt:
                check(np.array_equal(p['log_std'], alt['log_std']), 'Changed exploration noise')
    return dict(stress=digest(root/'robustness/manifest.json'), reverse=digest(root/'reverse/manifest.json'),
                repeated=['w4', 'w5'], new_seeds=10, rule='fixed design, no further model selection')


def prepare(root, nominal):
    info = inputs(root, nominal)
    folder = root/'tail'
    folder.mkdir()
    signatures = {}
    for key in LABELS:
        freeze(folder/key, model(root, key), nominal, cases(), 'stress')
        signatures[key] = digest(folder/key/'protocol.json')
    write(folder/'manifest.json', dict(inputs=info, sets=signatures))


def check_tail(root, nominal):
    folder = root/'tail'
    p = json.loads((folder/'manifest.json').read_text())
    check(p['inputs'] == inputs(root, nominal) and set(p['sets']) == set(LABELS), 'Changed tail study')
    for label in LABELS:
        path = folder/label/'protocol.json'
        group = json.loads(path.read_text())
        check(p['sets'][label] == digest(path) and group['trials'] == cases()
              and group['role'] == 'stress' and group['actor_sha256'] == digest(model(root, label))
              and group['nominal_sha256'] == digest(nominal) and group['code'] == source(YARD),
              'Mismatched study or checkpoint')


def execute(root, nominal, labels, projects, domain):
    check_tail(root, nominal)
    for label in labels:
        group = root/'tail'/label
        pending = [k for k in cases() if not (group/f'{k}.run.json').exists()]
        if projects and pending:
            run(group, model(root, label), nominal, projects, pending, first_domain=domain)
        validate(group, model(root, label), nominal)


def summary(rows):
    stats = aggregate(list(rows.values()))
    stats['physical_passed'] = sum(row['physical_passed'] for row in rows.values())
    stats['failed'] = [key for key, r in rows.items() if not r['physical_passed']]
    stats['unclean'] = [key for key, r in rows.items() if r['unity_exit'] not in (0, 1)]
    stats['lift_median_mm'] = float(np.median([r['carry_peak_mm'][0] for r in rows.values()]))
    return stats


def comparison(new, reference):
    result = paired(new, reference)
    shared = [k for k, r in new.items() if r['prefix_sha256'] == reference[k]['prefix_sha256']
              and r['t0'] == reference[k]['t0']]
    differences = {k: new[k]['carry_peak_mm'][0]-reference[k]['carry_peak_mm'][0] for k in shared}
    result['matched_lift_delta_mm'] = differences
    result['mean_matched_lift_delta_mm'] = float(np.mean(list(differences.values()))) if shared else None
    result['reference_only_passed'] = [k for k in shared if reference[k]['physical_passed']
                                       and not new[k]['physical_passed']]
    result['alternative_only_passed'] = [k for k in shared if not reference[k]['physical_passed']
                                         and new[k]['physical_passed']]
    return result


def report(root, nominal, target):
    check_tail(root, nominal)
    groups, rows, stats, repeat = {}, [], {}, {}
    for key in LABELS:
        directory = root/'tail'/key
        _, suite = read(directory, cases(), 'stress')
        groups[key] = suite
        rows.extend(flat_row(key, name, r, directory) for name, r in suite.items())
        if key == 'margin':
            continue
        ref = root/'robustness'/key
        repeat[key] = {name: {ext: digest(ref/(name+'.'+ext)) == digest(directory/(name+'.'+ext))
                              for ext in ('csv', 'exec.csv', 'drive.csv', 'obs.jsonl')}
                       for name in ('w4', 'w5')}
    for part in ('repeated', 'new', 'new_w4', 'new_w5'):
        keys = [k for k in cases() if (len(k) == 2) == (part == 'repeated') and
                ('_' not in part or k.startswith(part.split('_')[1]))]
        sub = {label: {k: v[k] for k in keys} for label, v in groups.items()}
        results = {key: summary(suite) for key, suite in sub.items()}
        for label in LABELS[1:]:
            results[label+'_vs_noise'] = comparison(sub[label], sub['noise'])
        stats[part] = results
    target.mkdir(parents=True, exist_ok=False)
    write(target/'summary.json', dict(subsets=stats, matched_files=repeat))
    csv_rows(target/'trials.csv', rows)


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    for name in ('root', 'nominal'):
        cli.add_argument(name, type=Path)
    action = cli.add_mutually_exclusive_group(required=True)
    action.add_argument('--freeze', action='store_true')
    action.add_argument('--run', type=Path, nargs='+')
    action.add_argument('--replay', action='store_true')
    action.add_argument('--report', type=Path)
    cli.add_argument('--domain', type=int, default=91)
    cli.add_argument('--arms', choices=LABELS, nargs='+', default=LABELS)
    args = cli.parse_args()
    if args.freeze:
        prepare(args.root, args.nominal)
    elif args.report:
        report(args.root, args.nominal, args.report)
    else:
        execute(args.root, args.nominal, args.arms, args.run, args.domain)
