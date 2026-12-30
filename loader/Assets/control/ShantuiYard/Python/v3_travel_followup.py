"""Frozen exploratory steering study. Keep the primary validation immutable.

The follow-up follows observation of c7. Repeats of that case and noisy
training faults are diagnostics only. New paired circuits are reported apart.
"""
import argparse
import json
from pathlib import Path

import numpy as np

from v3_collect import write
from v3_trace import check
from v3_travel_cases import circuit, development, regression, training_replay
from v3_travel_data import SECTIONS, TravelActor, validate
from v3_travel_report import aggregate, csv_rows, flat_row, paired, read
from v3_travel_run import YARD, digest, freeze, run, source, trial
from v3_travel_stress import design
from v3_travel_suite import verify

CANDIDATE = 'reverse/margin'


def fresh():
    return {f'n{i+1}': trial('circuit', 120401+i, height=(.95, 1.05)[i//4],
                             fixture=('standard', 'cross')[(i//2) % 2],
                             program=('S', 'R')[i % 2]) for i in range(8)}


def repeats():
    return {f'known{i}': circuit()['c7'] for i in (1, 2)}


STUDIES = {
    'knownRef': ('selected', 'circuit', repeats()),
    'knownNew': (CANDIDATE, 'circuit', repeats()),
    'noisyRef': ('selected', 'stress', training_replay()),
    'noisyNew': (CANDIDATE, 'stress', training_replay()),
    'regression': (CANDIDATE, 'dev', {**development(), **regression()}),
    'exitCheck': ('selected', 'extended', {f'again{i}': design(False)['q1'] for i in (1, 2)}),
    'freshRef': ('selected', 'circuit', fresh()),
    'freshNew': (CANDIDATE, 'circuit', fresh()),
}


def changes(before, after):
    check(set(before) == set(after) and all(
        before[k].shape == after[k].shape and before[k].dtype == after[k].dtype
        and (k in ('log_gain', 'log_turn') or np.array_equal(before[k], after[k]))
        for k in before), 'Unexpected change to the recurrent policy')
    gain = abs(after['log_gain']-before['log_gain'])
    turn = abs(after['log_turn']-before['log_turn'])
    check(not gain[:4].any() and not gain[11:].any() and max(gain) <= .230001
          and max(turn) <= .850001, 'Post-study parameter budget exceeded')
    return int(np.count_nonzero(gain)+np.count_nonzero(turn))


def provenance(root, nominal):
    verify(root)
    main = root/'selected/actor.npz'
    selection = json.loads((root/'selection.json').read_text())
    check(digest(main) == selection['selected'] and source(YARD) == selection['code']
          and digest(nominal) == selection['nominal_sha256'], 'Deployment code or reference changed')
    records = {}
    for name in ('initial', 'margin'):
        base = root/'reverse'/name
        p = json.loads((base/'reverse.json').read_text())
        actor = base/'actor.npz'
        check(p['model'] == digest(root/'linear.json') and p['parent'] == digest(main)
              and p['actor_sha256'] == digest(actor), 'Changed candidate inputs')
        TravelActor(actor, digest(nominal))
        with np.load(main, allow_pickle=False) as a, np.load(actor, allow_pickle=False) as b:
            changed = changes(a, b)
        records[name] = dict(changed=changed, source=digest(base/'reverse.json'), actor=digest(actor))
    return dict(main=digest(root/'validation/manifest.json'), candidates=records,
                chosen=CANDIDATE, reason='lower simulated over-limit count on training disturbances')


def prepare(root, nominal):
    details = provenance(root, nominal)
    base = root/'reverse'
    frozen = {}
    for label, (ref, role, cases) in STUDIES.items():
        freeze(base/label, root/ref/'actor.npz', nominal, cases, role)
        frozen[label] = digest(base/label/'protocol.json')
    write(base/'manifest.json', dict(provenance=details, groups=frozen))


def check_plan(root, nominal):
    base = root/'reverse'
    plan = json.loads((base/'manifest.json').read_text())
    check(plan['provenance'] == provenance(root, nominal) and set(plan['groups']) == set(STUDIES),
          'Changed follow-up design')
    for label, (ref, role, cases) in STUDIES.items():
        path = base/label/'protocol.json'
        p = json.loads(path.read_text())
        check(digest(path) == plan['groups'][label] and p['actor_sha256'] == digest(root/ref/'actor.npz')
              and p['nominal_sha256'] == digest(nominal) and p['code'] == source(YARD) and
              p['trials'] == cases and p['role'] == role, 'Changed study deployment or test')


def evaluate_arms(root, nominal, labels, projects, domain):
    check_plan(root, nominal)
    for label in labels:
        ref, _, trials = STUDIES[label]
        folder = root/'reverse'/label
        actor = root/ref/'actor.npz'
        pending = [k for k in trials if not (folder/f'{k}.run.json').exists()]
        if pending and projects:
            run(folder, actor, nominal, projects, pending, first_domain=domain)
        validate(folder, actor, nominal)


def summarize(cases, circuit_mode):
    # LPV has drive telemetry but no raw network proposal in its command
    # chain. An unavailable policy correction count must not become zero.
    lpv = {r['spec']['mode'] == 'lpv' for r in cases.values()}
    check(len(lpv) == 1, 'Do not pool LPV and policy interventions')

    def union(key):
        if True in lpv:
            return None
        return sum(r['drive'][key] for r in cases.values())

    result = dict(n=len(cases), passed=sum(r['passed'] for r in cases.values()),
                  physical=sum(r['physical_passed'] for r in cases.values()),
                  actuator_guard=sum(r['drive']['drive_guard'] for r in cases.values()),
                  with_motor_outside=union('with_motor_outside'),
                  outside=union('combined_outside'), combined=union('combined'),
                  policy_steps=sum(r['steps'] for r in cases.values()),
                  total_steps=sum(r['physical_steps'] for r in cases.values()))
    if circuit_mode:
        result['sections'] = {}
        for s in SECTIONS:
            reached = [r['sections'][s] for r in cases.values() if s in r['sections']]
            result['sections'][s] = aggregate(reached) if reached else None
    else:
        result['all'] = aggregate(list(cases.values()))
    return result


def report(root, nominal, out):
    check_plan(root, nominal)
    summaries, groups, rows = {}, {}, []
    for label, (ref, role, trials) in STUDIES.items():
        folder = root/'reverse'/label
        _, cases = read(folder, trials, role)
        groups[label] = cases
        summaries[label] = summarize(cases, role == 'circuit')
        for key, r in cases.items():
            parts = r['sections'] if role == 'circuit' else {'travel': r}
            for part, data in parts.items():
                row = flat_row(label, key, data, folder)
                rows.append(dict(section=part, overall_passed=r['passed'], **row))
    comparisons = {}
    for pair in ('known', 'noisy', 'fresh'):
        new, old = (groups[pair+suffix] for suffix in ('New', 'Ref'))
        if pair == 'noisy':
            comparisons[pair] = paired(new, old)
            continue
        stats = {}
        for stage in SECTIONS:
            keys = [k for k in new if stage in new[k]['sections'] and stage in old[k]['sections']]
            stats[stage] = paired(*({k: suite[k]['sections'][stage] for k in keys}
                                    for suite in (new, old))) if keys else None
        comparisons[pair] = stats
    out.mkdir(exist_ok=False, parents=True)
    csv_rows(out/'trials.csv', rows)
    write(out/'summary.json', dict(groups=summaries, paired=comparisons))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ('root', 'nominal'):
        parser.add_argument(key, type=Path)
    action = parser.add_mutually_exclusive_group(required=True)
    action.add_argument('--freeze', action='store_true')
    action.add_argument('--run', nargs='+', type=Path)
    action.add_argument('--replay', action='store_true')
    action.add_argument('--report', type=Path)
    parser.add_argument('--arms', nargs='+', choices=tuple(STUDIES), default=tuple(STUDIES))
    parser.add_argument('--domain', type=int, default=91)
    args = parser.parse_args()
    if args.freeze:
        prepare(args.root, args.nominal)
    elif args.report:
        report(args.root, args.nominal, args.report)
    else:
        evaluate_arms(args.root, args.nominal, args.arms, args.run, args.domain)
