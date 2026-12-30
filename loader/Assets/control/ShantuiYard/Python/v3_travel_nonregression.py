"""Post-study checks on the already seen travel and pose courses.

These replay the *inputs*, not a fixed trajectory, in fresh Unity processes.
The steering candidate was designed after primary validation. Its measurements
are regression tests only. The primary weights, ledgers and rank are read-only.
"""
import argparse
import json
from pathlib import Path

from v3_collect import write
from v3_trace import check
from v3_travel_cases import evaluation, extended
from v3_travel_data import validate
from v3_travel_followup import CANDIDATE, check_plan
from v3_travel_report import aggregate, csv_rows, flat_row, paired, read
from v3_travel_replicates import cases as replication_cases, verify_tests
from v3_travel_run import YARD, digest, freeze, run, source

GROUPS = {'policy': ('test', evaluation()), 'extended': ('extended', extended())}


def setup(root, nominal, extra):
    if extra:
        verify_tests(root, nominal)
        return (root/'additional', root/'replicates/test',
                {'selected': ('test', replication_cases())}, root/'replicates/manifest.json')
    return root/'nonregression', root/'validation', GROUPS, root/'validation/manifest.json'


def protocol(root, nominal, create=False, extra=False):
    check_plan(root, nominal)
    model = root/CANDIDATE/'actor.npz'
    base, reference, studies, manifest = setup(root, nominal, extra)
    signatures = {}
    for label, (role, tests) in studies.items():
        ref = reference/label/'protocol.json'
        original = json.loads(ref.read_text())
        check(original['actor_sha256'] == digest(root/'selected/actor.npz') and
              original['role'] == role and original['trials'] == tests and
              original['nominal_sha256'] == digest(nominal) and original['code'] == source(YARD),
              'Altered original conditions')
        folder = base/label
        if create:
            freeze(folder, model, nominal, tests, role)
        p = folder/'protocol.json'
        check(json.loads(p.read_text()) == dict(original, actor_sha256=digest(model)),
              'Only the actor may differ')
        signatures[label] = digest(p)
    plan = dict(primary=digest(manifest), followup=digest(root/'reverse/manifest.json'),
                protocols=signatures, purpose='known conditions only, no ranking or policy update')
    if create:
        write(base/'manifest.json', plan)
    else:
        check(json.loads((base/'manifest.json').read_text()) == plan, 'Changed comparison plan')
    return model


def execute(root, nominal, projects, domain, extra=False):
    model = protocol(root, nominal, extra=extra)
    base, _, studies, _ = setup(root, nominal, extra)
    for label, (_, tests) in studies.items():
        folder = base/label
        todo = [k for k in tests if not (folder/f'{k}.run.json').exists()]
        if projects and todo:
            run(folder, model, nominal, projects, todo, first_domain=domain)
        validate(folder, model, nominal)


def report(root, nominal, target, extra=False):
    protocol(root, nominal, extra=extra)
    folder, reference, studies, _ = setup(root, nominal, extra)
    result, rows = {}, []
    for label, (role, tests) in studies.items():
        base = folder/label
        _, candidate = read(base, tests, role)
        _, original = read(reference/label, tests, role)
        rows.extend(flat_row('margin', k, v, base) for k, v in candidate.items())
        groups = [('long', ('long',)), ('pose', ('pose',))] if label == 'extended' else [
            ('straight', ('s', 'f')), ('curve', ('h',)), ('reversal', ('hr',)), ('haul', ('l',)),
            ('all', ('s', 'f', 'h', 'hr', 'l'))]
        if extra:
            groups = [('haul', ('b',)), ('empty', ('f', 'h', 'hr', 'long')),
                      ('all', ('b', 'f', 'h', 'hr', 'long'))]
        for title, tags in groups:
            keys = [k for k in tests if k.rstrip('0123456789') in tags]
            a, b = ({k: g[k] for k in keys} for g in (candidate, original))
            current = dict(candidate=aggregate(list(a.values())), original=aggregate(list(b.values())),
                           comparison=paired(a, b), physical_passed=sum(v['physical_passed'] for v in a.values()),
                           unclean=[k for k, v in a.items() if v['unity_exit'] not in (0, 1)])
            if title == 'pose':
                current['recovery'] = {k: r['recovery'] for k, r in a.items()}
            result[title] = current
    target.mkdir(parents=True, exist_ok=False)
    write(target/'summary.json', result)
    csv_rows(target/'trials.csv', rows)


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    for name in ('root', 'nominal'):
        cli.add_argument(name, type=Path)
    choice = cli.add_mutually_exclusive_group(required=True)
    choice.add_argument('--freeze', action='store_true')
    choice.add_argument('--run', nargs='+', type=Path)
    choice.add_argument('--replay', action='store_true')
    choice.add_argument('--report', type=Path)
    cli.add_argument('--domain', type=int, default=91)
    cli.add_argument('--extra', action='store_true', help='Separate matched replication conditions')
    args = cli.parse_args()
    if args.freeze:
        protocol(args.root, args.nominal, True, args.extra)
    elif args.report:
        report(args.root, args.nominal, args.report, args.extra)
    else:
        execute(args.root, args.nominal, args.run, args.domain, args.extra)
