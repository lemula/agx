"""Post-hoc replication of an observed post-handover H03 corridor failure.

One immutable *training* snapshot. Six sensor seeds crossed with six action
seeds and the deployment mean. Six extra repeats of the original assignment.
No retraining, selection, or changes to the downstream controller.
"""
import argparse
from collections import Counter
import json
from pathlib import Path

from v3_collect import write
from v3_trace import check
from v3_travel_handover import analyze
from v3_travel_report import csv_rows, read
from v3_travel_run import digest, trial
from v3_travel_value import execute, protocols

MODEL = 'value/adaptive/ppo01'
ORIGINAL = 'value/adaptive/train01'
CASE = 'e02'
SENSORS = (87302, *range(312901, 312906))
ACTIONS = (107302, *range(322901, 322906))


def design():
    def task(sensor, action=None):
        return trial('haul', sensor, program='S', height=.995, sample=action)
    # A sampling seed occurs only once per protocol. Repeated physical
    # trials and rows of the crossed matrix have separate signed plans.
    cases = {f'repeat{i}': ('stress', {f'r{i}': task(SENSORS[0], ACTIONS[0])}) for i in range(6)}
    for i, sensor in enumerate(SENSORS):
        cases[f'grid{i}'] = ('stress', {f's{i}a{j}': task(sensor, a) for j, a in enumerate(ACTIONS)})
    cases['mean'] = ('test', {f's{i}': task(s) for i, s in enumerate(SENSORS)})
    return cases


def plan(root, nominal, create=False):
    old = root/ORIGINAL
    model = root/MODEL/'actor.npz'
    ref = json.loads((old/'protocol.json').read_text())
    audit = root/'value/audit.json'
    record = json.loads(audit.read_text())['records']['adaptive'][1]['trials'][CASE]
    check(digest(model) == ref['actor_sha256'] and digest(nominal) == ref['nominal_sha256'] and
          ref['trials'][CASE] == design()['grid0'][1]['s0a0'] and record['success'] and
          record['terminal'] == 'Fault' and record['reason'] == 'H03 corridor error',
          'Historical withdrawal case changed')
    base = root/'withdrawal'
    info = dict(audit=digest(audit), original=digest(old/'protocol.json'), actor=digest(model),
                design=protocols(base, design(), model, nominal, create),
                question='Repeat H03 under identical and crossed sensor/action assignments')
    if create:
        write(base/'manifest.json', info)
    check(json.loads((base/'manifest.json').read_text()) == info, 'Changed withdrawal experiment')
    return base


def trace_key(folder, case, first):
    from hashlib import sha256
    h = sha256()
    with (folder/(case+'.exec.csv')).open('rb') as stream:
        next(stream)
        for _ in range(first):
            h.update(next(stream))
    return h.hexdigest()


def report(root, nominal, output):
    base = plan(root, nominal)
    old = root/ORIGINAL
    recorded, _ = analyze(old, CASE)
    original = {s: digest(old/(CASE+'.'+s)) for s in ('exec.csv', 'obs.jsonl', 'drive.csv')}
    original_prefix = trace_key(old, CASE, recorded['handover_tick'])
    all_rows, summaries = [], {}
    for group, (role, tasks) in design().items():
        folder = base/group
        _, ledger = read(folder, tasks, role)
        rows = []
        for name, s in tasks.items():
            r = ledger[name]
            measures, _ = analyze(folder, name)
            ticks = measures['handover_tick']
            exact = s == design()['grid0'][1]['s0a0']
            same = all(digest(folder/(name+'.'+ext)) == value for ext, value in original.items())
            rows.append(dict(group=group, name=name, sensor=s['seed'], sample=s['sample'],
                             original_assignment=exact, identical_signals=same,
                             physical_passed=r['physical_passed'], passed=r['passed'],
                             unity_exit=r['unity_exit'], reached_raise=ticks is not None,
                             identical_to_raise=(trace_key(folder, name, ticks) == original_prefix
                                                 if ticks is not None else None),
                             mm=1000.*r['spatial_rmse'][0], carry_mm=max(r['carry_peak_mm']),
                             outside=r['drive']['combined_outside'], **measures))
        summaries[group] = dict(n=len(rows), passed=sum(r['passed'] for r in rows),
                                physical=sum(r['physical_passed'] for r in rows),
                                reached=sum(r['reached_raise'] for r in rows),
                                h03_failures=sum(r['reason'] == 'H03 corridor error' for r in rows),
                                withdrawn=sum(r['first_allowed'] is not None for r in rows),
                                first_allowed=sum(r['first_allowed'] is True for r in rows),
                                reasons=dict(Counter(r['reason'] for r in rows if r['reason'])),
                                same_signals=sum(r['identical_signals'] for r in rows))
        all_rows.extend(rows)
    output.mkdir(parents=True, exist_ok=False)
    write(output/'summary.json', dict(original=recorded, groups=summaries))
    csv_rows(output/'cases.csv', all_rows)


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('root', type=Path)
    cli.add_argument('nominal', type=Path)
    cmd = cli.add_mutually_exclusive_group(required=True)
    cmd.add_argument('--freeze', action='store_true')
    cmd.add_argument('--run', type=Path, nargs='+')
    cmd.add_argument('--report', type=Path)
    cli.add_argument('--domain', type=int, default=91)
    cli.add_argument('--groups', nargs='+', choices=tuple(design()))
    args = cli.parse_args()
    if args.report:
        report(args.root, args.nominal, args.report)
    else:
        base = plan(args.root, args.nominal, args.freeze)
        if args.run:
            execute(base, args.root/MODEL/'actor.npz', args.nominal, design(),
                    args.run, args.domain, args.groups)
