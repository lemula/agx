"""Frozen two-update replication from a shared calibration in the V3 simulation.

Only the last two PPO updates are repeated. These are not independent runs of
the entire curriculum. New replicas have a fixed endpoint, never test-selected.
"""
import argparse
import csv
import json
from pathlib import Path
from shutil import copyfile
from types import SimpleNamespace

import numpy as np

from v3_collect import write
from v3_curriculum import command, training
from v3_trace import check
from v3_travel_data import validate
from v3_travel_report import aggregate, flat_row, paired, read
from v3_travel_run import YARD, digest, freeze, run, source, trial
from v3_travel_suite import verify

OFFSETS = {'repeat1': 16000, 'repeat2': 22000}
CONTROLS = {'calibrated': 'calibrated/initial', 'shared': 'reserve/initial', 'selected': 'selected'}
CHECKPOINTS = {**CONTROLS, **{k: f'replicates/{k}/ppo02' for k in OFFSETS}}


def cases():
    # Reuse geometry with fresh sensor seeds, plus two new heap heights.
    result = {}
    for i in range(8):
        result[f'b{i+1}'] = trial('haul', 100201+i, height=(.975, 1.025)[i//4],
                                   program=('S', 'R')[i % 2], fixture=('standard', 'cross')[(i//2) % 2])
    for i, course in enumerate(('long1', 'long2', 'hr3', 'hr4', 'h1', 'h2', 'f5', 'f6')):
        result[course] = trial(course, 100209+i)
    return result


def model(root, label):
    return root/CHECKPOINTS[label]/'actor.npz'


def plan(root, nominal):
    verify(root)
    selection = json.loads((root/'selection.json').read_text())
    ref = digest(model(root, 'selected'))
    shared = digest(model(root, 'shared'))
    check(ref == selection['selected'] == digest(root/'reserve/ppo02/actor.npz')
          and selection['code'] == source(YARD) and digest(nominal) == selection['nominal_sha256']
          and shared in selection['candidates'], 'Unexpected reference path for this replication')
    return dict(offsets=OFFSETS, target_updates=2, fixed_endpoint='ppo02',
                parents={k: digest(model(root, k)) for k in CONTROLS},
                nominal=digest(nominal), selection=digest(root/'selection.json'),
                code=source(YARD), tests=cases(),
                training={k: [training(j, offset, loaded=True, paired=True) for j in range(2)]
                          for k, offset in OFFSETS.items()})


def prepare(root, nominal):
    protocol = plan(root, nominal)
    base = root/'replicates'
    base.mkdir()
    write(base/'plan.json', protocol)
    for label in OFFSETS:
        target = base/label/'initial'
        target.mkdir(parents=True)
        copyfile(model(root, 'shared'), target/'actor.npz')


def check_plan(root, nominal):
    design = plan(root, nominal)
    base = root/'replicates'
    check(json.loads((base/'plan.json').read_text()) == design, 'Changed replication protocol')
    for label in OFFSETS:
        check(digest(base/label/'initial/actor.npz') == design['parents']['shared']
              and not (base/label/'initial/trainer.pt').exists(), 'Different starting weights or optimizer')


def fit(root, nominal, projects, domain, labels):
    check_plan(root, nominal)
    base = root/'replicates'
    check(not (base/'test').exists(), 'Cannot train after opening the test suite')
    for label in labels:
        dst = base/label
        offset = OFFSETS[label]
        for i in range(2):
            if (dst/f'ppo{i+1:02}/update.json').exists():
                continue
            command(SimpleNamespace(root=dst, start=i, stop=i+1, offset=offset, loaded_from=0,
                                    nominal=nominal, projects=projects, domain=domain, paired_loads=True,
                                    lr=.0001, gain_lr=.0015))


def audit(root, nominal):
    import torch
    from v3_training_audit import audit_batch
    torch.set_num_threads(1)
    check_plan(root, nominal)
    base = root/'replicates'
    records = {}
    for label, offset in OFFSETS.items():
        folder = base/label
        batches = []
        for j in range(2):
            change = json.loads((folder/f'ppo{j+1:02}/update.json').read_text())
            check(change['strict'] and change['electric'] and change['epochs'] == 3
                  and change['lr'] == .0001 and change['gain_lr'] == .0015
                  and change['trace'][-1]['kl'] <= .04, 'Unexpected update or excessive KL')
            batches.append(audit_batch(folder, j, nominal, offset, 0))
        records[label] = batches
    return dict(plan=digest(base/'plan.json'), records=records)


def lock(root, nominal):
    base = root/'replicates'
    training_audit = audit(root, nominal)
    write(base/'audit.json', training_audit)
    tests = base/'test'
    protocols = {}
    for label in CHECKPOINTS:
        freeze(tests/label, model(root, label), nominal, cases(), 'test')
        protocols[label] = digest(tests/label/'protocol.json')
    write(base/'manifest.json', dict(plan=digest(base/'plan.json'), audit=digest(base/'audit.json'),
                                     protocols=protocols))


def verify_tests(root, nominal):
    check_plan(root, nominal)
    base = root/'replicates'
    manifest = json.loads((base/'manifest.json').read_text())
    check(manifest['plan'] == digest(base/'plan.json') and manifest['audit'] == digest(base/'audit.json')
          and set(manifest['protocols']) == set(CHECKPOINTS), 'Changed replication records')
    records = json.loads((base/'audit.json').read_text())['records']
    for key in CHECKPOINTS:
        p = base/'test'/key/'protocol.json'
        protocol = json.loads(p.read_text())
        check(digest(p) == manifest['protocols'][key] and protocol['trials'] == cases()
              and protocol['actor_sha256'] == digest(model(root, key)) and protocol['role'] == 'test'
              and protocol['nominal_sha256'] == digest(nominal) and protocol['code'] == source(YARD),
              'Changed replication test or model')
        if key in OFFSETS:
            check(records[key][-1]['sha256'] == protocol['actor_sha256'], 'Unexpected PPO endpoint')


def test(root, nominal, projects, domain, labels):
    verify_tests(root, nominal)
    for label in labels:
        folder = root/'replicates/test'/label
        pending = [k for k in cases() if not (folder/f'{k}.run.json').exists()]
        if pending and projects:
            run(folder, model(root, label), nominal, projects, pending, first_domain=domain)
        validate(folder, model(root, label), nominal)


def report(root, nominal, out):
    verify_tests(root, nominal)
    sets, rows, summary = {}, [], {}
    for label in CHECKPOINTS:
        _, data = read(root/'replicates/test'/label, cases(), 'test')
        sets[label] = data
        rows.extend(flat_row(label, k, v, root/'replicates/test'/label) for k, v in data.items())
    for group, keys in [('all', tuple(cases())), ('haul', [k for k in cases() if k.startswith('b')]),
                        ('empty', [k for k in cases() if not k.startswith('b')])]:
        subset = {key: {k: suite[k] for k in keys} for key, suite in sets.items()}
        stats = {key: aggregate(list(suite.values())) for key, suite in subset.items()}
        for new in ('selected', *OFFSETS):
            for comparison in ('calibrated', 'shared'):
                stats[new+'_vs_'+comparison] = paired(subset[new], subset[comparison])
        # Descriptive spread only. The first endpoint was development-selected;
        # two new seeds and a single shared starting point are not a population.
        delta = [stats[k+'_vs_shared']['common_progress']['mean_delta_m']
                 for k in ('selected', *OFFSETS)]
        stats['shared_progress_delta_m'] = dict(individual=delta, mean=float(np.mean(delta))
                                               if all(v is not None for v in delta) else None)
        summary[group] = stats
    out.mkdir(exist_ok=False)
    with (out/'trials.csv').open('x', newline='', encoding='utf-8-sig') as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    write(out/'summary.json', summary)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ('root', 'nominal'):
        parser.add_argument(key, type=Path)
    action = parser.add_mutually_exclusive_group(required=True)
    action.add_argument('--prepare', action='store_true')
    action.add_argument('--fit', type=Path, nargs='+')
    action.add_argument('--lock', action='store_true')
    action.add_argument('--test', type=Path, nargs='+')
    action.add_argument('--replay', action='store_true')
    action.add_argument('--report', type=Path)
    parser.add_argument('--domain', type=int, default=91)
    parser.add_argument('--replicas', nargs='+', choices=OFFSETS, default=tuple(OFFSETS))
    parser.add_argument('--arms', nargs='+', choices=CHECKPOINTS, default=tuple(CHECKPOINTS))
    args = parser.parse_args()
    if args.prepare:
        prepare(args.root, args.nominal)
    elif args.fit:
        fit(args.root, args.nominal, args.fit, args.domain, args.replicas)
    elif args.lock:
        lock(args.root, args.nominal)
    elif args.report:
        report(args.root, args.nominal, args.report)
    else:
        test(args.root, args.nominal, args.test, args.domain, args.arms)
