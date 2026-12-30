"""Matched PPO study with conditional upper speed-risk regularization.

The comparison reuses the adaptive dual-head reference. The new optimization
runs in its own editor processes on the same task schedule. All validation
weights are fixed to update four. Match the reference exploration variance
for testing only, without altering any of the four action means.
"""
import argparse
import json
from pathlib import Path
from shutil import copyfile
from types import SimpleNamespace

import numpy as np

from v3_collect import write
from v3_curriculum import GUARD_WEIGHT, command
from v3_trace import check
from v3_travel_data import TravelActor
from v3_travel_followup import summarize
from v3_travel_report import csv_rows, flat_row, paired, read
from v3_travel_run import digest
from v3_travel_value import (ENDPOINTS, OFFSET, UPDATES, execute, guard as verify_reference,
                             protocols, tests, warm_start)


def get(p):
    return json.loads(p.read_text())


def plan(root, nominal, create=False):
    value = warm_start(root, nominal)
    model = value/'adaptive/initial/actor.npz'
    base = root/'guard'
    target = base/'initial/actor.npz'
    info = dict(objective='guard', weight=GUARD_WEIGHT, rounds=UPDATES, offset=OFFSET,
                schedule=digest(value/'plan.json'), warm_start=digest(value/'start.json'),
                common=digest(model), reference=ENDPOINTS['adaptive'],
                match_log_std='reference at test time only')
    if create:
        target.parent.mkdir(parents=True, exist_ok=False)
        copyfile(model, target)
        write(base/'plan.json', info)
    check(get(base/'plan.json') == info and digest(target) == digest(model)
          and not target.with_name('trainer.pt').exists(), 'Changed speed-risk study')
    return base


def train(root, nominal, projects, domain):
    base = plan(root, nominal)
    check(not (base/'manifest.json').exists(), 'Endpoints already frozen')
    for i in range(UPDATES):
        if not (base/f'ppo{i+1:02}/update.json').exists():
            command(SimpleNamespace(root=base, start=i, stop=i+1, offset=OFFSET, loaded_from=0,
                                    nominal=nominal, projects=projects, domain=domain, paired_loads=True,
                                    lr=.0001, gain_lr=.0015, objective='guard'))


def audit(root, nominal):
    import torch
    from v3_training_audit import audit_batch
    torch.set_num_threads(1)
    base = plan(root, nominal)
    records = []
    for i in range(UPDATES):
        path = base/f'ppo{i+1:02}/update.json'
        current = get(path)
        check(current['strict'] and current['electric'] and current['epochs'] == 3
              and current['lr'] == .0001 and current['gain_lr'] == .0015
              and current['trace'][-1]['kl'] <= .04 and current['clip'] == .2 and
              current['lam'] == .995 and current['entropy'] == .002, 'Changed PPO settings')
        records.append(audit_batch(base, i, nominal, OFFSET, 0, objective='guard'))
    return dict(plan=digest(base/'plan.json'), records=records)


def replay_updates(root, nominal):
    from v3_retrain import stage
    return stage(root, nominal, 'guard', definition=('guard', UPDATES, OFFSET), objective='guard')


def paired_parameters(actor, reference):
    check(set(actor) == set(reference), 'Mismatched checkpoint structure')
    return {k: (reference if k == 'log_std' else actor)[k].copy() for k in actor}


def endpoints(root, nominal, create=False):
    base = plan(root, nominal)
    parent = verify_reference(root, nominal)
    ref = root/ENDPOINTS['adaptive']/'actor.npz'
    original = base/f'ppo{UPDATES:02}/actor.npz'
    out = base/'matched/actor.npz'
    if create:
        write(base/'audit.json', audit(root, nominal))
    last = get(base/'audit.json')['records'][-1]
    check(last['sha256'] == digest(original), 'Invalid regularized endpoint')
    with np.load(original, allow_pickle=False) as model, np.load(ref, allow_pickle=False) as other:
        params = paired_parameters(model, other)
    if create:
        out.parent.mkdir()
        with out.open('xb') as stream:
            np.savez_compressed(stream, **params)
    TravelActor(out, digest(nominal))
    with np.load(out, allow_pickle=False) as saved:
        check(set(saved) == set(params) and all(np.array_equal(params[k], saved[k])
              for k in saved), 'The matched actor must preserve all conditional means')
    report = dict(reference=digest(parent/'manifest.json'), trained=digest(original),
                  model=digest(out), audit=digest(base/'audit.json'), plan=digest(base/'plan.json'),
                  tests=protocols(base/'test', tests(), out, nominal, create))
    if create:
        write(base/'manifest.json', report)
    check(get(base/'manifest.json') == report, 'Training or validation plan changed')
    return base


def compare(root, nominal, projects, domain, groups):
    base = endpoints(root, nominal)
    execute(base/'test', base/'matched/actor.npz', nominal, tests(), projects, domain, groups)


def results(root, nominal, target):
    from v3_travel_slew_eval import calibration
    base = endpoints(root, nominal)
    score, records, details, risk = {}, {}, [], []
    for key, folder, actor in [('reference', root/'value/test/adaptive', root/ENDPOINTS['adaptive']),
                               ('guard', base/'test', base/'matched')]:
        score[key], records[key] = {}, {}
        for name, (role, tasks) in tests().items():
            batch = folder/name
            _, ledger = read(batch, tasks, role)
            records[key][name] = ledger
            score[key][name] = summarize(ledger, role == 'circuit')
            for label, case in ledger.items():
                sections = case['sections'] if role == 'circuit' else {'travel': case}
                for section, s in sections.items():
                    details.append(dict(group=name, section=section, overall=case['passed'],
                                        **flat_row(key, label, s, batch)))
                if role == 'stress':
                    risk.append(dict(model=key, trial=label,
                                     **calibration(batch, label, actor/'actor.npz', nominal)))
    pairs = {k: paired(records['guard'][k], records['reference'][k]) for k in ('route', 'noise')}
    target.mkdir(exist_ok=False)
    write(target/'summary.json', dict(scores=score, pairs=pairs))
    csv_rows(target/'trials.csv', details)
    csv_rows(target/'calibration.csv', risk)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('root', type=Path)
    parser.add_argument('nominal', type=Path)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument('--prepare', action='store_true')
    mode.add_argument('--train', type=Path, nargs='+')
    mode.add_argument('--lock', action='store_true')
    mode.add_argument('--test', type=Path, nargs='+')
    mode.add_argument('--replay', action='store_true')
    mode.add_argument('--updates', type=Path)
    mode.add_argument('--report', type=Path)
    parser.add_argument('--domain', type=int, default=91)
    parser.add_argument('--groups', nargs='+', choices=tuple(tests()))
    args = parser.parse_args()
    if args.prepare:
        plan(args.root, args.nominal, create=True)
    elif args.train:
        train(args.root, args.nominal, args.train, args.domain)
    elif args.lock:
        endpoints(args.root, args.nominal, create=True)
    elif args.updates:
        check(not args.updates.exists(), 'Choose a fresh replay output')
        write(args.updates, replay_updates(args.root, args.nominal))
    elif args.report:
        results(args.root, args.nominal, args.report)
    else:
        compare(args.root, args.nominal, args.test, args.domain, args.groups)
