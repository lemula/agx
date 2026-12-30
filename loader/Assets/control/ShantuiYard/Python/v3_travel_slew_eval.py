"""Paired speed-response study under the original interlocks and noise distribution."""
import argparse
import json
from pathlib import Path

import numpy as np

from v3_collect import write
from v3_trace import check
from v3_travel_challenge import PROBES
from v3_travel_data import TravelActor, load
from v3_travel_followup import summarize
from v3_travel_report import csv_rows, flat_row, paired, read
from v3_travel_run import digest
from v3_travel_value import execute, protocols, tests, warm_start

PARENT = 'headroom/progress'
CHILD = 'speed/initial'


def pairs(root, nominal):
    # Use exactly the same probe/reference if already available. Never count
    # a reused process as a new simulation or turn a probe into a test.
    common = warm_start(root, nominal)
    aligned = digest(common/'adaptive/initial/actor.npz') == digest(root/PARENT/'actor.npz')
    old_tests = 'value/test/start' if aligned else 'speed/reference'
    return dict(before=[(PARENT, 'value/progress', PROBES), (PARENT, old_tests, tests())],
                after=[(CHILD, 'speed/probes', PROBES), (CHILD, 'speed/test', tests())])


def prepare(root, nominal, create=False):
    base = root/'speed'
    info = json.loads((base/'initial/speed.json').read_text())
    ref, model = [root/k/'actor.npz' for k in (PARENT, CHILD)]
    check(info['parent'] == digest(ref) and info['actor'] == digest(model) and
          info['plant'] == digest(root/'linear.json'), 'Unexpected speed fit')
    TravelActor(model, digest(nominal))
    with np.load(ref, allow_pickle=False) as a, np.load(model, allow_pickle=False) as b:
        check(set(a.files) == set(b.files) and all(np.array_equal(a[k], b[k])
              for k in a.files if k != 'log_gain') and np.array_equal(a['log_gain'][3:], b['log_gain'][3:]),
              'Only terminal shape, speed feedback and stopping offset can change')
    proof = dict(fit=digest(base/'initial/speed.json'), reference=digest(root/'value/start.json'),
                 conditions=digest(root/'value/plan.json'), new={})
    cases = pairs(root, nominal)
    for arm in cases.values():
        for actor, path, design in arm:
            if path.startswith('speed/'):
                proof['new'][path] = protocols(root/path, design, root/actor/'actor.npz', nominal, create)
    if create:
        write(base/'manifest.json', proof)
    else:
        check(proof == json.loads((base/'manifest.json').read_text()), 'Changed paired conditions')
    return cases


def run(root, nominal, projects, domain, phase):
    cases = prepare(root, nominal)
    for arm in cases.values():
        for actor, path, design in arm:
            if path.startswith('speed/') and path.split('/')[-1] == phase:
                execute(root/path, root/actor/'actor.npz', nominal, design, projects, domain, None)


def calibration(folder, key, actor, nominal):
    """Conditional speed correction expectation on actually reached states.

    Use complete intervals after the first two intentions of each leg. This
    definition is independent of the current drawn action or realized lock.
    The observed statistic is a count of 100 Hz speed changes only.
    """
    import torch
    from v3_travel_slew import expected
    record = load(folder, key, actor, nominal)
    ticks, legs = record.ticks, record.indices
    check(record.spec['sample'] is not None, 'Need a stochastic trajectory')
    first = {j: ticks[legs == j][0] for j in np.unique(legs)}
    idx = np.array([i for i, k in enumerate(ticks) if k % 5 == 0 and i+4 < len(ticks)
                    and ticks[i+4] == k+4 and k >= first[legs[i]]+10
                    and not record.rows[k-1]['travel']['lock']], dtype=int)
    check(len(idx) and np.all(legs[idx] == legs[idx+4]), 'Missing full ramp')
    begin = ticks[idx]
    check(not any(record.rows[k]['travel']['lock'] for k in begin),
          'The planned non-interlock subset contains unconfirmed intentions')
    paths = [record.rows[k]['path_pre'] for k in begin]
    cap = torch.tensor([p['speed_limit'] for p in paths], dtype=torch.float64)
    gear = torch.tensor([1. if p['forward'] else -1. for p in paths], dtype=torch.float64)
    last = gear*torch.tensor(record.sent[begin-1, 0])
    mu = torch.tensor(record.shadow['mu'][begin//5, 0], dtype=torch.float64)
    with np.load(actor, allow_pickle=False) as saved:
        sigma = float(np.exp(saved['log_std'][0]))
    check((last >= -1.e-6).all() and (last <= cap+1.e-6).all(), 'Speed receipt outside bounds')
    probability, var = expected(last, gear*2.*torch.tanh(mu), cap, sigma, variance=True)
    observed = (record.delta[idx[:, None]+np.arange(5), 0] > .01).sum()
    return dict(steps=5*len(begin), sigma=sigma, expected=float(probability.sum()),
                conditional_variance=float(var.sum()), observed=int(observed))


def report(root, nominal, output):
    import torch
    torch.set_num_threads(1)
    scores, records, rows, checks = {}, {}, [], []
    for side, cases in prepare(root, nominal).items():
        scores[side], records[side] = {}, {}
        for source, path, design in cases:
            folder, actor = root/path, root/source/'actor.npz'
            protocols(folder, design, actor, nominal, False)
            for label, (role, plans) in design.items():
                stage = folder/label
                _, suite = read(stage, plans, role)
                scores[side][label] = summarize(suite, role == 'circuit')
                records[side][label] = suite
                for key, result in suite.items():
                    parts = result['sections'] if role == 'circuit' else {'travel': result}
                    for part, r in parts.items():
                        rows.append(dict(group=label, section=part, overall=result['passed'],
                                         **flat_row(side, key, r, stage)))
                    if role == 'stress':
                        checks.append(dict(model=side, group=label, trial=key,
                                           **calibration(stage, key, actor, nominal)))
    deltas = {key: paired(records['after'][key], records['before'][key])
              for key in ('dev', 'faults', 'route', 'noise')}
    output.mkdir(exist_ok=False)
    write(output/'summary.json', dict(scores=scores, pairs=deltas))
    csv_rows(output/'trials.csv', rows)
    csv_rows(output/'calibration.csv', checks)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('root', type=Path)
    parser.add_argument('nominal', type=Path)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument('--prepare', action='store_true')
    mode.add_argument('--run', type=Path, nargs='+')
    mode.add_argument('--report', type=Path)
    parser.add_argument('--domain', type=int, default=91)
    parser.add_argument('--phase', choices=('probes', 'reference', 'test'), default='probes')
    args = parser.parse_args()
    if args.prepare:
        prepare(args.root, args.nominal, create=True)
    elif args.run:
        run(args.root, args.nominal, args.run, args.domain, args.phase)
    else:
        report(args.root, args.nominal, args.report)
