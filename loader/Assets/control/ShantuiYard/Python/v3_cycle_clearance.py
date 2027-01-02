"""Audit 50 ms hinge-rate proposals while backing out after discharge.

This diagnostic has no simulator or actuator calls. Its five-step kinematic
projection is an opportunity check, not a counterfactual physics rollout.
"""
import argparse
import csv
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from v3_cycle_archive import open_prefix
from v3_cycle_replay import file, load
from v3_cycle_run import digest
from v3_cycle_testbench import grid
from v3_cycle_train import record_once
from v3_dataset import check
from shantui_yard.v3_short import BUDGET, SCALE


LIMIT = .07
RATE = .08
CONTROL = 5


def envelope(gamma, prev, proposal):
    """Use the recorded previous acknowledgment, 5-point slew and local cap.

    Inputs are the normalized hinge proposal and physical radians or rad/s.
    Output rates follow the local adapter. Integrating them assumes unit gain.
    """
    check(gamma.ndim == 1 and gamma.shape == prev.shape == proposal.shape and
          np.isfinite([gamma, prev, proposal]).all() and np.all(abs(proposal) <= 1.) and
          np.all(abs(prev) <= RATE+2.e-6), 'Invalid precision steering request')
    jump = float(BUDGET[1])
    delta = np.clip(SCALE[1]*proposal-prev, -CONTROL*jump, CONTROL*jump)
    last = prev.copy()
    rates = []
    for j in range(1, CONTROL+1):
        desired = np.clip(prev+(j/CONTROL)*delta, -RATE, RATE)
        last = last + np.clip(desired-last, -jump, jump)
        rates.append(last)
    accepted = np.stack(rates, axis=-1)
    return accepted, gamma[:, None]+.01*np.cumsum(accepted, axis=1)


def screen(observation, proposal, mean):
    """At one recorded state compare sampled, mean and zero requested rates."""
    x = observation
    check(x.shape == (len(proposal), 160) and np.isfinite(x).all() and
          mean.shape == proposal.shape and np.isfinite(mean).all() and
          np.all((x[:, 69] == -1.) & (x[:, 75] == 1.) & (x[:, 126] == 1.) &
                 (x[:, 154] == 1.) & (x[:, 70] > 0.) & (1.5*x[:, 70] < .9)),
          'Expected a precision reverse leg with valid prior command')
    gamma, prev = .415*x[:, 78], .30*x[:, 123]
    rate, predicted = envelope(gamma, prev, proposal)
    _, deterministic = envelope(gamma, prev, np.tanh(mean))
    _, centered = envelope(gamma, prev, np.zeros_like(proposal))
    return rate, predicted, deterministic, centered


def audit(folder, name, row):
    proto = load(folder/'protocol.json')
    check(row['spec'] == proto['trials'][name] and row['actor'] == proto['actor'] and
          row['actor'] and row['physical']['lpv_solves'] == 0 and not row['spec']['disable'],
          'Inconsistent discharge case')
    n = row['ticks']
    out = dict(actor=row['actor'], name=name, spec=row['spec'], ticks=n,
               passed=row['passed'], source=digest(folder/(name+'.index.json')),
               windows=0, raised=0, mean_raised=0, zero_raised=0, simultaneous=0, terminal=None)
    with open_prefix(folder, name) as base:
        with file(base, 'exec.csv').open() as f:
            rows = list(csv.DictReader(f))
        check(len(rows) == n+1 and all(int(v['tick']) == k for k, v in enumerate(rows)),
              'Changed physical clock')
        with file(base, 'obs.jsonl').open() as f:
            last = None
            for line in f:
                last = line
        end = json.loads(last)
        check(end['tick'] == n or (end['tick'] == n-1 and not row['passed']
              and row['physical']['final'] == 'Fault'), 'No terminal sensor frame')
        fault = (end['tick'] == n and end['stage_pre'] == 'LowerClear' and
                 end['cmd'].get('reason') == 'Docking corridor error')
        decisions = np.array([k for k in range(5, n, 5) if rows[k-1]['stage'] == 'LowerClear'], dtype=int)
        if not len(decisions):
            check(not fault or n % 5 == 0, 'Missing final proposal')
            if fault:
                out['terminal'] = describe(end, rows[-1])
            return out
        with np.load(file(base, 'shadow.npz'), allow_pickle=False) as z:
            ii = decisions//CONTROL
            check(str(z['actor_sha256']) == row['actor'] and
                  np.array_equal(z['tick'][ii], decisions), 'Wrong shadow history')
            x = z['observation'][ii].astype(float)
            selected = z['action'][ii, 1].astype(float)
            mean = z['mu'][ii, 1].astype(float)
    rates, path, noiseless, centered = screen(x, selected, mean)
    if row['spec']['sample'] is None:
        check(np.allclose(selected, np.tanh(mean), atol=2.e-6, rtol=0.), 'Unexpected noise')
    observed, matched = [], []
    for i, k in enumerate(decisions):
        used = min(CONTROL, n-int(k))
        acknowledged = rows[k:k+used]
        check(all(r['accepted'] == '1' for r in acknowledged), 'Missing rate receipt')
        measured = np.asarray([float(r['rate_cmd']) for r in acknowledged])
        matched.append(float(np.max(abs(rates[i, :used]-measured))))
        observed.extend(abs(path[i, j]-float(rows[k+j+1]['gamma'])) for j in range(used))
    check(max(matched) < 2.e-6, 'Reconstructed rate differs from accepted command')
    flag = np.any(abs(path) > LIMIT, axis=1)
    other = np.any(abs(noiseless) > LIMIT, axis=1)
    out.update(windows=len(decisions), raised=int(flag.sum()), mean_raised=int(other.sum()),
               zero_raised=int(np.sum(np.any(abs(centered) > LIMIT, axis=1))),
               simultaneous=int(np.sum(flag & other)), last=int(decisions[-1]),
               receipt_error=max(matched), observed_steps=len(observed), peak_error=float(max(observed)),
               commanded_peak=float(abs(path).max()), mean_peak=float(abs(noiseless).max()))
    if fault:
        check(not row['passed'], 'Invalid success with corridor fault')
        data = describe(end, rows[-1])
        data.update(start_gamma=float(x[-1, 78]*.415), prior_rate=float(x[-1, 123]*.30),
                    selected_rate=float(SCALE[1]*selected[-1]), mean_rate=float(SCALE[1]*np.tanh(mean[-1])),
                    projected=path[-1].tolist(), without_noise=noiseless[-1].tolist(),
                    zero_request=centered[-1].tolist(),
                    last_decision=int(decisions[-1]), lead_ticks=int(n-decisions[-1]))
        out['terminal'] = data
    return out


def describe(end, receipt):
    m = end['obs']
    dy = m['y']-end['supervisor']['dock_y']
    yaw, gamma = m['yaw'], m['gamma']
    check(receipt['accepted'] == '0' and end['cmd']['hold'] and
          (abs(dy) > .18 or abs(yaw) > .09 or abs(gamma) > LIMIT), 'Unexplained corridor fault')
    return dict(tick=end['tick'], dy=dy, yaw=yaw, gamma=gamma, hinge=abs(gamma) > LIMIT,
                physical=float(receipt['gamma']))


def work(job):
    root, label, folder, k, row = job
    return label+'/'+k, dict(audit(folder, k, row), path=str(folder.relative_to(root)))


def tasks(book, nominal, deploy):
    root = book.parent
    neutral = root/'neutral'
    seal = load(neutral/'sealed.json')
    if deploy:
        main, plan = grid(book, root/'confirm', nominal)
        for a, values in main.items():
            if a != 'reference':
                for k, r in values.items():
                    yield root, a, root/'confirm'/k[:2]/a, k, r
        for s, actor in seal['seeds'].items():
            folder = neutral/'test'/s
            results = load(folder/'evaluation.json')
            check(set(results) == set(plan['groups']['unseen']), 'Incomplete A3 held-out panel')
            for k, r in results.items():
                check(r['spec'] == plan['planned'][k] and r['actor'] == actor, 'Wrong paired deployment')
                yield root, 'A3'+s, folder, k, r
    else:
        for s, seq in seal['steps'].items():
            for step in seq:
                i = step['number']
                if i < 5:
                    continue
                a = neutral/step['train']
                b = book/load(book/s/'adaptive'/f'save{i:02}'/'step.json')['train']
                left, right = [load(p/'evaluation.json') for p in (a, b)]
                check(len(left) == 16 and left.keys() == right.keys(), 'Missing unshaped cases')
                for k, r in left.items():
                    check(r['spec'] == right[k]['spec'] and r['spec']['sample'] is not None and
                          r['spec']['medium'] in ('sand','rock'), 'Unmatched exploration')
                    yield root, f'A3{s}/{i:02}', a, k, r
                    yield root, f'adaptive{s}/{i:02}', b, k, right[k]


def report(book, nominal, deploy, workers):
    root = book.parent
    previous = root/'clearance-known.json'
    signature = digest(Path(__file__))
    if deploy:
        check(load(previous)['script'] == signature, 'Changed screening method')
        target = root/'diagnostics/clearance.json'
    else:
        check(not (root/'confirm').exists(), 'Known records must be analyzed before deployment')
        target = previous
    items = list(tasks(book, nominal, deploy))
    with ProcessPoolExecutor(workers) as pool:
        cases = dict(pool.map(work, items))
    check(len(cases) == len(items), 'Duplicate labels')
    record_once(target, dict(script=signature, cases=cases, threshold_rad=LIMIT, horizon_ms=50,
                             earlier=digest(previous) if deploy else None,
                             seal=digest(root/'neutral/sealed.json')))
    failures = [k for k, v in cases.items() if v['terminal'] is not None]
    print('Cases',len(cases),'with windows',sum(v['windows']>0 for v in cases.values()),
          'corridor stops',failures)


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('book',type=Path)
    cli.add_argument('nominal',type=Path)
    cli.add_argument('--deployment',action='store_true')
    cli.add_argument('--jobs',type=int,default=4)
    args = cli.parse_args()
    report(args.book, args.nominal, args.deployment, args.jobs)
