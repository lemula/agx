"""Verify one pre-assigned batch and reconstruct the on-policy samples from raw logs."""
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from v3_cycle_run import digest, write, identity, trial, HELD_OUT
from v3_cycle_archive import open_prefix
from v3_cycle_replay import evaluate, load, file
from v3_dataset import check

TRAIN_FIELDS = ('observation', 'z', 'mu', 'logp', 'rise', 'mask', 'log_std', 'goals')


class ProcessExitError(ValueError):
    """Full evidence exists but the editor did not report its expected exit."""


def training_steps(report, ticks):
    """Keep a sampled action rejected at a decision boundary, never a terminal hold."""
    if not report['exit_ok']:
        raise ProcessExitError('Unexpected process exit: quarantine before any gradient update')
    n = report['decisions']
    if (report['physical']['final'] == 'Fault' and not report['course_pass'] and
            len(ticks) == n+1 and ticks[n] == report['ticks']):
        n += 1
    check(np.array_equal(ticks[:n], np.arange(n)*5), 'Missing sampled proposal')
    return n


def _audit(item):
    folder, name, actor, nominal, samples = item
    with open_prefix(folder, name) as prefix:
        if actor is None:
            from v3_cycle_reference import evaluate as reference
            report = reference(prefix, nominal)
        else:
            report = evaluate(prefix, actor, nominal)
        with np.load(file(prefix, 'shadow.npz'), allow_pickle=False) as table:
            n = report['decisions']
            data = None
            if samples:
                used = training_steps(report, table['tick'])
                data = {key: table[key][:used].copy() for key in TRAIN_FIELDS}
            if 'inference_ms' in table and n:
                times = table['inference_ms'][:n]
                report['inference'] = dict(median_ms=float(np.median(times)),
                                            p99_ms=float(np.quantile(times, .99)), max_ms=float(max(times)))
    return name, report, data


def check_train(protocol):
    trials = protocol['trials']
    check(len(trials) == 16 and len(set(t['sample'] for t in trials.values())) == 16 and
          protocol['role'] == 'train' and not protocol['teacher'], 'Require 16 sampled training episodes')
    for key, t in trials.items():
        expected = trial(t['program'], t['medium'], t['height'], t['seed'],
                         sample=t['sample'], spawn=t['spawn'])
        check(t == expected and t['sample'] is not None and t['medium'] not in HELD_OUT,
              'Non-training trial '+key)


def assess(folder, actor, nominal, jobs=4, samples=False):
    """Never consume external reward tables. Refuse stale or incomplete draws."""
    folder = Path(folder)
    p = load(folder/'protocol.json')
    check(p['code'] == identity() and p['actor'] == (digest(actor) if actor else None)
          and p['teacher'] == (actor is None) and p['nominal'] == digest(nominal) and
          p['max_ticks'] == 15500 and p['rate_hz'] == 20 and p['trials'], 'Changed batch')
    if samples:
        check_train(p)
    items = [(folder, name, actor, nominal, samples) for name in p['trials']]
    if jobs > 1:
        with ProcessPoolExecutor(max_workers=min(len(items), jobs)) as group:
            results = list(group.map(_audit, items))
    else:
        results = list(map(_audit, items))
    reports = {k: r for k, r, _ in results}
    for k, r in reports.items():
        check(r['name'] == k and r['spec'] == p['trials'][k] and r['scope'] == p['scope'] and
              r['actor'] == p['actor'], 'Evidence assignment')
    path = folder/'evaluation.json'
    if path.exists():
        check(load(path) == reports, 'Changed replay results')
    else:
        write(path, reports)
    print('Audit', folder.name, sum(t['course_pass'] for t in reports.values()), '/', len(reports),
          'issues:', [(k, t['reason'][:110]) for k, t in reports.items() if not t['course_pass']], flush=True)
    return reports, {k: arr for k, _, arr in results} if samples else None
