"""Forensic timeline of contiguous electric steering interventions.

Restrict this audit to the neural controller's 100 Hz drive stream. The
reference controller does not log the same point in the actuator chain.
Runs include every accepted action, even on failed or truncated attempts.
"""
import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from v3_cycle_archive import open_prefix
from v3_cycle_replay import arrays, load
from v3_cycle_run import digest
from v3_cycle_testbench import grid
from v3_cycle_train import record_once
from v3_dataset import check
from v3_drive_audit import intervention
from v3_travel_capacity import runs


def describe(stage, signals, target, blocked, windup):
    """One run can include target clamps, hinges blocked, or both in succession.

    The sum of absolute requested rates times dt is exposure to requested
    steering. It is not an estimate of the angle displaced by an intervention.
    """
    n = len(stage)
    check(n > 0 and signals.shape == (n, 5) and np.isfinite(signals).all()
          and all(m.dtype == bool and m.shape == (n,) for m in (target, blocked, windup)),
          'Invalid steering evidence')
    gamma, rate, speed, lip, heel = signals.T
    affected = target | blocked | windup
    spans = runs(affected)
    longest = max([j-i for i, j in spans], default=0)
    summary = dict(steps=n, gamma_peak_rad=float(abs(gamma).max()),
                   corrected_steps=int(affected.sum()), longest_steps=int(longest),
                   by_stage=dict(Counter(np.asarray(stage)[affected].tolist())),
                   runs=len(spans), worst=None)
    if spans:
        i, j = next((int(a), int(b)) for a, b in spans if b-a == longest)
        start = max(0, i-100)
        w = slice(i, j)
        summary['worst'] = dict(
            first=i, last=j-1, first_stage=stage[i], last_stage=stage[j-1],
            clamp=int(target[w].sum()), block=int(blocked[w].sum()), windup=int(windup[w].sum()),
            outward_steps=int((gamma[w]*rate[w] > 0.).sum()),
            requested_abs_rad=float(np.abs(rate[w]).sum()*.01),
            speed_abs_mean_mps=float(abs(speed[w]).mean()), gamma_peak_rad=float(abs(gamma[w]).max()),
            pre_steps=i-start,
            # Height variability in the preceding second. Neither is a
            # measurement of pitch alone. Never compute a range on future data.
            pre_lip_span_mm=float(1000.*np.ptp(lip[start:i])) if i > start else None,
            pre_heel_span_mm=float(1000.*np.ptp(heel[start:i])) if i > start else None)
    return summary


def audit(folder, name, report):
    protocol = load(folder/'protocol.json')
    check(protocol['actor'] == report['actor'] and protocol['trials'][name] == report['spec']
          and report['name'] == name and report['ticks'] > 0, 'Wrong steering assignment')
    if protocol['teacher']:
        check(report['drive'] is None, 'Unexpected teacher drive audit')
        return None
    with open_prefix(folder, name) as p:
        rows, sent, d, shadow = arrays(p, protocol, report['spec'])
    n = len(sent)
    info = report['drive']
    check(n == info['steps'] == report['ticks'] and all(
          int(d[k].sum()) == info[k] for k in ('hinge_block', 'target_clamp', 'windup_clamp'))
          and info['drive_guard'] == int(intervention(d).sum()), 'Changed drive record')
    stage = [r['stage_pre'] for r in rows[:n]]
    check(dict(Counter(stage)) == info['stage_steps'], 'Changed stage sequence')
    signals = np.array([(r['obs']['gamma'], w, r['obs']['speed'], r['obs']['lip_height'],
                         r['obs']['heel_height']) for r, w in zip(rows, sent[:, 1])])
    result = describe(stage, signals, d['target_clamp'], d['hinge_block'], d['windup_clamp'])
    dock = np.asarray(stage)[::5] == 'EnterDock'
    x = shadow['observation'][:len(dock)][dock]
    result['dock_lateral_abs_peak_m'] = float(abs(.4*x[:, 64]).max()) if len(x) else None
    result['dock_reference_abs_peak_rad'] = float(abs(.415*x[:, 4]).max()) if len(x) else None
    return result


def _one(task):
    label, folder, name, report = task
    return label, name, audit(folder, name, report)


def summarize(book, test, nominal, out, jobs=4):
    check(jobs > 0, 'Expected at least one process')
    panel, _ = grid(book, test, nominal)
    tasks = [(arm, test/k[:2]/arm, k, row) for arm, cells in panel.items()
             for k, row in cells.items()]
    entries = {}
    with ProcessPoolExecutor(max_workers=jobs) as pool:
        for arm, name, result in pool.map(_one, tasks):
            entries.setdefault(arm, {})[name] = result
    check(all(set(entries[arm]) == set(panel[arm]) for arm in panel), 'Incomplete steering panel')
    record_once(out, dict(period_s=.01, seal=digest(test/'sealed.json'), traces=entries))


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    for key in ('book', 'test', 'nominal', 'out'):
        cli.add_argument(key, type=Path)
    cli.add_argument('--jobs', type=int, default=4)
    a = cli.parse_args()
    summarize(a.book, a.test, a.nominal, a.out, a.jobs)
