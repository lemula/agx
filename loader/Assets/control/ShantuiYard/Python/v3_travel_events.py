"""Attribute guard events at fixed states, without claiming a counterfactual drive.

Clone the command adapter immediately *before* each 20 Hz decision. Substitute
tanh(mu) for that sample, hold the observed sensor sequence fixed for at most
five 100 Hz frames, and discard the clone. Report the upper adapter only for
this substitution. No synthetic command is sent to a simulation.
"""
from argparse import ArgumentParser
from collections import Counter
from copy import copy
import json
from pathlib import Path

import numpy as np

from v3_collect import write
from v3_drive_audit import intervention
from v3_trace import ACT, DELTA, check
from v3_travel_data import TravelRamp, load
from v3_travel_followup import STUDIES, check_plan
from v3_travel_report import csv_rows, posture_trace
from v3_travel_run import digest
from v3_travel_stress import ARMS, actor, check_groups


def event_counts(e, group, key, *, speed_pairs=None):
    check(e.spec['mode'] == 'policy' and e.drive is not None, 'Need four-channel actuator evidence')
    lower = intervention(e.drive)
    result = Counter(steps=len(e.ticks), decisions=0, combined=0, combined_outside=0,
                     upper=0, lock=0, outside=0, rate_bound=0, opposite=0, slew=0,
                     mean_outside=0, sample_only=0, mean_only=0, both=0, lower=0,
                     mean_lock=0, changed_lock=0)
    for name in ACT:
        result[name] = 0
    events = []
    adapter = TravelRamp('policy')
    check(len(e.ticks) and e.ticks[0] > 0 and e.ticks[0] % 5 == 0, 'Need a complete decision prefix')
    for j, k in enumerate(e.ticks):
        row = e.rows[k]
        if adapter.tick is not None and k != adapter.tick+1:
            check(e.spec['course'] == 'circuit' and row['travel']['start'] == k, 'Unexpected break')
            adapter = TravelRamp('policy')
        stage, path, m = row['stage_pre'], row['path_pre'], row['obs']
        args = (1 if path['forward'] else -1, path['speed_limit'], (m['lift'], m['curl']))
        actual = expected = None
        if k % 5 == 0:
            result['decisions'] += 1
            shadow = copy(adapter)
            last = e.sent[k-1].copy()
            actual = e.shadow['action'][k//5]
            expected = np.tanh(e.shadow['mu'][k//5])
        out, audit = adapter.step(k, e.sent[k-1], actual, *args)
        last, probe = shadow.step(k, last, expected, *args)
        check(abs(out-e.sent[k]).max() <= 2.e-6 and audit['lock'] == row['travel']['lock'],
              'Realized command or interlock mismatch')
        lock = audit['lock']
        if speed_pairs is not None:
            speed_pairs.append((out[0], last[0], audit['raw'][0], probe['raw'][0], lock, probe['lock']))
        mask = e.delta[j] > .01
        original = bool(mask.any())
        outside = original and not lock
        mean = (not probe['lock']) and bool((np.abs(probe['raw']-last)/(DELTA*5.) > .01).any())
        if e.spec['sample'] is None:
            check(np.max(abs(last-out)) < 1.e-8 and mean == outside, 'Unexpected noise-free change')
        result.update(upper=int(original), lock=int(lock), outside=int(outside),
                      combined=int(original or lower[k]), lower=int(lower[k]),
                      combined_outside=int((original or lower[k]) and not lock),
                      mean_outside=int(mean), mean_lock=int(probe['lock']),
                      changed_lock=int(lock != probe['lock']),
                      sample_only=int(outside and not mean), mean_only=int(mean and not outside),
                      both=int(outside and mean))
        if outside:
            for name, hit in zip(ACT, mask):
                result[name] += int(hit)
            result['rate_bound'] += int(mask[1] and abs(audit['ramp'][1]) > .28)
            result['opposite'] += int(audit['opposite'])
            result['slew'] += int(audit['slew'])
        if original or mean or lower[k] or lock:
            events.append(dict(group=group, trial=key, stage=stage, tick=int(k), lock=lock,
                               upper=original, lower=bool(lower[k]), mean_outside=mean,
                               mean_lock=probe['lock'], opposite=audit['opposite'], slew=audit['slew'],
                               channels=' '.join(c for c, hit in zip(ACT, mask) if hit),
                               raw_v=audit['raw'][0], sent_v=out[0], raw_rate=audit['raw'][1],
                               sent_rate=out[1], max_delta_pct=100.*float(e.delta[j].max())))
    return result, events


def sources(root):
    yield 'validation/policy', root/'selected/actor.npz'
    yield 'validation/circuit', root/'selected/actor.npz'
    yield 'replaySelected', root/'selected/actor.npz'
    for label in ARMS:
        yield 'robustness/'+label, actor(root, label)
    for label, (ref, _, _) in STUDIES.items():
        yield 'reverse/'+label, root/ref/'actor.npz'


def calculate(folder, actor_path, nominal, group):
    p = json.loads((folder/'protocol.json').read_text())
    audit = json.loads((folder/'evaluation.json').read_text())
    check(p['actor_sha256'] == digest(actor_path) and p['nominal_sha256'] == digest(nominal)
          and set(audit) == set(p['trials']), 'Changed events group')
    events, section, details, total = [], [], {}, Counter()
    for key in p['trials']:
        e = load(folder, key, actor_path, nominal)
        stats, info = event_counts(e, group, key)
        ref = audit[key]
        check(stats['steps'] == ref['steps'] and stats['upper'] == ref['corrections']['any_over_1pct']
              and stats['outside'] == ref['corrections']['outside_lock_over_1pct']
              and stats['combined'] == ref['drive']['combined']
              and stats['combined_outside'] == ref['drive']['combined_outside'],
              'Events disagree with primary measures')
        details[key] = dict(stats)
        if group == 'validation/circuit' and key == 'c7':
            for k in range(7770, 7811):
                section.append(dict(tick=k, raw=e.rows[k]['travel']['raw'][1], sent=e.sent[k, 1]))
        total.update(stats)
        events.extend(info)
    print(group, total['outside'], total['sample_only'], total['both'], total['mean_only'], flush=True)
    return dict(total=dict(total), details=details), events, section


def posture_profiles(root):
    """Retain full resolution on the paired drift case and three tracking outliers."""
    rows = []
    for folder, key in [('holdBefore', 'b2e11'), ('holdAfter', 'b2e11'),
                        ('replaySelected', 'b0e10'), ('robustness/noResidual', 'w4'),
                        ('robustness/noModulation', 'w5')]:
        base = root/folder
        r = json.loads((base/'evaluation.json').read_text())[key]
        ticks, error, targets, tracking, forces = posture_trace(base, key, r)
        for i, tick in enumerate(ticks):
            rows.append(dict(group=folder, trial=key, tick=int(tick), elapsed_s=(tick-ticks[0])*.01,
                             lift_error_mm=error[i, 0], lift_ref_mm=targets[i, 0],
                             lift_tracking_mm=tracking[i, 0], lift_force_n=max(forces[i, :2]),
                             curl_error_mm=error[i, 1], curl_ref_mm=targets[i, 1],
                             curl_tracking_mm=tracking[i, 1], curl_force_n=forces[i, 2]))
    return rows


def report(root, nominal, target):
    check_groups(root, nominal)
    check_plan(root, nominal)
    summary, events, trace = {}, [], []
    for key, path in sources(root):
        summary[key], group, detail = calculate(root/key, path, nominal, key)
        events.extend(group)
        trace.extend(detail)
    target.mkdir(exist_ok=False, parents=True)
    write(target/'summary.json', summary)
    csv_rows(target/'events.csv', events)
    csv_rows(target/'c7.csv', trace)
    csv_rows(target/'posture.csv', posture_profiles(root))


if __name__ == '__main__':
    cli = ArgumentParser(description=__doc__)
    for key in ('root', 'nominal', 'target'):
        cli.add_argument(key, type=Path)
    opts = cli.parse_args()
    report(opts.root, opts.nominal, opts.target)
