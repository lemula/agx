"""Measured and simulated speed histories at the same terminal sample.

Independent post-run analysis of the frozen primary assessment and LPV.
The speed test below excludes pose spread and command intention. Never
replace the actual release rule or the original stop/allocation verdict.
"""
import argparse
import csv
import json
from pathlib import Path

import numpy as np

from v3_collect import write
from v3_trace import check
from v3_travel_report import csv_rows, read
from v3_travel_run import digest
from v3_travel_suite import ARMS, verify


def tail(valid):
    """Count consecutive true samples ending at release, including release."""
    bad = np.flatnonzero(~np.asarray(valid, dtype=bool))
    return len(valid)-1-int(bad[-1]) if len(bad) else len(valid)


def diagnostic(window):
    a = np.abs(np.asarray(window, dtype=float))
    check(a.ndim == 2 and a.shape[1] == 4 and len(a) >= 26 and np.isfinite(a).all(),
          'Need complete measured, chassis and wheel histories')
    # IndoorRig uses wheels 2+3, ProfileScanner uses all wheels. The
    # estimator and independent measurement may disagree during a turn.
    measured, input_wheel, chassis, wheel = a.T
    measured_n = tail((measured < .025) & (input_wheel < .035))
    truth_n = tail((chassis < .025) & (wheel < .035))
    return dict(input_samples=measured_n, truth_samples=truth_n, final_speed=float(chassis[-1]),
                input_peak_26=float(measured[-26:].max()), truth_peak_26=float(chassis[-26:].max()),
                input_only_26=measured_n >= 26 > truth_n, truth_only_26=truth_n >= 26 > measured_n,
                wheel_peak_26=float(wheel[-26:].max()), input_wheel_peak_26=float(input_wheel[-26:].max()),
                final_wheel=float(wheel[-1]))


def profiles(base, key, entry):
    records = []
    with (base/(key+'.exec.csv')).open() as file, (base/(key+'.obs.jsonl')).open() as obs:
        for i, (row, line) in enumerate(zip(csv.DictReader(file), obs)):
            if i > entry['legs'][-1]['tick']:
                break
            if i < entry['legs'][0]['start_tick']:
                continue
            sensor = json.loads(line)
            m = sensor['obs']
            check(sensor['tick'] == int(row['tick']) == i and
                  all(abs(m[k]-float(row[k])) < 1.e-6 for k in ('gamma', 'lift', 'curl')),
                  'Mismatched speed logs')
            records.append((m['speed'], m['wheel_speed'], float(row['speed']), float(row['wheel_speed'])))
    details = []
    for leg in entry['legs']:
        origin = entry['legs'][0]['start_tick']
        span = records[leg['start_tick']-origin:leg['tick']+1-origin]
        check(len(span) == leg['tick']+1-leg['start_tick'], 'Missing terminal speed')
        values = diagnostic(span)
        check((values['truth_samples'] >= 26) == leg['truth_stable'] and
              [values['truth_peak_26'], values['wheel_peak_26']] == leg['max_speed_26_mps'],
              'Different independent stop criterion')
        tag = 'empty' if entry['spec']['course'] != 'haul' else ('approach' if leg['forward'] else 'withdraw')
        details.append(dict(case=key, leg=leg['index'], tick=leg['tick'], category=tag,
                            forward=leg['forward'], accepted=entry['passed'], **values))
    return details


def report(root, nominal, output):
    verify(root)
    summary, rows = {}, []
    for label in ('policy', 'lpv'):
        base = root/'validation'/label
        _, role, design = ARMS[label]
        p, ledger = read(base, design, role)
        check(p['nominal_sha256'] == digest(nominal), 'Mismatched calibration')
        arm = summary[label] = {}
        part = [dict(model=label, **q) for key, r in ledger.items() for q in profiles(base, key, r)]
        for group in ('empty', 'withdraw', 'approach'):
            cases = [v for v in part if v['category'] == group]
            n = [q['truth_samples'] for q in cases]
            arm[group] = dict(n=len(cases), truth_windows={str(k): sum(t >= k for t in n)
                                                         for k in (1, 6, 16, 21, 26, 36)},
                              range_samples=[min(n), max(n)], observed=sum(q['input_samples'] >= 26 for q in cases),
                              input_only=sum(q['input_only_26'] for q in cases),
                              truth_only=sum(q['truth_only_26'] for q in cases),
                              maximum_final_speed=max(q['final_speed'] for q in cases))
        rows.extend(part)
    output.mkdir(parents=True, exist_ok=False)
    write(output/'summary.json', summary)
    csv_rows(output/'windows.csv', rows)


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    for name in ('root', 'nominal', 'output'):
        cli.add_argument(name, type=Path)
    args = cli.parse_args()
    report(args.root, args.nominal, args.output)
