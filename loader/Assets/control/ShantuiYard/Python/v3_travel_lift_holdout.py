"""Blocked, offline validation of lift hints on the development population.

Remove every policy with the held-out physical assignment, not a single
trajectory. These are prediction errors on recorded inputs, not outcomes of
actions. The 48 groups share the same scene and motion templates.
"""
import argparse
import json
from pathlib import Path

import numpy as np

from v3_collect import write
from v3_trace import check
from v3_travel_lift_fit import (causal_design, center, equilibrium_offset,
                                lift_window, read, solve)
from v3_travel_report import csv_rows


def cohort(peak, rise):
    if peak > 2.:
        return 'severe'
    if peak <= .1:
        return 'small'
    return 'rise' if rise else 'other'


def trajectories(root):
    stats = read(root/'lift/fit.json')
    for trial in stats['trials']:
        path = root/trial['source']
        record = read(path.parent/'evaluation.json')[path.name]
        ident = json.dumps(record['spec'], sort_keys=True)
        ticks, x, error = lift_window(path.parent, path.name, record)
        ii = ticks[ticks % 5 == 0]
        h = causal_design(x)[ii//5]
        y = center(error, ii-ticks[0])
        peak_id = int(abs(error).argmax())
        peak = int(ticks[peak_id])
        check(trial['peak_mm'] == abs(error[peak_id]) and len(h) == trial['frames'],
              'Changed development population')
        yield ident, trial, h, y, ii, peak, float(error[peak_id])


def folds(labels):
    keys, ids = np.unique(labels, return_inverse=True)
    for j in range(len(keys)):
        yield np.flatnonzero(ids != j), np.flatnonzero(ids == j)


def metrics(residual, importance):
    return float(np.sqrt(np.average(residual**2, weights=importance)))


def report(root, nominal, output):
    plan = read(root/'lift/plan.json')
    from v3_travel_run import digest
    check(digest(nominal) == plan['nominal'] and digest(root/'lift/fit.json') == plan['fit'],
          'Wrong fit or nominal')
    rows = list(trajectories(root))
    labels = [r[0] for r in rows]
    check(len(rows) == 288 and len(set(labels)) == 48, 'Changed grouped data')
    result, actual, forecast, same, mask = [], [], [], [], []
    for fold, (train, test) in enumerate(folds(labels)):
        check(len(train) == 282 and len(test) == 6 and
              not ({labels[i] for i in train} & {labels[i] for i in test}), 'Overlap in calibration')
        x = np.concatenate([rows[i][2] for i in train])
        y = np.concatenate([rows[i][3] for i in train])
        w = solve(x, y)
        for j in test:
            _, t, xj, yj, ij, k, delta = rows[j]
            predicted = equilibrium_offset(xj, w)
            trained = equilibrium_offset(xj, np.array(plan['methods']['fit'], np.float32))
            check(float(trained.max()) == t['peak_prediction_mm'], 'Changed fitted trajectory')
            actual.append(yj)
            forecast.append(predicted)
            same.append(trained)
            mask.append(xj.any(axis=(1, 2)))
            lead = k-ij
            idx = (lead >= 5) & (lead <= 37)
            peak = t['peak_mm']
            result.append(dict(fold=fold, source=t['source'], has_rise=t['has_rise'],
                               stratum=cohort(peak, t['has_rise']), peak_tick=k, residual_mm=delta,
                               active=t['active'], hint_fitted_mm=t['peak_prediction_mm'],
                               hint_held_out_mm=float(predicted.max()),
                               before_fitted_mm=float(trained[idx].max()) if idx.any() else None,
                               before_held_out_mm=float(predicted[idx].max()) if idx.any() else None))
    use = np.concatenate(mask)
    target = np.concatenate(actual)[use]
    wt = 1.+6.*np.minimum(1., abs(target))**2
    errors = {}
    for name, estimate in [('zero', np.zeros_like(target)), ('fit', np.concatenate(same)[use]),
                           ('held_out', np.concatenate(forecast)[use])]:
        errors[name] = dict(rms_mm=metrics(target-estimate, None), weighted_mm=metrics(target-estimate, wt))
    counts = {}
    for label in ('small', 'other', 'rise', 'severe'):
        chosen = [r for r in result if r['stratum'] == label]
        counts[label] = dict(n=len(chosen), groups=len(set(r['fold'] for r in chosen)),
                             positive=sum(r['hint_held_out_mm'] > 0 for r in chosen),
                             large=sum(r['hint_held_out_mm'] > .5 for r in chosen))
    output.mkdir(exist_ok=False)
    csv_rows(output/'blocked.csv', result)
    write(output/'summary.json', dict(active=int(use.sum()), scores=errors, strata=counts,
                                      assignments=len(set(labels))))


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('root', type=Path)
    cli.add_argument('nominal', type=Path)
    cli.add_argument('output', type=Path)
    args = cli.parse_args()
    report(args.root, args.nominal, args.output)
