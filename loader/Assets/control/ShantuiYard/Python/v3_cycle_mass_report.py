"""Paired physical outcomes and fixed-history checks for the post hoc mass readout.

Physical comparisons use independent deployments. A replay on the original
history isolates action changes but supplies no counterfactual physical outcome.
"""
import argparse
from concurrent.futures import ProcessPoolExecutor
import csv
import io
from pathlib import Path

import numpy as np

from v3_cycle_archive import open_prefix
from v3_cycle_contrast import contrast
from v3_cycle_diagnostics import flat
from v3_cycle_factor import first_shift, metrics
from v3_cycle_mass_head import VARIANTS
from v3_cycle_mass_panel import arm_path, closure, verified
from v3_cycle_material import _SCALE, _trial
from v3_cycle_replay import load
from v3_cycle_run import CycleActor, digest, HELD_OUT
from v3_cycle_train import record_once
from v3_cycle_weighing import sample, THRESHOLD
from v3_dataset import check

SCREENS = ('estimate', 'mean', 'minimum', 'screen')
WINDOWS = ('first', 'half', 'second', 'cross', 'tail')


def outcomes(rows):
    """Retain interruptions and distinguish missing weighing from a negative screen."""
    report = metrics(rows)
    values = [w for w in map(sample, rows) if w is not None]
    low = [w for w in values if w['estimate'] < THRESHOLD]
    stop = [r for r in rows if r['reason'] == 'Insufficient load from lift-force estimate']
    check(all(not r['passed'] and r['physical']['estimate_kg'] < THRESHOLD for r in stop),
          'Contradictory estimate stop')
    report.update(weighed=len(values), missing=len(rows)-len(values), low=len(low), stopped=len(stop),
                  low_only=sum(w['screen'] >= THRESHOLD for w in low),
                  low_reference=sum(w['screen'] < THRESHOLD for w in values),
                  tipped=sum(r['physical']['tipped'] for r in rows),
                  parked=sum(r['physical']['parked'] for r in rows),
                  overload=sum(r['physical']['peak_overload_ticks'] > 0 for r in rows),
                  with_motor=sum(r['drive']['with_motor_outside'] for r in rows))
    for f in SCREENS:
        report[f+'_kg'] = float(np.mean([w[f] for w in values])) if values else None
    return report


def indices(obs, limit, ticks):
    """Active decisions until the start of withdrawal, including its triggering sample."""
    check(obs.ndim == 2 and obs.shape[1] == 160 and np.isfinite(obs).all() and
          0 < ticks and len(obs)*5 >= ticks and np.isin(obs[:, 120], [0., 1.]).all(),
          'Bad observation clock')
    terminal = ticks-1 if limit is None else limit
    check(0 <= terminal <= ticks, 'Breakout timestamp out of range')
    idx = np.flatnonzero(obs[:, 120]*(np.arange(len(obs))*5 <= min(ticks-1, terminal)))
    if len(idx):
        check(np.all(np.diff(idx) == 1) and np.all(obs[:idx[-1]+1,118:120] == 0.),
              'Missing contact or access to payload')
    choices = {}
    for k, j in [('first',0), ('half',10), ('second',20)]:
        choices[k] = idx[j:j+1]
    choices['cross'] = idx[obs[idx, 97]*1.25 >= .60][:1]
    choices['tail'] = (idx[-10:] if len(idx) >= 10 and limit is not None and
                       0 <= limit-5*idx[-1] < 5 else idx[:0])
    return choices


def average(series, slots):
    return {k:float(np.mean(series[v])) if len(v) else None for k,v in slots.items()}


def history(series, row, models, coefficient):
    """Recompute all three heads on exactly one observation stream through contact."""
    obs = series['obs']
    tick = (row['physical'].get('breakout') or {}).get('tick')
    slots = indices(obs, tick, row['ticks'])
    end = max((int(a[-1]) for a in slots.values() if len(a)), default=-1)
    weight = np.asarray(coefficient['coefficients'])
    shifts = {}
    if end >= 0:
        results = {}
        for label, model in models.items():
            model.reset()
            action, goal, estimated = [], [], []
            for x in obs[:end+1]:
                action.append(model.step(x))
                goal.append(model.goal)
                if label == 'original':
                    estimated.append(float(model.hidden@weight+coefficient['intercept']))
            results[label] = np.array(action), np.array(goal)
            if label == 'original':
                check(np.array_equal(results[label][0], series['action'][:end+1]) and
                      np.max(abs(results[label][1]-series['goals'][:end+1,1])) < 2.e-7,
                      'Original action replay differs')
                shifts['predicted_kg'] = average(np.asarray(estimated), slots)
        a, u = results['level']
        b, v = results['response']
        shifts['goal_difference_mm'] = average((v-u)*1000., slots)
        effects = (b.astype(float)-a.astype(float))*_SCALE
        shifts['mean_action_difference_si'] = {
            k:effects[j].mean(0).tolist() if len(j) else None for k,j in slots.items()}
        shifts['peak_action_difference_si'] = abs(effects[:end+1]).max(0).tolist()
        shifts['action_difference_before_active'] = bool(np.any(effects[:slots['first'][0]]))
    return shifts or None


def one(inputs):
    book, root, nominal, seed, name, rows, coefficients = inputs
    models, series, goals = {}, {}, {}
    for mode in VARIANTS:
        label = mode+seed
        row = rows[mode]
        actor = arm_path(book, root, label)
        with open_prefix(root/'test'/label, name) as prefix:
            data = _trial(prefix)
        check(data['identity'] == (digest(nominal), digest(actor), -1) and
              row['actor'] == digest(actor) and len(data['cmd']) == row['ticks'], 'Wrong history')
        series[mode] = data
        models[mode] = CycleActor(actor, digest(nominal))
        stop = (row['physical'].get('breakout') or {}).get('tick')
        slots = indices(data['obs'], stop, row['ticks'])
        goals[mode] = average(data['goals'][:,1], slots)
    prefix = {m:first_shift(series[m], series['response']) for m in ('original', 'level')}
    shadow = history(series['original'], rows['original'], models, coefficients)
    return dict(seed=seed, template=name, goals_m=goals, shift=prefix, original_replay=shadow)


def comparisons(panel, design):
    check(set(panel) == set(VARIANTS), 'Missing study arm')
    sources = set(panel['original'])
    check(sources and all(set(v) == sources for v in panel.values()), 'Incomplete seed triplets')
    for data in panel.values():
        for rows in data.values():
            check(set(rows) == set(design['test']) and all(r['spec'] == design['test'][k]
                  for k,r in rows.items()), 'Incomplete study panel')
    output = {}
    for key in ('primary', 'secondary'):
        comparator, treatment = design[key]
        output[key] = contrast(panel[comparator], panel[treatment], cluster=design['cluster'],
                               bootstrap=design['bootstrap'], seed=design['resampling'])
    by_arm = {}
    for name, data in panel.items():
        obs = [r for s in sorted(data) for r in data[s].values()]
        totals = dict(all=outcomes(obs))
        for medium in sorted(HELD_OUT):
            totals[medium] = outcomes([r for r in obs if r['spec']['medium'] == medium])
        by_arm[name] = totals
    return dict(**output, ledger=by_arm)


def write_table(dest, records):
    stream = io.StringIO(newline='')
    writer = csv.DictWriter(stream, list(records[0]))
    writer.writeheader()
    writer.writerows(records)
    payload = stream.getvalue().encode('utf-8')
    if not dest.exists():
        with dest.open('xb') as f:
            f.write(payload)
    check(dest.read_bytes() == payload, 'Different trial table')
    return digest(dest)


def summarize(book, nominal, root, jobs=3):
    plan, seal = closure(book, nominal, root)
    check(jobs > 0, 'Worker count must be positive')
    eligible = seal['seeds']
    trained = load(root/'fit.json')
    proof, tasks, records = {}, [], []
    panel = {m:{} for m in VARIANTS}
    result = dict(post_hoc=True, seal=digest(root/'sealed.json'), seeds=eligible,
                  plan=digest(root/'plan.json'), evidence=proof, physical=None, diagnostics=[])
    for s in eligible:
        for mode in VARIANTS:
            label = mode+s
            rows, proof[label] = verified(book, nominal, root, plan, 'test', label)
            panel[mode][s] = rows
            for k,r in sorted(rows.items()):
                observation = flat(label, plan['cluster'][k], r, 155.)
                records.append(dict(observation, index_sha256=proof[label]['archives'][k]))
        for k in sorted(plan['test']):
            triplet = {m:panel[m][s][k] for m in VARIANTS}
            tasks.append((book, root, nominal, s, k, triplet, trained['seeds'][s]))
    check(len(records) == len(seal['order']) == 3*len(tasks), 'Incomplete follow-up study')
    if eligible:
        result['table'] = write_table(root/'rollouts.csv', records)
        result['physical'] = comparisons(panel, plan)
        with ProcessPoolExecutor(jobs) as pool:
            result['diagnostics'] = list(pool.map(one, tasks))
        for key in ('primary', 'secondary'):
            print(key, result['physical'][key]['paired']['qeff_diff_tph'])
    record_once(root/'report.json', result)
    print('Complete triplets', len(tasks), 'seeds', eligible)
    return result


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    for key in ('book', 'nominal', 'root'):
        cli.add_argument(key, type=Path)
    cli.add_argument('--jobs', type=int, default=3)
    opt = cli.parse_args()
    summarize(opt.book, opt.nominal, opt.root, opt.jobs)
