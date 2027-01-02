"""Matched high-heap speed-only transfer. Keep data, assignments and failures separate."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from math import fsum
from pathlib import Path

import numpy as np

from v3_cycle_conditional_report import one as matched
from v3_cycle_guard_profile import one as guard_record, totals
from v3_cycle_interactions import verified
from v3_cycle_replay import load
from v3_cycle_run import digest, run_group, write
from v3_cycle_speed_plan import design_transfer
from v3_cycle_stress import all_cases, weights
from v3_cycle_stress_report import score
from v3_cycle_testbench import pending, signature, verify_cell
from v3_cycle_train import record_once
from v3_dataset import check

MODES = ('original','joint','conditional','speed')
FIELDS = ('corrected','ticks','passed','kg','seconds')


def release(book, nominal, gate, out, create=False):
    p = design_transfer(book, nominal, gate)
    check(p == load(out/'plan.json'), 'Modified speed-only registration')
    code = ('v3_cycle_speed_transfer','v3_cycle_speed_plan','v3_cycle_guard_profile',
            'v3_cycle_conditional_report','v3_cycle_stress_report','v3_cycle_stress')
    source = {f:digest(Path(__file__).with_name(f+'.py')) for f in code}
    seal = dict(plan=digest(out/'plan.json'), software=source)
    if create:
        check(not any((out/s).exists() for s in p['cells']) and not (out/'report.json').exists(),
              'Cannot register after exposure')
        write(out/'sealed.json', seal)
    check(load(out/'sealed.json') == seal, 'Analysis software changed after sealing')
    return p


def parents(book, gate, p):
    control = load(gate/'report.json')
    pilot = load(gate/'plan.json')
    check(control['plan'] == p['gate'] and control['evidence'] == digest(gate/'evidence.json') and
          control['equivalence'] == digest(gate/'equivalence.json') and
          load(gate/'evidence.json')['stress'] == digest(book.parent/'stress/evidence.json') and
          pilot['source'] == p['code'], 'Unrelated gated study')
    assignments = {r['key']:r for r in control['cases'] if r['part'] == 'poses'}
    check(len(assignments) == 36 and all(assignments[k]['spec'] == p['cells'][s][k] and
          int(s) == assignments[k]['seed'] and assignments[k]['modes']['conditional']['actor']
          == p['actors'][s] for s,k in p['order']), 'Unmatched controls')
    return assignments


def deploy(book, nominal, gate, out, projects, jobs):
    p = release(book, nominal, gate, out)
    parents(book, gate, p)
    check(projects and jobs > 0, 'Specify isolated simulation projects')
    models = {s:weights(book,dict(mode='speed',seed=int(s))) for s in p['cells']}
    check(all(digest(v) == p['actors'][s] for s,v in models.items()), 'Modified speed-only actor')
    todo = {s:set(pending(out/s, models[s], nominal, rows, role='negative'))
            for s, rows in p['cells'].items()}
    tasks = [(out/s, models[s], [k]) for s,k in p['order'] if k in todo[s]]
    if tasks:
        run_group(tasks, nominal, projects)
    for s, rows in p['cells'].items():
        verify_cell(out/s, models[s], nominal, rows, jobs, role='negative')


def group_values(g, mode):
    r = g['modes'][mode]
    return [float(r[k]) for k in FIELDS]


def effects(cases, reference, draws, seed):
    """Every draw uses the same pose multiplicities on both sides of the contrast."""
    check(reference in MODES[:-1] and len(cases) == len({g['key'] for g in cases}) == 36,
          'Unbalanced test set')
    blocks = [[g for g in cases if g['cluster'] == f'u{i}{route}']
              for route in ('S','R') for i in range(1,7)]
    check(all(len(b) == 3 and len({r['seed'] for r in b}) == 3 and
          {g['spec']['medium'] for g in b} == {'dirt','wet','lime'} for b in blocks), 'Unmatched poses')
    rng = np.random.default_rng(seed)
    weights = np.hstack([rng.multinomial(6, [1./6]*6, size=draws) for _ in range(2)])
    weights = np.vstack([np.ones(12), weights])
    def interval(samples):
        return dict(point=float(samples[0]), ci95=np.quantile(samples[1:], [.025,.975]).tolist())

    def ratios(m):
        data = np.array([[group_values(g, m) for g in b] for b in blocks]).sum(axis=1)
        corrected,ticks,passed,kg,sec = (weights @ data).T
        check(np.all(ticks>0) and np.all(sec>0), 'Empty denominator')
        return dict(guard_per_10k=10000.*corrected/ticks, passed=passed/36., qeff=3.6*kg/sec)

    a,b = ratios(reference), ratios('speed')
    result = {k:interval(b[k]-a[k]) for k in a}
    for name in ('peak_mm','haul_s'):
        def observed(row):
            if name == 'haul_s':
                return row['haul_s']
            return row['force']['max_abs_mm'] if row['completed_window'] else None
        values = [[observed(g['modes'][m]) for m in (reference,'speed')] for block in blocks for g in block]
        paired = [y-x for x,y in values if x is not None and y is not None]
        result[name] = dict(n=len(paired), mean=fsum(paired)/len(paired) if paired else None, ci95=None)
        if len(paired) == 36:
            distribution = weights @ np.array(paired).reshape(12,3).sum(axis=1)/36.
            result[name]['ci95'] = interval(distribution)['ci95']
    return result


def measure(task):
    seed, k, items, root, previous = task
    case = matched(('poses',seed,k,items,root))
    check(all(case['modes'][m] == previous['modes'][m] for m in MODES[:-1]) and
          all(case['prefix'][m] == previous['prefix'][m] for m in ('original','joint')),
          'Control history changed on replay')
    record = guard_record((('poses',int(seed),k,'speed'),
                           (case['modes']['speed'],items['speed'][1],case['spec'])))
    return case,record


def summarize(book, nominal, gate, out, jobs):
    p = release(book, nominal, gate, out)
    previous = parents(book, gate, p)
    _,_,data = all_cases(book, nominal)
    gate_code = load(gate/'plan.json')['code']
    jobspec, proof = [], {}
    for s, rows in p['cells'].items():
        speed, proof[s] = verified(out/s,p['actors'][s],nominal,rows)
        f = gate/'poses'/s
        check(signature(f,rows) == load(f/'verified.json') and load(f/'protocol.json')['code'] == gate_code,
              'Unrelated gate data')
        conditional = load(f/'evaluation.json')
        for k in sorted(rows):
            items = {m:data['poses'][m+s][k] for m in ('original','joint')}
            items.update(conditional=(conditional[k],f), speed=(speed[k],out/s))
            jobspec.append((s,k,items,book.parent,previous[k]))
    with ProcessPoolExecutor(jobs) as pool:
        cases,records = map(list, zip(*pool.map(measure,jobspec)))
    check(len(cases) == 36 and len({v['archive'] for r in cases for v in r['modes'].values()}) == 144,
          'Reused or missing physical trials')
    rates = {m:score([r['modes'][m] for r in cases]) for m in MODES}
    contrasts = {m:effects(cases,m,p['draws'],p['bootstrap_seed']) for m in p['reference']}
    links = dict(gate=digest(gate/'report.json'),stress=digest(book.parent/'stress/report.json'),
                 sealed=digest(out/'sealed.json'),speed=proof)
    record_once(out/'evidence.json',links)
    report = dict(evidence=digest(out/'evidence.json'),cases=cases,summary=rates,contrasts=contrasts,
                  guard=dict(records=records,summary=totals(records)))
    record_once(out/'report.json',report)
    print('Speed only minus combined',contrasts['joint'])


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    for field in ('book','nominal','gate','out'):
        cli.add_argument(field, type=Path)
    cli.add_argument('mode', choices=('seal','deploy','report'))
    cli.add_argument('projects', type=Path, nargs='*')
    cli.add_argument('--jobs', type=int, default=3)
    a = cli.parse_args()
    if a.mode=='deploy':
        deploy(a.book,a.nominal,a.gate,a.out,a.projects,a.jobs)
    elif a.mode=='seal':
        release(a.book,a.nominal,a.gate,a.out,create=True)
    else:
        summarize(a.book,a.nominal,a.gate,a.out,a.jobs)
