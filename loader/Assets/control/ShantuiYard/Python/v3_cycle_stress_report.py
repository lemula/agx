"""Strict high-heap performance and post-hoc tracking comparisons.

The factorial reuses sealed assignments. Pose contrasts pair physical
decisions and cluster resampling; failures never receive partial credit.
"""
import argparse
from concurrent.futures import ProcessPoolExecutor
from math import fsum, sqrt
from pathlib import Path

import numpy as np

from v3_cycle_archive import open_prefix
from v3_cycle_distance import evaluate
from v3_cycle_factor import first_shift
from v3_cycle_force import episode
from v3_cycle_material import _trial
from v3_cycle_run import digest, HELD_OUT
from v3_cycle_stress import all_cases, GROUPS, MODES
from v3_cycle_train import record_once
from v3_dataset import check


def summarize_group(task):
    part,seed,k,items,root = task
    group,signals,shifts = {},{},{}
    spec = items['original'][0]['spec']
    for mode,(row,folder) in items.items():
        check(row['spec']==spec and row['physical']['lpv_solves']==0 and
              row['name']==k and row['scope']=='full' and spec['sample'] is None and
              row['passed']==row['course_pass'], 'Mismatch in matched high-heap trial')
        p = row['physical']
        with open_prefix(folder,k) as prefix:
            route = evaluate(prefix)
            t = signals[mode] = _trial(prefix)
        check(route['spec']==spec and t['identity'][1]==row['actor']==route['actor']
              and route['final']==p['final'], 'Wrong motion history')
        w = episode(folder,k,row)
        leg = p['stage_steps']
        low = w['steps']
        n = leg.get('EnterDock',0)+leg.get('ExitBay',0)
        check(0<=low<=n and (not low or leg.get('ExitBay',0)>0),'Invalid low-carry trace')
        ready = bool(low and low<n and leg.get('EnterDock'))
        mass = row['kg'] if row['passed'] else 0.
        elapsed = row['seconds'] if row['passed'] else 155.
        if row['passed']:
            check(ready and row['exit_ok'] and p['pass'] and p['final']=='Complete'
                  and mass>0 and 0<elapsed<155, 'Unverified credited delivery')
        axis = route['groups']['loaded_forward']
        group[mode] = dict(archive=str((folder/(k+'.tar.xz')).relative_to(root.parent)),
                           evidence=digest(folder/(k+'.index.json')),actor=row['actor'],
                           passed=row['passed'],exit_ok=row['exit_ok'],terminal=p['final'],
                           reason=row['reason'],kg=mass,seconds=elapsed,measured_kg=row['kg'],
                           ticks=row['ticks'],corrected=row['drive']['combined_outside'],
                           drive=row['drive']['drive_guard'],motor=row['drive']['motor_limit_any'],
                           collision=p['hits'],force=w,observed=bool(low),completed_window=ready,
                           haul_s=n*.01 if leg.get('Raise') and leg.get('EnterDock') else None,
                           route_complete=route['route_complete'],distance=axis['weight_m'],
                           lateral_integral=axis['integral_m3'])
    for a,b in ([('original','speed'),('return','joint'),('original','return'),('speed','joint')]
                if part=='factor' else [('original','joint')]):
        shifts[a+'_'+b] = first_shift(signals[a],signals[b])
    return dict(part=part,seed=seed,key=k,cluster=k[:3],spec=spec,modes=group,shifts=shifts)


def score(rows):
    check(rows,'Empty high-heap score')
    observed = [r for r in rows if r['observed']]
    kg,sec = (fsum(r[k] for r in rows) for k in ('kg','seconds'))
    check(sec>0 and all((r['kg']>0 and 0<r['seconds']<155.) if r['passed'] else
                        (r['kg']==0 and r['seconds']==155.) for r in rows),'Invalid failure charge')
    enough = [r for r in rows if r['completed_window']]
    return dict(n=len(rows),passed=sum(r['passed']for r in rows),credited_kg=kg,charged_s=sec,
                qeff_tph=3.6*kg/sec,observed=len(observed),complete=len(enough),
                excess=sum(r['force']['max_abs_mm']>2. for r in observed),
                peak_mm=max((r['force']['max_abs_mm'] for r in observed),default=None),
                dual=sum(r['force']['both'] for r in observed) if observed else None,
                failed_exit=sum(not r['exit_ok']for r in rows),
                collisions=sum(bool(r['collision'])for r in rows),
                **{k:sum(r[k]for r in rows) for k in ('ticks','corrected','drive','motor')})


def paired(cases,modes):
    """Separate denominators for window, both complete transit legs and whole route."""
    check(cases and len(modes)==len(set(modes)) and all(set(c['modes'])==set(modes)for c in cases),
          'Missing high-heap cell')
    def select(predicate):
        return [g for g in cases if all(predicate(r) for r in g['modes'].values())]
    low = select(lambda r:r['completed_window'])
    legs = select(lambda r:r['haul_s'] is not None)
    full = select(lambda r:r['route_complete'] and r['distance']>0)
    rates = {}
    for a in modes:
        records = [g['modes'][a]for g in cases]
        def pool(db,key):
            return fsum(c['modes'][a][key]for c in db)
        result = score(records)
        result.update(paired_lift_mm=fsum(c['modes'][a]['force']['max_abs_mm'] for c in low)/len(low)
                      if low else None, paired_haul_s=pool(legs,'haul_s')/len(legs) if legs else None,
                      paired_lateral_mm=1000.*sqrt(pool(full,'lateral_integral')/pool(full,'distance'))
                      if full else None)
        rates[a] = result
    shifts = {}
    for k in cases[0]['shifts']:
        v = [g['shifts'][k] for g in cases]
        shifts[k] = dict(matches=sum(r['matched'] for r in v),speed_first=sum(r['speed_first']for r in v),
                         steering_first=sum(r['matched'] and r['axes']==[1] and r['command_tick'] is not None and
                                            r['command_tick']>=r['action_tick'] for r in v))
    return dict(n=len(cases),low=len(low),legs=len(legs),full=len(full),modes=rates,shifts=shifts)


def factorial(cases):
    data = paired(cases,MODES)
    rates = data['modes']
    out = {}
    for k in ('qeff_tph','passed','paired_lift_mm','paired_haul_s','paired_lateral_mm'):
        x,y,z,w = [rates[m][k]for m in MODES]
        out[k] = None if None in (x,y,z,w) else dict(speed=y-x,speed_given_return=w-z,
                  steering=z-x,steering_given_speed=w-y,joint=w-x,interaction=w-z-y+x)
    return dict(data,effects=out)


def resample(cases,count=10000,seed=46733):
    """Six whole pose clusters from each known route in every draw."""
    strata = {}
    for g in cases:
        strata.setdefault(g['spec']['program'],{}).setdefault(g['cluster'],[]).append(g)
    check(set(strata)=={'S','R'} and all(len(v)==6 for v in strata.values()) and count>0 and
          len({g['key']for g in cases})==len(cases)==36,'Expected twelve distinct clusters')
    clusters = [sub[k] for z in ('S','R') for sub in [strata[z]] for k in sorted(sub)]
    cells = []
    for group in clusters:
        check(len(group)==3 and {g['spec']['medium']for g in group}==HELD_OUT and
              len({g['seed'] for g in group})==3 and len({g['spec']['seed']for g in group})==1,
              'Lost material or weight within pose cluster')
        cell = []
        for mode in ('original','joint'):
            rows = [g['modes'][mode]for g in group]
            cell.extend(fsum(r[k]for r in rows) for k in ('passed','kg','seconds','ticks','corrected'))
        cells.append(cell)
    rng = np.random.default_rng(seed)
    weights = np.hstack([rng.multinomial(6,np.full(6,1./6),size=count)for _ in range(2)])
    stacked = np.vstack([np.ones((1,12)),weights]) @ np.asarray(cells)
    def interval(z):
        return dict(point=float(z[0]),ci95=np.quantile(z[1:],[.025,.975]).tolist())
    left,right = stacked[:,:5].T,stacked[:,5:].T
    check(np.all(left[[2,3]]>0) and np.all(right[[2,3]]>0),'Missing denominator')
    return dict(passed_delta=interval((right[0]-left[0])/36.),
                qeff_delta_tph=interval(3.6*(right[1]/right[2]-left[1]/left[2])),
                correction_delta=interval(right[4]/right[3]-left[4]/left[3]),
                seed=seed,draws=count,clusters=12)


def summarize(book,nominal,jobs=3):
    root,spec,rows = all_cases(book,nominal)
    tasks = {}
    for part,arms in rows.items():
        for name,db in arms.items():
            arm = spec['arms'][name]
            for k,pair in db.items():
                task = tasks.setdefault((part,arm['seed'],k),{})
                check(arm['mode'] not in task,'Repeated condition')
                task[arm['mode']] = pair
    check(len(tasks)==66 and jobs>0,'Incorrect group count')
    with ProcessPoolExecutor(jobs) as pool:
        results = list(pool.map(summarize_group,[(*key,item,root)for key,item in sorted(tasks.items())]))
    old,poses = [[v for v in results if v['part']==part] for part in GROUPS]
    check(len(old)==30 and len(poses)==36 and len({r['archive']for g in results for r in
          g['modes'].values()})==192,'Repeated or missing physics')
    new = paired(poses,('original','joint'))
    new['intervals'] = resample(poses,spec['draws'],spec['seed'])
    new['transitions'] = {k:sum(''.join(str(int(g['modes'][m]['passed']))for m in
                          ('original','joint'))==k for g in poses)for k in ('00','01','10','11')}
    new['by_material'] = {m:paired([g for g in poses if g['spec']['medium']==m],('original','joint'))
                           for m in sorted(HELD_OUT)}
    new['by_seed'] = {str(s):paired([g for g in poses if g['seed']==s],('original','joint'))
                      for s in sorted({g['seed']for g in poses})}
    report = dict(cases=results,factor=factorial(old),unseen=factorial([g for g in old
                  if g['spec']['medium'] in HELD_OUT]),poses=new,plan=digest(root/'plan.json'),
                  evidence=digest(root/'evidence.json'),script=digest(Path(__file__)))
    record_once(root/'report.json',report)
    print('Factorial',report['factor']['effects'])
    print('Pose pairs',new['transitions'],new['intervals'])


if __name__=='__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    for name in ('book','nominal'):
        cli.add_argument(name,type=Path)
    cli.add_argument('--jobs',type=int,default=3)
    opt = cli.parse_args()
    summarize(opt.book,opt.nominal,opt.jobs)
