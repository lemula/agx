"""Matched response of the speed channel at a previously observed high-heap failure."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from math import fsum
from pathlib import Path

import numpy as np

from v3_cycle_archive import open_prefix
from v3_cycle_factor import first_shift, metrics
from v3_cycle_force import episode
from v3_cycle_material import _trial
from v3_cycle_run import digest
from v3_cycle_shock import ANCHOR, CONTRASTS, MODES, trials
from v3_cycle_train import record_once
from v3_dataset import check
from shantui_yard.v3_curve_actor import bend, shock


def gain_path(obs):
    """Shock fraction before multiplying by the held coefficient of 0.32."""
    raw = [shock(x,obs[i-3]) if i>=3 else 0. for i,x in enumerate(obs)]
    return bend(obs)*np.asarray([max(raw[max(0,i-19):i+1])for i in range(len(raw))])


def inspect(job):
    k,parts,models = job
    trials_by_arm, evidence = {},{}
    for m in MODES:
        r,p = parts[m]
        with open_prefix(p,k) as prefix:
            t = trials_by_arm[m] = _trial(prefix)
        check(t['identity'][1]==r['actor']==models[m] and t['identity'][2]==-1 and
              r['physical']['lpv_solves']==0 and r['name']==k and r['spec']==parts['primary'][0]['spec'] and
              r['scope']=='full' and r['passed']==r['course_pass'],'Changed local assignment')
        force = episode(p,k,r)
        x = gain_path(t['obs'])
        active = np.flatnonzero(x>0.)
        times = r['physical']['stage_steps']
        full = bool(force['steps'] and all(times.get(i)for i in ('ExitBay','EnterDock','Raise')))
        check(not r['passed'] or full and 0.<r['kg'] and 0.<r['seconds']<155. and r['exit_ok'] and
              r['physical']['pass'] and force['max_abs_mm']<=2.,'Invalid credited task')
        evidence[m] = dict(archive=digest(p/(k+'.index.json')), force=force, complete_window=full,
                           first_shock_tick=int(5*active[0]) if len(active) else None,
                           active_decisions=int(len(active)), peak_gain=float(x.max()),
                           passed=r['passed'], status=r['unity'], final=r['physical']['final'],
                           hits=r['physical']['hits'], error=r['reason'], estimate_kg=r['physical'].get('estimate_kg'),
                           kg=r['kg'] if r['passed'] else 0., seconds=r['seconds'] if r['passed'] else 155.,
                           haul=(times['ExitBay']+times['EnterDock'])*.01 if full else None,
                           corrections=r['drive']['combined_outside'], steps=r['ticks'])
    shifts = {}
    for a,b in CONTRASTS:
        old,new = trials_by_arm[a],trials_by_arm[b]
        comparison = first_shift(old,new)
        first = comparison['action_tick']
        if first is not None:
            i = first//5
            comparison['change_mps'] = 2.*float(new['action'][i,0]-old['action'][i,0])
            comparison['gain_at_action'] = float(gain_path(new['obs'])[i])
        else:
            comparison.update(change_mps=None,gain_at_action=None)
        if (a,b)==('steady','shock') and comparison['speed_first']:
            check(comparison['gain_at_action']>0. and
                  evidence['shock']['first_shock_tick']<=first,'Difference before an active input')
        shifts[a+'_'+b] = comparison
    return k,dict(modes=evidence,shifts=shifts)


def change(a, b, local, samples):
    x = [v['modes'][a] for v in local]
    y = [v['modes'][b] for v in local]
    j = [v['shifts'][a+'_'+b] for v in local]
    common = [(u,t) for u,t in zip(x,y) if u['complete_window'] and t['complete_window']]

    def interval(values):
        return dict(point=float(np.mean(values)),ci95=np.quantile(
            np.asarray(values)[samples].mean(axis=1),[.025,.975]).tolist())

    pk = [t['force']['max_abs_mm']-u['force']['max_abs_mm'] for u,t in common]
    time = [t['haul']-u['haul'] for u,t in common]
    first = [r for r in j if r['speed_first']]
    return dict(n=len(local),complete_pairs=len(common),matched=sum(r['matched'] for r in j),
                speed_first=len(first),mean_first_speed_change_mps=(
                    fsum(z['change_mps']for z in first)/len(first) if first else None),
                first_reductions=sum(z['change_mps']<0. for z in first),
                first_before_base_peak=sum(r['speed_first'] and u['complete_window']
                    and r['command_tick']<u['force']['peak_tick'] for u,r in zip(x,j)),
                improved_peak=sum(v<0. for v in pk),same_peak=sum(v==0. for v in pk),
                paired_peak_mm=fsum(pk)/len(pk) if pk else None,
                peak_mm=interval(pk) if len(pk)==len(x) else None,
                haul_s=interval(time) if len(time)==len(x) else None,
                pass_delta=interval([int(t['passed'])-int(u['passed']) for u,t in zip(x,y)]))


def summarize(book,nominal,out,jobs=2):
    spec,rows,proofs = trials(book,nominal,out)
    with ProcessPoolExecutor(max_workers=jobs) as pool:
        cases = dict(pool.map(inspect,[(k,c,spec['models'])for k,c in rows.items()]))
    local = [cases[k]for k in sorted(spec['local'])]
    scores = {}
    for m in MODES:
        score = metrics([rows[k][m][0] for k in spec['local']])
        arms = [v['modes'][m] for v in local]
        complete = [r['force'] for r in arms if r['complete_window']]
        valid = [r['force'] for r in arms if r['force']['steps']]
        score.update(complete_low=len(complete),dual=sum(r['both']for r in valid) if valid else None,
                     peak_mean_mm=fsum(r['max_abs_mm']for r in complete)/len(complete) if complete else None,
                     exit_events=sum(r['status']==-6 for r in arms),collisions=sum(r['hits']>0 for r in arms))
        scores[m]=score
    draws = np.random.default_rng(spec['seed']).integers(len(local),size=(spec['resamples'],len(local)))
    contrasts = {a+'_'+b:change(a,b,local,draws) for a,b in CONTRASTS}
    record_once(out/'report.json',dict(plan=digest(out/'plan.json'),source=proofs,
                anchor=cases.pop(ANCHOR),cases=cases,scores=scores,contrasts=contrasts))
    print('Shock minus steady',contrasts['steady_shock'])


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for arg in ('book','nominal','out'):
        p.add_argument(arg,type=Path)
    p.add_argument('--jobs',type=int,default=2)
    summarize(**vars(p.parse_args()))
