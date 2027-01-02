"""Audit causal opportunity for shock-based slowdown against lift-force saturation.

The original policy uses no shock coefficient. Compute trigger availability on
its unchanged, closed-loop sensor history. No counterfactual vehicle dynamics
and no claims of predictive specificity from one selected physical event.
"""
import argparse
from concurrent.futures import ProcessPoolExecutor
import csv
from pathlib import Path

import numpy as np

from v3_cycle_archive import open_prefix
from v3_cycle_courses import SEEDS, draws
from v3_cycle_design import TRAINED, artifact
from v3_cycle_force import episode
from v3_cycle_replay import file, load
from v3_cycle_run import digest
from v3_cycle_testbench import grid
from v3_cycle_train import record_once
from v3_dataset import check
from shantui_yard.v3_curve_actor import bend, shock


def triggers(x, saved):
    """Reconstruct the 150 ms shock and the causal maximum of the last 20 decisions."""
    check(x.ndim == 2 and x.shape[1] == 160 and len(x) > 0 and saved.shape == (len(x),)
          and np.isfinite(x).all() and np.isfinite(saved).all(),'Malformed feature sequence')
    z = np.array([shock(a,x[i-3]) if i>=3 else 0. for i,a in enumerate(x)])
    v = np.lib.stride_tricks.sliding_window_view(np.pad(z,(19,0)),20).max(axis=1)
    check(np.max(abs(v-saved)) < 2.e-6,'Recomputed rolling feature differs')
    return z, v*bend(x)


def timing(ticks, gain, onset):
    """Use only pre-onset decisions within 100 ticks of the first bilateral limit.

    A state measured at the very tick of the limit cannot avoid the same event.
    When no limit occurs, report total exposure, never a fictitious lead.
    """
    check(ticks.ndim == 1 and ticks.shape == gain.shape and np.all(ticks%5 == 0)
          and np.all(np.diff(ticks) == 5) and np.isfinite(gain).all()
          and np.all((gain>=0.) & (gain<=1.+1.e-6)), 'Invalid loaded decision stream')
    pos = ticks[gain>0.]
    nearby = None if onset is None else pos[(pos >= onset-100) & (pos < onset)]
    prior = None if nearby is None or not len(nearby) else int(nearby[0])
    return dict(eligible=len(ticks), active=len(pos), first_active=int(pos[0]) if len(pos) else None,
                first_nearby=prior, lead_ticks=None if prior is None else onset-prior,
                pre_peak=None if onset is None else float(np.max(gain[
                    (ticks >= onset-100) & (ticks < onset)],initial=0.)))


def analyze(job):
    key,folder,name,model,record,nominal = job
    proto = load(folder/'protocol.json')
    check(record['name']==name and record['spec']==proto['trials'][name]
          and proto['nominal']==digest(nominal) and proto['actor']==record['actor']==digest(model)
          and record['physical']['lpv_solves']==0,'Unrelated policy or task')
    with np.load(model,allow_pickle=False) as z:
        check(np.array_equal(z['slowdown'], np.array([.28,0.],np.float32)), 'Wrong shock-off assignment')
    h = episode(folder,name,record)
    p = record['physical']
    count = h['steps']
    out = dict(source=digest(folder/(name+'.index.json')),
               path=str(folder.relative_to(study_root(folder,proto['role']))), actor=record['actor'],
               spec=record['spec'],name=name,passed=record['passed'],force=h,complete=False,
               ticks=record['ticks'],role=proto['role'])
    if not count:
        return key,out
    with open_prefix(folder,name) as base:
        with file(base,'exec.csv').open() as f:
            start = next(int(q['tick'])+1 for q in csv.DictReader(f) if q['stage']=='ExitBay')
        with np.load(file(base,'shadow.npz'),allow_pickle=False) as z:
            n=record['ticks']
            check(str(z['actor_sha256'])==out['actor'] and z['reset'].sum()==1 and z['reset'][0]
                  and int(z['sample'])==(out['spec']['sample'] or -1),'Wrong shadow stream')
            ticks=z['tick']
            keep=ticks<n
            x=z['observation'][keep]
            saved=z['rise'][keep]
            ticks=ticks[keep]
    stop=start+count
    check(stop<=n and start<=h['peak_tick']<stop and
          (not h['both'] or start<=h['first_both']<stop) and np.array_equal(ticks,np.arange(0,n,5)),
          'Incomplete low-transport clock')
    raw,gate=triggers(x,saved)
    selected=(ticks>=start)&(ticks<stop)
    stages=p['stage_steps']
    out.update(first_tick=start,complete=bool(stages.get('EnterDock') and
               count<stages['EnterDock']+stages.get('ExitBay',0)),
               new_pulses=int(np.sum(raw[selected]>0.)),
               features=timing(ticks[selected],gate[selected],h['first_both']))
    check(not record['passed'] or out['complete'],'Credited incomplete transport')
    return key,out


def study_root(folder,role):
    """Return the experiment directory containing the explicitly named cohort."""
    check(role in ('train','test'),'Training and main-test cohorts only')
    expected='learn' if role=='train' else 'confirm'
    return next(x.parent for x in folder.parents if x.name==expected)


def overview(records):
    valid=[r for r in records if r['force']['steps']]
    events=[r for r in valid if r['force']['both']]
    early=[r for r in events if r['features']['lead_ticks'] is not None]
    return dict(n=len(records),observed=len(valid),completed=sum(r['complete'] for r in valid),
                bilateral=len(events),prior=len(early),
                active_without_limit=sum(not r['force']['both'] and r['features']['active']>0 for r in valid),
                exposure=sum(r['features']['active'] for r in valid),
                eligible=sum(r['features']['eligible'] for r in valid),
                over=sum(r['force']['max_abs_mm']>2. for r in valid),
                peak=max((r['force']['max_abs_mm']for r in valid),default=None))


def inputs(book,nominal,phase):
    if phase=='train':
        for method in (*TRAINED,'frozen'):
            for seed in SEEDS:
                arm=method+str(seed)
                path=book/str(seed)/method
                for i in range(6,9):
                    dest=path/f'save{i:02}'
                    stage=load(dest/'step.json')
                    src=book/stage['train']
                    actor=path/f'save{i-1:02}'/'actor.npz'
                    rows=load(src/'evaluation.json')
                    check(stage['stage']=='L5' and stage['number']==i and stage['method']==method
                          and stage['seed']==seed and stage['update']==digest(dest/'update.json') and
                          load(dest/'update.json')['evidence']==digest(src/'evaluation.json')
                          and {k:r['spec']for k,r in rows.items()}==draws(i,seed),'Wrong L5 cohort')
                    for k,r in rows.items():
                        yield f'{arm}/{i:02}/{k}',src,k,actor,r,nominal
    else:
        check(phase=='test','Unknown cohort')
        path=book.parent/'confirm'
        panel,_=grid(book,path,nominal)
        for a,data in panel.items():
            if a=='reference':
                continue
            for k,r in data.items():
                yield a+'/'+k,path/k[:2]/a,k,artifact(book,a),r,nominal


def report(book,nominal,phase,dest,jobs=4):
    tasks=list(inputs(book,nominal,phase))
    check(len(tasks)==(576 if phase=='train' else 440) and jobs>0,'Missing registered histories')
    with ProcessPoolExecutor(jobs) as pool:
        cases=dict(pool.map(analyze,tasks))
    check(len(cases)==len(tasks) and all(v['role']==phase for v in cases.values()),'Wrong source type')
    groups={k:overview([v for name,v in cases.items() if name.startswith(k)])
            for k in ('frozen',*TRAINED,*(['prior'] if phase=='test' else []))}
    seal=book/'draws.json' if phase=='train' else book.parent/'confirm/sealed.json'
    record_once(dest,dict(cases=cases,groups=groups,phase=phase,source=digest(seal),
                         criterion='Positive bend x shock proxy in previous 100 ticks, excluding onset.',
                         script=digest(Path(__file__))))
    print(phase,groups)


if __name__=='__main__':
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument('book',type=Path)
    cli.add_argument('nominal',type=Path)
    cli.add_argument('phase',choices=('train','test'))
    cli.add_argument('output',type=Path)
    cli.add_argument('--jobs',type=int,default=4)
    args=cli.parse_args()
    report(args.book,args.nominal,args.phase,args.output,args.jobs)
