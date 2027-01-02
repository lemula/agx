"""Reconstruct the loaded EnterDock speed target and action mean.

Only decisions followed by an accepted physical step are included. A terminal
shadow observation is never counted as a full additional control interval.
Counterfactual terms here hold history fixed and do not estimate delivery.
"""
import argparse
from concurrent.futures import ProcessPoolExecutor
import json
from pathlib import Path

import numpy as np

from v3_cycle_archive import open_prefix
from v3_cycle_design import artifact, SEEDS
from v3_cycle_replay import file, load
from v3_cycle_run import CycleActor, digest
from v3_cycle_testbench import grid
from v3_cycle_train import record_once
from v3_dataset import check
from shantui_yard.v3_curve_actor import bend


def fully_active(x):
    """No local-work blending, forward gear and a valid weighing receipt."""
    return ((x[:,75]==1.) & (x[:,71]==1.) & (x[:,69]==1.) &
            (x[:,70]*1.5>=.90) & (x[:,119]==1.))


def decompose(x,score,rise,params):
    """Reconstruct the pre-limiter target for the fully active travel head."""
    check(x.ndim==2 and len(x)>0 and x.shape[1]==160 and score.shape==rise.shape==(len(x),) and
          np.isfinite(x).all() and np.isfinite([score,rise]).all() and
          np.all((0.<=rise) & (rise<=1.)) and fully_active(x).all(),'Not a loaded forward travel history')
    gain=np.exp(params['log_gain'].astype(float))
    shape,response,offset,margin,preview,hinge,yaw,lateral,pivot=gain[:9]
    effort,curve=np.exp(params['log_turn'][3:].astype(float))
    speed=2.*x[:,122]*x[:,126]
    gamma=.415*x[:,67]
    heading=x[:,65]+pivot*gamma
    terms=np.column_stack([preview*.415/.2*(x[:,12]-x[:,4])*x[:,15],
                           hinge*gamma,yaw*heading,-lateral*.4*x[:,64]])
    steering=effort*(terms.sum(1)/.20)**4
    curvature=curve*(.415*x[:,4]/.36)**6
    divisor=1.+steering+curvature
    cap=1.5*x[:,70]
    distance=np.clip(30.*x[:,68]-offset,0.,160.)
    score=np.tanh(score)
    free=cap*(1.-margin*np.exp(-.5*score))*np.tanh(shape*np.exp(.32*score)*distance/(.12+cap*cap))
    k,l=params['slowdown']
    reduced=free*(1.-bend(x)*(float(k)+float(l)*rise))
    target=reduced/divisor
    proposed=np.clip(speed+.09*np.tanh(response*(target-speed)),-1.99998,1.99998)
    return dict(free=free,reduced=reduced,turn=steering,curvature=curvature,divisor=divisor,
                target=target,proposed=proposed,terms=terms)


def longest(ticks,mask):
    """Number of adjacent 50 ms decisions, disallowing gaps in the selected samples."""
    a=ticks[mask]
    return max((len(s) for s in np.split(a,np.flatnonzero(np.diff(a)!=5)+1)),default=0)


def read(job):
    label,folder,name,model,nominal=job
    proto=load(folder/'protocol.json')
    result=load(folder/'evaluation.json')[name]
    sha=digest(model)
    check(proto['actor']==result['actor']==sha and proto['nominal']==digest(nominal) and
          result['spec']==proto['trials'][name] and result['physical']['lpv_solves']==0,
          'Changed loading task')
    actor=CycleActor(model,proto['nominal'])
    n=result['ticks']
    with open_prefix(folder,name)as prefix:
        with file(prefix,'obs.jsonl').open()as src:
            rows=[json.loads(line) for j,line in enumerate(src) if not j%5 and j<n]
        with np.load(file(prefix,'shadow.npz'),allow_pickle=False)as a:
            end=len(rows)
            ticks=a['tick'][:end]
            check(str(a['actor_sha256'])==sha and np.array_equal(ticks,np.arange(0,n,5))
                  and np.array_equal(ticks,[r['tick']for r in rows]) and
                  a['reset'][0] and a['reset'].sum()==1,'Invalid shadow record')
            x=a['observation'][:end].astype(float)
            rise=a['rise'][:end]
            means=2.*np.tanh(a['mu'][:end,0].astype(float))
    active=np.array([r['stage_pre']=='EnterDock' for r in rows])
    active&=fully_active(x)
    out=dict(count=int(active.sum()),actor=sha,passed=result['passed'],terminal=result['physical']['final'],
             source=digest(folder/(name+'.index.json')),name=name)
    if not out['count']:
        return label,out
    scores=np.array([float(actor.scores(v)[0])for v in x])
    z=decompose(x[active],scores[active],rise[active],actor.params)
    error=float(np.max(abs(z['proposed']-means[active])))
    check(error<3.e-5,'Speed reconstruction differs from shadow history')
    ticks=ticks[active]
    x=x[active]
    i=int(z['divisor'].argmax())
    effort,curve=np.exp(actor.params['log_turn'][3:].astype(float))
    out.update(max_mean_error_mps=error,above_ten=int((z['divisor']>10).sum()),
               effort=float(effort),curve=float(curve),reference_rad=float(.415*x[i,4]),
               response=float(np.exp(float(actor.params['log_gain'][1]))),
               mean_mps=float(means[active][i]),
               longest_above_ten=longest(ticks,z['divisor']>10.),
               previous_mps=float(2.*x[i,122]*x[i,126]),actual_mps=float(1.5*x[i,76]),
               remaining_m=float(30.*x[i,68]),lateral_m=float(.4*x[i,64]),
               peak_tick=int(ticks[i]),mean_actual_speed_mps=float(np.mean(1.5*x[:,76])),
               minimum_remaining_m=float(30.*x[:,68].min()),peak_lateral_m=float(.4*abs(x[:,64]).max()),
               turn_terms=z['terms'][i].tolist(),**{k:float(v[i])for k,v in z.items() if k!='terms'})
    return label,out


def summarize(book,nominal,out,jobs):
    path=book.parent/'confirm'
    data,plan=grid(book,path,nominal)
    labels=['frozen']+['adaptive'+str(seed) for seed in SEEDS]
    trials=[(a+'/'+k,path/k[:2]/a,k,artifact(book,a),nominal) for a in labels for k in plan['planned']]
    check(jobs>0 and len(trials)==160 and all(k in data for k in labels),'Changed comparison')
    with ProcessPoolExecutor(jobs)as pool:
        records=dict(pool.map(read,trials))
    record_once(out,dict(records=records,seal=digest(path/'sealed.json'),
                        units='m/s before servo projection. Peak means greatest divisor, not speed.',
                        terms=['preview','hinge','heading','lateral']))
    print(len(records),'histories,',sum(v.get('above_ten',0)>0 for v in records.values()),
          'with turn divisor over 10')


if __name__=='__main__':
    cli=argparse.ArgumentParser(description=__doc__)
    for label in ('book','nominal','output'):cli.add_argument(label,type=Path)
    cli.add_argument('--jobs',type=int,default=4)
    opt=cli.parse_args()
    summarize(opt.book,opt.nominal,opt.output,opt.jobs)
