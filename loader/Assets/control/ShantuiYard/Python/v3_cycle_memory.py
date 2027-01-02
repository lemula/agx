"""Trace recurrent state across a cycle with all future observations held fixed.

Intervene once before the first reverse-permitted decision. Import only
the 192 hidden numbers from each other held material in the same template.
No load matching, simulation, action adaptation or inference of delivery.
"""
import argparse
from collections import deque
from concurrent.futures import ProcessPoolExecutor
from copy import copy
import json
from pathlib import Path

import numpy as np

from v3_cycle_archive import open_prefix
from v3_cycle_design import SEEDS, artifact
from v3_cycle_replay import file
from v3_cycle_run import CycleActor, digest, HELD_OUT
from v3_cycle_testbench import grid
from v3_cycle_train import record_once
from v3_dataset import check
from shantui_yard.v3_short import SCALE

MODES = ('zero_reverse','donor_reverse','zero_weight')
WINDOWS = ('early','weigh','haul','tip','home')
AXES = ('mm/s','mrad/s','mm/decision','mm/decision')


def first(mask):
    i = np.flatnonzero(mask)
    return int(i[0]) if len(i) else None


def fork(net):
    branch = copy(net)
    branch.hidden = net.hidden.copy()
    for key in ('recent','rises'):
        q = getattr(net,key)
        setattr(branch,key,deque(q,maxlen=q.maxlen))
    return branch


def markers(x):
    r = first(x[:,121])
    w = first(x[:,119])
    check(r and x[r-1,120] and np.any(x[:r,120]) and not np.any(x[r:,120]) and
          (w is None or w>r) and np.isin(x[:,119:122],[0.,1.]).all(),
          'Invalid permission, contact or weight ordering')
    return dict(reverse=r,weight=w)


def read(source,name,row,net,sha):
    n = row['decisions']
    p = row['physical']
    with open_prefix(source,name) as prefix:
        with np.load(file(prefix,'shadow.npz'),allow_pickle=False)as z:
            x = z['observation'][:n]
            u = z['action'][:n]
            check(row['actor']==sha==str(z['actor_sha256']) and int(z['sample'])==-1 and
                  z['reset'][0] and z['reset'].sum()==1 and n>0 and np.array_equal(z['tick'][:n],np.arange(n)*5)
                  and u.shape==(n,4) and x.shape==(n,160) and x.dtype==u.dtype==np.float32,
                  'Unrecognized mean action history')
        with file(prefix,'obs.jsonl').open() as f:
            stages = np.array([json.loads(line)['stage_pre']for i,line in enumerate(f)if not i%5 and i<row['ticks']])
    t = markers(x)
    check(len(stages)==n and p['weighed'] and t['reverse']*5<p['weigh_tick'] and
          (t['weight'] is None or t['weight']*5>=p['weigh_tick']),'Invalid action clock')
    net.reset()
    saved,hidden = {},[]
    for j,obs in enumerate(x):
        if j in t.values():
            saved[j] = fork(net)
        act = net.step(obs)
        check(act.tobytes()==u[j].tobytes(),'Control does not reproduce its original action')
        hidden.append(net.hidden)
    return dict(x=x,u=u,hidden=np.stack(hidden),event=t,saved=saved,stages=stages,
                receipt=digest(source/(name+'.index.json')))


def band(h,delta,mask):
    idx = np.flatnonzero(mask)
    if len(idx)==0:
        return None
    d = np.abs(delta[idx])
    return dict(n=len(idx),after=int(idx[0]),changed=int(np.count_nonzero(d.any(axis=1))),
                state=float(h[idx[0]]),peak=float(h[idx].max()),
                peak_action=d.max(0).tolist(),mean_action=d.mean(0).tolist())


def compare(data,mode,donor=None):
    key = 'weight' if mode=='zero_weight' else 'reverse'
    start = data['event'][key]
    check(start is not None and (mode=='donor_reverse')==(donor is not None)
          and mode in MODES,'Invalid recurrent intervention')
    net = fork(data['saved'][start])
    old = net.hidden.copy()
    if donor is not None:
        net.hidden = donor['saved'][donor['event']['reverse']].hidden.copy()
    else:
        net.hidden.fill(0.)
    initial = float(np.linalg.norm(net.hidden.astype(float)-old))
    states = data['hidden'][start:]
    u = data['u'][start:]
    h = np.zeros(len(u))
    delta = np.zeros(u.shape,dtype=float)
    exact = None
    for j,x in enumerate(data['x'][start:]):
        act = net.step(x)
        h[j] = np.linalg.norm(net.hidden.astype(float)-states[j])
        delta[j] = (act.astype(float)-u[j])*SCALE*1000.
        # Identical recurrent state plus shared future input suffices. The
        # goal has already reset, and both shock buffers are input-only.
        if net.hidden.tobytes()==states[j].tobytes():
            check(act.tobytes()==u[j].tobytes(),'Action mismatch after state coincidence')
            exact = j
            break
    stages = data['stages'][start:]
    steps = np.arange(len(u))
    masks = dict(early=steps<20,weigh=data['x'][start:,119].astype(bool)&
                 (steps+start==data['event']['weight']),haul=np.isin(stages,['ExitBay','EnterDock']),
                 tip=stages=='Tip',home=stages=='ReturnPark')
    a = np.flatnonzero((delta!=0.).any(axis=1))
    return dict(start=start,frames=len(u),initial=initial,coincident=exact,
                last_action=int(a[-1])if len(a)else None,post_norm=float(h[-1]),
                windows={k:band(h,delta,mask) for k,mask in masks.items()})


def triplet(args):
    folder,actor,sha,nominal,label,rows = args
    net = CycleActor(actor,digest(nominal))
    check(sha==digest(actor) and len(rows)==3 and {r['spec']['medium']for r in rows.values()}==HELD_OUT
          and len({r['material']['other_medium']for r in rows.values()})==1 and
          len({json.dumps({k:v for k,v in r['spec'].items()if k!='medium'},sort_keys=True)
                for r in rows.values()})==1,'Unmatched material donors')
    data = {k:read(folder,k,r,net,sha)for k,r in rows.items()}
    out = []
    for name,rec in data.items():
        res = []
        for mode in MODES:
            if mode=='zero_weight' and rec['event']['weight'] is None:
                continue
            for other in ([k for k in data if k!=name] if mode=='donor_reverse' else [None]):
                res.append(dict(mode=mode,donor=other,**compare(rec,mode,data.get(other))))
        out.append(dict(label=label,name=name,actor=sha,receipt=rec['receipt'],events=rec['event'],
                        frames=len(rec['u']),interventions=res))
    return out


def aggregate(rows):
    result = {}
    for mode in MODES:
        cases = [v for r in rows for v in r['interventions'] if v['mode']==mode]
        check(cases,'No data for intervention')
        windows = {}
        for k in WINDOWS:
            band_rows = [v['windows'][k] for v in cases if v['windows'][k] is not None]
            if not band_rows:
                windows[k] = None
                continue
            windows[k] = dict(n=len(band_rows),changed=sum(v['changed']>0 for v in band_rows),
                 decisions=sum(v['n']for v in band_rows),different=sum(v['changed']for v in band_rows),
                 state_median=float(np.median([v['state']for v in band_rows])),
                 max_state=max(v['peak']for v in band_rows),
                 mean_abs=np.mean([v['mean_action']for v in band_rows],axis=0).tolist(),
                 max_abs=np.max([v['peak_action']for v in band_rows],axis=0).tolist())
        result[mode] = dict(n=len(cases),coincident=sum(c['coincident'] is not None for c in cases),
                 start_median=float(np.median([v['initial']for v in cases])),windows=windows)
    return result


def run(book,test,nominal,out,jobs=2):
    panel,plan = grid(book,test,nominal)
    tasks = []
    names = sorted(plan['groups']['unseen'])
    for label in ['frozen',*('adaptive'+str(s)for s in SEEDS)]:
        for template in sorted({k[:3] for k in names}):
            rows = {k:panel[label][k]for k in names if k.startswith(template)}
            actor = artifact(book,label)
            tasks.append((test/template[:2]/label,actor,digest(actor),nominal,label,rows))
    check(len(tasks)==32 and 0<jobs<=8,'Expect four policies and eight route-height blocks')
    with ProcessPoolExecutor(max_workers=jobs) as pool:
        data = [v for group in pool.map(triplet,tasks) for v in group]
    summary = {m:aggregate([r for r in data if r['label'].startswith(m)])for m in ('frozen','adaptive')}
    report = dict(units=list(AXES),step_s=.05,seal=digest(test/'sealed.json'),
                  script=digest(Path(__file__)),rows=data,summary=summary,
                  scope='Identical future observations, no equal-mass match. Conditional network '
                        'sensitivity only; the next real observation could change with a new proposal.')
    record_once(out,report)
    for m,group in summary.items():
        for mode,stats in group.items():
            print(m,mode,stats['n'],'tip',stats['windows']['tip'])


if __name__=='__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    for key in ('book','test','nominal','out'):
        cli.add_argument(key,type=Path)
    cli.add_argument('--jobs',type=int,default=2)
    run(**vars(cli.parse_args()))
