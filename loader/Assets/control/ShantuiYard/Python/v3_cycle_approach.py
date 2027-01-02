"""Diagnose how a steering change in travel can reach the next material contact.

A paired descriptive check. It cannot attribute the full-cycle return to
steering, since both steering and speed can affect the subsequent transport.
"""
import argparse
from concurrent.futures import ProcessPoolExecutor
import csv
from pathlib import Path
from statistics import fmean

import numpy as np

from v3_cycle_archive import open_prefix
from v3_cycle_factor import first_shift
from v3_cycle_interactions import FIXED, paths, verified
from v3_cycle_replay import file, load
from v3_cycle_run import digest
from v3_cycle_testbench import grid
from v3_cycle_train import record_once
from v3_dataset import check
from shantui_yard.v3_curve_actor import bend


def capture(folder, name, r):
    from v3_cycle_material import _trial
    with open_prefix(folder,name) as prefix:
        series = _trial(prefix)
        t = series['onset']
        check(t is not None and series['identity'][1]==r['actor'],'Missing contact or actor')
        with file(prefix,'exec.csv').open() as stream:
            lip = next(row for row in csv.DictReader(stream) if int(row['tick'])==t)
    p = r['physical']
    end = p['weigh_tick']
    check(p['weighed'] and 0<t<end<=r['ticks'] and r['native']['native_1n']==t,
          'Incomplete approach or weighing clock')
    x = series['obs']
    first = np.flatnonzero(bend(x)>0.)
    loaded = np.flatnonzero(x[:,119])
    rec = dict(index=digest(folder/(name+'.index.json')),onset=t,weigh=end,
               first_loaded=int(loaded[0]*5) if len(loaded) else None,
               first_bend=int(first[0]*5) if len(first) else None,
               lip=[float(lip['lip_'+axis])for axis in 'xyz'],
               estimate=p['estimate_kg'],minimum=p['minimum_bucket_kg'],mean=p['payload_kg'],
               peak=p['native_lip_peak_m'],speed=float(lip['speed']))
    return series,rec


def causal_order(first,x,y):
    """Require the steering-only first action and receipt to precede both native contacts."""
    silent = all((v['first_loaded'] is None or v['first_loaded']>=v['weigh']) and
                 (v['first_bend'] is None or v['first_bend']>=v['weigh']) for v in (x,y))
    early = bool(first['matched'] and first['axes']==[1] and first['command_tick'] is not None and
                 first['action_tick']<=first['command_tick']<min(x['onset'],y['onset']))
    return dict(no_bend_before_weight=silent,early_steering=early,ordered=early and silent)


def compare(args):
    label,name,base,other = args
    check(base[1]['spec']==other[1]['spec'],'Different physical task')
    old,u = capture(base[0],name,base[1])
    new,v = capture(other[0],name,other[1])
    shift = first_shift(old,new)
    return dict(actor=label,task=name,base=u,joint=v,first=shift,**causal_order(shift,u,v))


def totals(rows):
    check(rows,'No comparisons')
    details = {}
    for k in ('estimate','minimum','mean','peak','onset','speed'):
        values = [r['joint'][k]-r['base'][k] for r in rows]
        details[k] = dict(delta=fmean(values),mean_abs=fmean(abs(v)for v in values))
    groups = {}
    for k in ('base','joint'):
        arms = [r[k]for r in rows]
        above = [r['estimate']>=600 for r in arms]
        both = [min(r['minimum'],r['mean'])>=600 for r in arms]
        groups[k] = dict(low=sum(not x for x in above), under=sum(not x for x in both),
                         both_low=sum(not x and not y for x,y in zip(above,both)))
    return dict(n=len(rows),matched=sum(r['first']['matched'] for r in rows),
                ordered=sum(r['ordered']for r in rows),silent=sum(r['no_bend_before_weight']for r in rows),
                count=groups,fields=details,
                to_low=sum(r['base']['estimate']>=600>r['joint']['estimate'] for r in rows),
                to_high=sum(r['joint']['estimate']>=600>r['base']['estimate'] for r in rows),
                mean_lip_mm=fmean(1000.*float(np.linalg.norm(np.subtract(r['joint']['lip'],r['base']['lip'])))
                                  for r in rows))


def run(book,nominal,dest,jobs=2):
    root = book.parent
    primary,plan = grid(book,root/'confirm',nominal)
    study = load(root/'interaction/plan.json')
    todo = []
    for label in FIXED:
        arm = 'joint-'+label
        config = study['arms'][arm]
        check(config['parent']==primary[label]['g4SL']['actor'],'Mismatched parent')
        for reused in (False,True):
            tasks = config['reuse' if reused else 'new']
            if not tasks:
                continue
            folder,expected = paths(root/'interaction',arm,config,plan,reused)
            table,_ = verified(folder,config['actor'],nominal,expected)
            for k in tasks:
                todo.append((label,k,(root/'confirm'/k[:2]/label,primary[label][k]),(folder,table[k])))
    check(len(todo)==160 and len({(a,k)for a,k,*_ in todo})==160,'Missing steering comparison')
    with ProcessPoolExecutor(max_workers=jobs)as pool:
        items = list(pool.map(compare,todo))
    held = [x for x in items if x['task'] in plan['groups']['unseen']]
    summary = dict(all=totals(items),held_ppo=totals([r for r in held if r['actor']!='frozen']),
                   held_frozen=totals([r for r in held if r['actor']=='frozen']))
    record_once(dest,dict(source=digest(root/'confirm/sealed.json'),study=digest(root/'interaction/plan.json'),
               script=digest(Path(__file__)),rows=items,summary=summary))
    for name,r in summary.items():
        print(name,r['ordered'],'of',r['n'],'before contact. Mass threshold transitions',
              r['to_low'],r['to_high'],r['count'])


if __name__=='__main__':
    ap=argparse.ArgumentParser(description=__doc__)
    for k in ('book','nominal','dest'):
        ap.add_argument(k,type=Path)
    ap.add_argument('--jobs',type=int,default=2)
    run(**vars(ap.parse_args()))
