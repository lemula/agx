"""Factorial response of net delivery to traceable policy parameter changes.

All estimates reuse the registered assignments. The two-by-two contrasts
refer to deploying different weights, not to a comparison of training methods.
"""
import argparse
from concurrent.futures import ProcessPoolExecutor
import csv
import io
import math
from pathlib import Path

import numpy as np

from v3_cycle_contrast import _interval, _resample, contrast
from v3_cycle_diagnostics import flat
from v3_cycle_distance import compare as compare_distance, evaluate
from v3_cycle_factor import metrics
from v3_cycle_force import episode
from v3_cycle_highheap import allocation, order, variant
from v3_cycle_interactions import complete, FIXED, PARTS
from v3_cycle_replay import load
from v3_cycle_run import digest
from v3_cycle_steering import audit
from v3_cycle_testbench import signature, verify_part
from v3_cycle_train import record_once
from v3_dataset import check

ORDER = ('00','10','01','11')
EFFECTS = {'both':(-1,0,0,1), 'first_at_zero':(-1,1,0,0), 'first_at_one':(0,0,-1,1),
           'second_at_zero':(-1,0,1,0), 'second_at_one':(0,-1,0,1), 'interaction':(1,-1,-1,1)}


def register_source(book,nominal):
    """Bind a fresh public high-heap run to the planned g4 reuse before blind deployment."""
    root=book.parent
    dest=root/'joint-high/design.json'
    check(dest.is_file() or not (root/'confirm').exists(),'Cannot register after exposure')
    tasks,_,parents=allocation(book,nominal,'known')
    groups={}
    for name,assigned in tasks.items():
        label=name if name!='g4' else 's417n08'
        path=label+'.npz'
        a,b=(root/k/path for k in ('blend','joint-high'))
        for kind,actor in [('blend',a),('joint-high',b)]:
            variant(parents[name],nominal,actor,kind)
            if name!='g4':
                folder=root/kind/name
                verify_part(folder,digest(actor),nominal,assigned,'diagnostic')
                check(signature(folder,assigned)==load(folder/'verified.json'),'Unverified source')
        groups[name]=dict(parent=digest(a),actor=digest(b),path=path,tasks=assigned,
                          role='negative' if name=='g4' else 'diagnostic')
    orders={part:order(tasks,part,'joint-high') for part in ('known','sealed')}
    if dest.exists():
        pilot=load(dest)
        check(groups==pilot['groups'] and orders==pilot['orders'],'High-heap source mismatch')
    else:
        record_once(dest,dict(groups=groups,orders=orders,source=digest(book/'evaluation-plan.json'),
                               known=digest(root/'highheap-known.json'),
                               code=digest(Path(__file__).with_name('v3_cycle_highheap.py'))))
    print('Verified high-heap assignment',digest(dest))


def layout(part):
    check(part in PARTS, 'Unknown factor')
    updated = list(FIXED[1:])
    if part=='joint':
        return {'00':['frozen'], '10':updated, '01':['joint-frozen'],
                '11':['joint-'+s for s in updated]}
    return {'00':['frozen'], '10':['neural-'+s for s in updated],
            '01':['gains-'+s for s in updated], '11':updated}


def slice_panel(panel, part, names):
    check(names and len(set(names))==len(names),'Empty or duplicate template')
    return {cell:{(a[-3:] if len(labels)>1 else 'fixed'):{n:panel[a][n] for n in names}
                  for a in labels} for cell,labels in layout(part).items()}


def effects(rates):
    check(set(rates)==set(ORDER), 'Missing factorial cell')
    return {key:sum(rates[k]*v for k,v in zip(ORDER,c)) for key,c in EFFECTS.items()}


def draw_effects(arms, cluster, count=10000, seed=4105):
    """Share both sets of multinomial draws across all four conditions.

    Singleton policies are indexed only by template. The multiplicity of the
    seed draws cancels in every ratio. Never count a singleton trial thrice.
    """
    check(set(arms)==set(ORDER) and type(count) is int and count>0 and cluster, 'Missing assignments')
    seeds, names = sorted(arms['11']),sorted(cluster)
    keys = list(dict.fromkeys(cluster[k] for k in names))
    indices = [keys.index(cluster[k]) for k in names]
    check(len(seeds)==3 and len(arms['00'])==1 and sorted(arms['10'])==seeds,
          'Expected three paired seeds and one frozen comparator')
    columns,expected = {},{}
    for cell, arm in arms.items():
        check(sorted(arm)==seeds or (cell in ('00','01') and set(arm)==set(arms['00'])), 'Unpaired seed')
        for sample in arm.values():
            check(set(sample)==set(names), 'Missing template')
            for k,r in sample.items():
                check(r['spec']==expected.setdefault(k,r['spec']) and type(r['passed']) is bool,
                      'Unrelated deployment')
                if r['passed']:
                    check(r['kg'] is not None and 0.<r['kg']<float('inf') and
                          r['seconds'] is not None and 0.<r['seconds']<155.,
                          'Invalid delivered mass or duration')
        for field in ('kg','seconds'):
            def cost(r):
                return r[field] if r['passed'] else (0. if field=='kg' else 155.)
            block = [[cost(arm[j][n]) for n in names]for j in sorted(arm)]
            columns[cell+field] = np.broadcast_to(np.asarray(block,float),(len(seeds),len(names)))
    data = _resample(columns,indices,count,seed)
    rates = {k:3.6*data[k+'kg']/data[k+'seconds'] for k in ORDER}
    by_seed = {}
    for j,s in enumerate(seeds):
        q = {k:3.6*columns[k+'kg'][j].sum()/columns[k+'seconds'][j].sum() for k in ORDER}
        by_seed[s] = dict(rates={k:float(v) for k,v in q.items()},
                          effects={k:float(v)for k,v in effects(q).items()})
    return dict(cluster_count=len(keys), seeds=seeds, draws=count, resampling_seed=seed,
                rates={k:float(v[0]) for k,v in rates.items()}, by_seed=by_seed,
                effects={k:_interval(v,True) for k,v in effects(rates).items()})


def trace(task):
    label,folder,k,r = task
    force, steering = episode(folder,k,r), audit(folder,k,r)
    route = evaluate(folder/k)
    check(route['spec']==r['spec'] and r['physical']['lpv_solves']==0., 'Changed route or controller')
    return label,k,dict(force=force,steering=steering,route=route)


def totals(arms, stats):
    check(arms.keys()==stats.keys() and all(group.keys()==stats[s].keys() for s,group in arms.items()),
          'Missing trace')
    rows = [r for group in arms.values() for r in group.values()]
    records = [r for group in stats.values() for r in group.values()]
    base = metrics(rows)
    check(len(records)==len(rows) and base['measured']==sum(r['force']['steps']>0 for r in records),
          'Invalid force window')
    base.update(dual_ticks=sum(v['force']['both'] or 0 for v in records) if base['measured'] else None,
                dual_runs=sum(bool(v['force']['both']) for v in records) if base['measured'] else None,
                drive_corrections=sum(v['drive']['drive_guard'] for v in rows),
                longest_steering_ticks=max(v['steering']['longest_steps'] for v in records),
                no_exit=sum(not v['exit_ok'] for v in rows),
                collisions=sum(v['physical']['hits']>0 for v in rows),
                complete_routes=sum(r['route']['route_complete'] for r in records))
    return base


def summaries(panel, stats, plan, part, names):
    groups=slice_panel(panel,part,names)
    extra=slice_panel(stats,part,names)
    cluster={k:plan['cluster'][k]for k in names}
    result=draw_effects(groups,cluster)
    result['cells']={c:totals(groups[c],extra[c])for c in ORDER}
    for c,r in result['cells'].items():
        check(math.isclose(r['qeff_tph'],result['rates'][c],abs_tol=1.e-9), 'Rate mismatch')
    for left,right,key in (('00','10','first_at_zero'),('01','11','first_at_one'),
                           ('00','01','second_at_zero'),('10','11','second_at_one')):
        alternate=contrast(groups[left],groups[right],cluster=cluster)
        v=alternate['paired']['qeff_diff_tph']
        other=result['effects'][key]
        check(math.isclose(other['point'],v['point'],abs_tol=1.e-9),'Contrast mismatch')
        # Two singleton arms have no crossed seed dimension, so their draw
        # sequence differs even though their point estimates must agree.
        if len(groups[right])>1:
            check(np.allclose(v['ci95'],other['ci95'],atol=1.e-8,rtol=0.),'Resampling mismatch')
    return result


def assemble(book, nominal, jobs=4):
    check(jobs>0, 'Invalid worker count')
    root, spec, panel, plan, sources = complete(book,nominal)
    check(spec['resampling']['draws']==10000 and spec['resampling']['seed']==4105 and
          plan['max_ticks']==15500, 'Resampling or failure cost changed')
    stats = {a:{} for a in sources}
    tasks = [(a,folder,k,panel[a][k]) for a,paths in sources.items() for k,folder in paths.items()]
    check(len(tasks)==464, 'Incorrect number of unique trajectories')
    with ProcessPoolExecutor(jobs) as pool:
        for a,k,r in pool.map(trace,tasks):
            stats[a][k]=r
    rows=[]
    for a,paths in sources.items():
        for k,folder in paths.items():
            r = flat(a,plan['cluster'][k],panel[a][k],155.)
            d = stats[a][k]
            r.update(source=str(folder.relative_to(root.parent)),index=digest(folder/(k+'.index.json')),
                     both=d['force']['both'], longest_steering=d['steering']['longest_steps'],
                     drive_guard=panel[a][k]['drive']['drive_guard'],
                     complete_route=d['route']['route_complete'])
            rows.append(r)
    f=io.StringIO(newline='')
    writer=csv.DictWriter(f,fieldnames=list(rows[0]))
    writer.writeheader()
    writer.writerows(rows)
    target=root/'rollouts.csv'
    payload=f.getvalue().encode()
    if not target.exists():
        with target.open('xb')as out:
            out.write(payload)
    check(target.read_bytes()==payload,'Changed trial table')
    output=dict(plan=digest(root/'plan.json'),evidence=digest(root/'evidence.json'),
                table=digest(target),labels={p:layout(p) for p in PARTS},
                notes=['Engineering: first=PPO, second=joint speed and steering setting.',
                       'Components: first=updated neural weights, second=updated gains.',
                       'A fixed shared baseline has only one measurement per template.',
                       'Success and rates include all failures. Undefined pose observations are not zeros.',
                       'Only two site clusters at the highest pile. Intervals are exploratory.'])
    unseen=plan['groups']['unseen']
    groups=dict(unseen=unseen,all=list(plan['planned']),familiar=plan['groups']['familiar'],
                highest=[k for k in plan['planned'] if k.startswith('g4')])
    output['joint']={k:summaries(panel,stats,plan,'joint',z) for k,z in groups.items()}
    output['components']=dict(unseen=summaries(panel,stats,plan,'components',unseen))
    routes = {a:{k:v['route'] for k,v in records.items()}for a,records in stats.items()}
    pair=slice_panel(routes,'joint',unseen)
    roster={k:plan['cluster'][k] for k in unseen}
    output['distance']={x+'-'+y:compare_distance(pair[x],pair[y],cluster=roster)
                        for x,y in (('00','01'),('10','11'),('01','11'))}
    record_once(root/'report.json',output)
    for part in PARTS:
        print(part,output[part]['unseen']['rates'],output[part]['unseen']['effects']['interaction'])


if __name__=='__main__':
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument('book',type=Path)
    cli.add_argument('nominal',type=Path)
    cli.add_argument('--jobs',type=int,default=4)
    cli.add_argument('--register-source',action='store_true',
                     help='Record the existing high-heap actor and paired trial roster before registration')
    args=cli.parse_args()
    if args.register_source:
        register_source(args.book,args.nominal)
    else:
        assemble(args.book,args.nominal,args.jobs)
