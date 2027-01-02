"""Transfer check on unmodified PPO histories, before any new deployment.

Readout predicts the later lift-force estimate. It is not a bucket scale.
No estimator fitting or parameter update is allowed here.
"""
import argparse
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from itertools import combinations
from math import fsum, isfinite
from pathlib import Path
from statistics import fmean

from v3_cycle_archive import open_prefix
from v3_cycle_mass_report import history, arm_path, VARIANTS, WINDOWS
from v3_cycle_material import _trial
from v3_cycle_replay import load
from v3_cycle_run import CycleActor, digest, HELD_OUT
from v3_cycle_testbench import grid
from v3_cycle_train import record_once
from v3_dataset import check


def one(task):
    book,nominal,root,s,k,cluster,r,coefficient = task
    arm = 'adaptive'+s
    folder = book.parent/'confirm'/k[:2]/arm
    models = {}
    for a in VARIANTS:
        path = arm_path(book,root,a+s)
        check(digest(path)==coefficient['actors'][a],'Unrecognized readout')
        models[a] = CycleActor(path,nominal)
    check(r['actor']==coefficient['actors']['original'] and r['name']==k and
          r['spec']['sample'] is None and r['scope']=='full','Invalid comparison')
    with open_prefix(folder,k) as prefix:
        raw = _trial(prefix)
        check(raw['identity']==(nominal,r['actor'],-1),'History identity changed')
        diag = history(raw,r,models,coefficient)
    label = r['physical'].get('estimate_kg')
    return dict(seed=s,task=k,cluster=cluster,index=digest(folder/(k+'.index.json')),
                medium=r['spec']['medium'],passed=r['passed'],estimate_kg=label,replay=diag)


def coverage(cases,slot):
    pairs = []
    for r in cases:
        x = r['estimate_kg']
        if x is None or not r['replay']:
            continue
        y = r['replay']['predicted_kg'][slot]
        if y is not None:
            check(isfinite(x) and isfinite(y),'Nonfinite estimate')
            pairs.append((x,y))
    result = dict(assigned=len(cases),valid=len(pairs))
    if not pairs:
        return result
    error = [y-x for x,y in pairs]
    low = [y-x for x,y in pairs if x<600.]
    result.update(rmse=fmean(x*x for x in error)**.5,mae=fmean(abs(x)for x in error),
                  bias=fmean(error),minimum=min(y for x,y in pairs),maximum=max(y for x,y in pairs),
                  below=len(low),detected=sum(x<600. and y<600. for x,y in pairs),
                  false_alarms=sum(x>=600. and y<600. for x,y in pairs),
                  below_bias=fmean(low) if low else None)
    return result


def relative(cases,slot):
    """Hold actor, starting pose, route and sensor seed fixed within each triple."""
    groups = defaultdict(list)
    for r in cases:
        groups[r['seed'],r['cluster']].append(r)
    errors,zero,order,shifts = [],[],[],[]
    for rows in groups.values():
        check(len(rows)==3 and {r['medium']for r in rows}==HELD_OUT,'Unpaired material triplet')
        labels = [r['estimate_kg'] for r in rows]
        pred = [r['replay']['predicted_kg'][slot] if r['replay'] else None for r in rows]
        if None in labels or None in pred:
            continue
        delta = [x-fmean(labels)for x in labels]
        forecast = [v-fmean(pred)for v in pred]
        errors.extend(x-y for x,y in zip(forecast,delta))
        zero.extend(delta)
        for i,j in combinations(range(3),2):
            order.append((pred[i]-pred[j])*(labels[i]-labels[j]))
        shifts.append(max(pred)-min(pred))
    check(len(order)==len(zero)==len(errors),'Incomplete comparisons')
    return dict(assigned=len(groups),valid=len(shifts),pairs=len(order),correct=sum(x>0 for x in order),
                ties=sum(x==0 for x in order),spread_kg=fmean(shifts) if shifts else None,
                no_separation_rmse=(fsum(x*x for x in zero)/len(zero))**.5 if zero else None,
                centered_rmse=(fsum(x*x for x in errors)/len(errors))**.5 if errors else None)


def audit(book,nominal,root,jobs=2):
    p = load(root/'plan.json')
    known = load(root/'fit.json')
    label = digest(nominal)
    check(p['fit']==digest(root/'fit.json') and label==p['nominal'] and
          p['previous_plan']==digest(book/'evaluation-plan.json'),'Changed training evidence')
    main = book.parent/'confirm'
    raw,spec = grid(book,main,nominal)
    items = [(book,label,root,s,k,spec['cluster'][k],raw['adaptive'+s][k],c)
             for s,c in sorted(known['seeds'].items()) for k in sorted(spec['planned'])]
    check(len(items)==120,'Expected all unmodified final PPO runs')
    with ProcessPoolExecutor(max_workers=jobs) as pool:
        rows = list(pool.map(one,items))
    splits = {k:[r for r in rows if r['task']in spec['groups'][k]]for k in ('familiar','unseen')}
    splits.update({m:[r for r in rows if r['medium']==m] for m in sorted(HELD_OUT)})
    result = dict(plan=digest(root/'plan.json'),source=digest(main/'sealed.json'),script=digest(Path(__file__)),
                  status='Post hoc held-trajectory diagnostic. No new closed-loop measurements.',
                  rows=rows,groups={k:{j:coverage(v,j) for j in WINDOWS}for k,v in splits.items()},
                  triples={j:relative(splits['unseen'],j) for j in WINDOWS})
    record_once(root/'transfer.json',result)
    print('Unseen at 0.6 m',result['groups']['unseen']['cross'])
    print('Same pose, different medium',result['triples']['cross'])


if __name__=='__main__':
    ap=argparse.ArgumentParser(description=__doc__)
    for name in ('book','nominal','root'):
        ap.add_argument(name,type=Path)
    ap.add_argument('--jobs',type=int,default=2)
    audit(**vars(ap.parse_args()))
