"""Post-hoc diagnostic of the shared force-to-mass conversion on isolated cycles.

This code never exports controller parameters or reclassifies a trial. The
independent stationary mean and minimum have different definitions and may
both differ from the downstream scale receipt. No target uses a future receipt.
"""
import argparse
import math
from pathlib import Path

import numpy as np

from v3_cycle_courses import SEEDS, draws
from v3_cycle_design import final_check, read_plan
from v3_cycle_replay import load
from v3_cycle_run import HELD_OUT, digest
from v3_cycle_testbench import grid
from v3_cycle_train import record_once
from v3_dataset import check


THRESHOLD=600.
FIELDS=('estimate_kg','payload_kg','minimum_bucket_kg')


def sample(r):
    p=r['physical']
    values=[p.get(k)for k in FIELDS]
    check(all(x is None or math.isfinite(x) and x>=0. for x in values),'Invalid weighing')
    if None in values:
        return None
    x,carried,bucket=values
    return dict(estimate=x,mean=carried,minimum=bucket,screen=min(carried,bucket))


def fitted(rows):
    points=[sample(r)for r in rows]
    check(all(r['spec']['medium'] in ('sand','rock') for r in rows),'Test leakage')
    valid=[r for r in points if r is not None]
    x=np.asarray([r['estimate']for r in valid],float)
    check(len(x)>=3 and np.ptp(x)>0.,'Unidentified calibration')
    fits={}
    for k in ('mean','minimum','screen'):
        y=np.asarray([r[k] for r in valid])
        dx=x-x.mean()
        slope=float(dx@(y-y.mean())/(dx@dx))
        fits[k]=dict(slope=slope,intercept=float(y.mean()-slope*x.mean()))
    return dict(count=len(rows),measured=len(x),low=float(x.min()),high=float(x.max()),fits=fits)


def errors(x,y):
    check(len(x)==len(y)>0 and np.isfinite([x,y]).all(),'Invalid pair')
    delta=x-y
    return dict(bias=float(delta.mean()),mae=float(abs(delta).mean()),
                rmse=float(np.sqrt((delta**2).mean())),peak=float(abs(delta).max()),
                below=int((x<THRESHOLD).sum()),reference_below=int((y<THRESHOLD).sum()),
                below_only=int(((x<THRESHOLD)&(y>=THRESHOLD)).sum()),
                above_only=int(((x>=THRESHOLD)&(y<THRESHOLD)).sum()))


def evaluate(rows,cal):
    data=[sample(r) for r in rows]
    points=[p for p in data if p is not None]
    result=dict(n=len(rows),measured=len(points),missing=len(rows)-len(points))
    if points:
        x=np.asarray([v['estimate']for v in points])
        result.update(below_range=int((x<cal['low']).sum()),above_range=int((x>cal['high']).sum()))
        for key in ('mean','minimum','screen'):
            y=np.asarray([v[key]for v in points])
            coef=cal['fits'][key]
            after=coef['slope']*x+coef['intercept']
            result[key]=dict(raw=errors(x,y),affine=errors(after,y))
    return result


def calibrate(book,create):
    read_plan(book)
    path=book.parent/'weighing-model.json'
    check(not create or not (book.parent/'confirm').exists(),'Already exposed to test')
    train,dev,source=[],[],{}
    for seed in SEEDS:
        final_check(book,'adaptive',seed)
        for i in range(3,9):
            base=book/str(seed)/'adaptive'/f'save{i:02}'
            step=load(base/'step.json')
            u=load(base/'update.json')
            for key,data in [('train',train)]+([('dev',dev)] if i==8 else []):
                target=book/step[key]/'evaluation.json'
                actor=u['behavior'] if key=='train' else u['actor']
                evidence=u['evidence'] if key=='train' else step['evaluation']
                rows=load(target)
                specs=draws(i,seed,dev=key=='dev')
                check(digest(target)==evidence and set(rows)==set(specs)
                      and all(r['actor']==actor and r['spec']==specs[k] and
                              r['scope']==('tail' if i==3 else 'full')
                              for k,r in rows.items()),'Invalid known trial')
                source[str(target.relative_to(book))]=evidence
                data.extend(rows.values())
    check(len(train)==288 and len(dev)==24,'Incomplete known data')
    model=fitted(train)
    result=dict(plan=digest(book/'evaluation-plan.json'),source=source,
                code=digest(Path(__file__)),rule='OLS y = slope * estimate + intercept with no material inputs',
                targets=dict(mean='stable carried mean',minimum='stable in-bucket minimum',
                             screen='smaller of both reference masses'),
                model=model,training=evaluate(train,model),development=evaluate(dev,model),
                caveat='Chosen after known-material failures. No threshold or score changes. '
                       'Do not infer sensitivity to underfill from an all-positive validation set.')
    if create:
        record_once(path,result)
    else:
        check(load(path)==result,'Changed diagnostic calibration')
    return model


def test(book,nominal,out):
    model=calibrate(book,False)
    primary=book.parent/'confirm'
    panel,plan=grid(book,primary,nominal)
    result={}
    for m in ('adaptive','fixed','scalar','frozen','prior'):
        names=[m+str(s) for s in SEEDS]if m in ('adaptive','fixed','scalar')else [m]
        slices=dict(plan['groups'])
        for name,r in plan['planned'].items():
            slices.setdefault(r['medium'],[]).append(name)
        result[m]={g:evaluate([panel[a][k]for a in names for k in keys],model)
                   for g,keys in slices.items()}
        check(sum(result[m][g]['n'] for g in HELD_OUT)==result[m]['unseen']['n'],
              'Missing unseen family')
    record_once(out,dict(seal=digest(primary/'sealed.json'),
                         model=digest(book.parent/'weighing-model.json'),results=result))
    print('Held-out measurements',result['adaptive']['unseen'])


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('book',type=Path)
    group=parser.add_mutually_exclusive_group(required=True)
    group.add_argument('--calibrate',action='store_true')
    group.add_argument('--test',type=Path,nargs=2,metavar=('NOMINAL','OUTPUT'))
    args=parser.parse_args()
    if args.calibrate:
        print(calibrate(args.book,True))
    else:
        test(args.book,*args.test)
