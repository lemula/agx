"""Stricter evidence of post-weigh steering in the registered conditional comparison.

Revisit only the g4 comparison with a common speed response. Restrict
mechanistic counts to identical measured history through the first action,
an observed steering-only change, and a matching accepted command axis in
the very same 50 ms interval. Keep all 30 pairs in the deployment costs.
"""
import argparse
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from v3_cycle_archive import open_prefix
from v3_cycle_factor import first_shift
from v3_cycle_material import _trial
from v3_cycle_replay import load
from v3_cycle_run import digest
from v3_cycle_train import record_once
from v3_dataset import check


def qualify(x,y,baseline,gated):
    first = first_shift(x,y)
    tick,cmd = first['action_tick'],first['command_tick']
    axes = np.flatnonzero(x['cmd'][cmd]!=y['cmd'][cmd]).tolist() if cmd is not None else []
    window = bool(tick is not None and cmd is not None and tick<=cmd<tick+5)
    valid = bool(tick is not None and all(t['obs'][tick//5,119]==1. for t in (x,y)))
    matched_force = bool(tick is not None and np.array_equal(x['force'][:tick+1],y['force'][:tick+1]))
    matched_pose = bool(tick is not None and np.array_equal(x['pose'][:tick+1],y['pose'][:tick+1]))
    weight = bool(tick is not None and baseline['weigh']==gated['weigh']<=tick and
                  baseline['estimate']==gated['estimate'] and baseline['minimum']==gated['minimum']
                  and baseline['mean']==gated['mean'])
    ok = first['matched'] and first['axes']==axes==[1] and window and valid and weight
    return dict(first=first,receipt_axes=axes,in_window=window,active=valid,force=matched_force,
                pose=matched_pose,weight=weight,strict=bool(ok and matched_force and matched_pose))


def trace(args):
    record,root,book = args
    k,s = record['key'],str(record['seed'])
    ref = book.parent/('blend/g4'if s=='417'else 'stress/factor/speed'+s)
    new = root/'factor'/s
    data = []
    for folder,label in ((ref,'speed'),(new,'conditional')):
        check(digest(folder/(k+'.index.json'))==record['modes'][label]['evidence'],
              'Mismatched indexed receipt')
        with open_prefix(folder,k)as f:
            series = _trial(f)
        check(series['identity'][1]==record['modes'][label]['actor'],'Wrong actor')
        data.append(series)
    check(data[0]['identity']==data[1]['identity'],'Different speed-only parent or sampling')
    details = qualify(*data,record['modes']['speed'],record['modes']['conditional'])
    old = record['prefix']['speed']
    check(details['first']==old['first'] and (not details['strict'] or
          (old['exact'] and old['steering_first'] and old['estimate_equal'])),'Inconsistent chronology')
    return dict(key=k,seed=s,**details)


def run(book,root,jobs=2):
    report = load(root/'report.json')
    check(jobs>0 and report['plan']==digest(root/'plan.json') and
          report['evidence']==digest(root/'evidence.json'),'Unrecognized summary')
    work = [(r,root,book)for r in report['cases']if r['part']=='factor']
    check(len(work)==30,'Incomplete g4 comparison')
    with ProcessPoolExecutor(max_workers=jobs)as pool:
        rows = list(pool.map(trace,work))
    counts = {k:sum(r[k]for r in rows) for k in ('in_window','active','weight','force','pose','strict')}
    record_once(root/'trace.json',dict(report=digest(root/'report.json'),source=digest(Path(__file__)),
                rows=rows,counts=counts))
    print('g4, loaded steering only',counts)


if __name__=='__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    for k in ('book','root'):
        cli.add_argument(k,type=Path)
    cli.add_argument('--jobs',type=int,default=2)
    run(**vars(cli.parse_args()))
