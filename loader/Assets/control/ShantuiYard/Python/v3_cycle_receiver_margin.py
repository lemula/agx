"""Follow up the high-heap u2SW failure. Do not change a permit, cost or trajectory.

The lateral margin is measured at accepted Dock ticks inside the 25 mm
longitudinal tolerance. Truth is joined only after the decision, at 20 Hz.
"""
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from statistics import median
import argparse

import numpy as np

from v3_cycle_archive import open_prefix
from v3_cycle_audit import _read
from v3_cycle_docking import readiness
from v3_cycle_replay import file, load
from v3_cycle_run import digest
from v3_cycle_train import record_once
from v3_dataset import check

MODES = ('original', 'joint', 'effort', 'conditional', 'speed')


def lateral(seq, truth, y):
    positions = [(q['tick'],q['obs']['y']) for q in seq if abs(q['obs']['x']-8.70)<=.025]
    measured = [(t,v,truth[t]['y']) for t,v in positions if t%5 == 0]
    best = min(positions, key=lambda p:abs(p[1]-y), default=None)
    return dict(positions=len(positions), sampled=len(measured), closest_tick=best[0] if best else None,
                best_margin_mm=(100.-1000.*abs(best[1]-y)) if best else None,
                nearest_obs20_mm=min((1000.*abs(v-y) for t,v,u in measured), default=None),
                nearest_truth20_mm=min((1000.*abs(u-y) for t,v,u in measured), default=None),
                worst_mismatch_mm=max((1000.*abs(u-v) for t,v,u in measured), default=None))


def inspect_case(job):
    mode, folder, name, task, proof = job
    row = load(folder/'evaluation.json')[name]
    spec = load(folder/'protocol.json')
    index = digest(folder/(name+'.index.json'))
    signed = load(folder/'verified.json')
    check(row['spec']==spec['trials'][name]==task and not task['sample'] and
          row['actor']==spec['actor']==proof['actor'] and row['passed']==proof['passed'] and
          index==signed['archives'][name]==proof['evidence'] and
          signed['results']==digest(folder/'evaluation.json') and
          signed['protocol']==digest(folder/'protocol.json'), 'Unmatched receiver evidence')
    n = row['ticks']
    with open_prefix(folder,name) as p:
        step,rows,exe,truth,_,writers = _read(p,folder/('plan_'+task['program']+'.json'))
        check(len(exe)==n+1 and exe[-1]['accepted']=='0' and writers==row['physical']['writers']
              and all(r['travel']['writer']=='cycle' for r in rows[:n]), 'Incomplete accepted commands')
        seq = [r for r in rows[:n] if r['stage_pre']=='Dock']
        check(len(seq)==row['drive']['stage_steps'].get('Dock',0),'Discontinuous Dock records')
        with np.load(file(p,'shadow.npz'),allow_pickle=False) as z:
            check(np.array_equal(z['tick'],np.arange(0,len(rows),5))and
                  str(z['actor_sha256'])==row['actor'], 'Receiver policy mismatch')
            x = z['observation']
            measured = {q['tick']:float(x[q['tick']//5,74]) for q in seq if q['tick']%5==0}
        msg = 'RuntimeError: '+step['hopper']+' level expired'
        expired = any(line.startswith(f'Haul {n/100:.2f}s #1 Fault ') and msg in line
                      for line in file(p,'log').read_text(errors='replace').splitlines())
    out = dict(mode=mode, key=name, evidence=index, passed=row['passed'], ticks=n, missing_end=len(rows)==n,
               final=exe[-1]['stage'], hopper=step['hopper'], expired=expired, dock=None, lateral=None)
    if not seq:
        check(not row['passed'] and not expired, 'Successful cycle without a dock')
        return out
    poses = {int(t['tick']):t for t in truth}
    dock = readiness(seq, measured, poses, step['dock_y'], step['hopper'], row['physical']['estimate_kg'])
    marginal = lateral(seq, poses, step['dock_y'])
    check(dock['x_ok']==marginal['positions'] and
          bool(dock['xy_ok'])==(marginal['best_margin_mm'] is not None and marginal['best_margin_mm']>=0) and
          (not row['passed'] or dock['trigger']), 'Inconsistent command window')
    if expired and rows[n-1]['stage_pre']=='Dock':
        check(len(rows)==n and dock['max_depth_age']==1800 and dock['last']==n-1 and
              n-seq[-1]['sensor_ticks']['free_height']==1801 and not dock['trigger'] and
              exe[-1]['stage']=='Fault','No matching stale level frame at approach')
    out.update(dock=dock, lateral=marginal)
    return out


def summary(records):
    docks = [x['dock'] for x in records if x['dock'] is not None]
    margins = [x['lateral']['best_margin_mm'] for x in records if x['lateral'] and x['lateral']['positions']]
    return dict(n=len(records), dock=len(docks), trigger=sum(v['trigger'] for v in docks),
                measurable=len(margins), no_overlap=sum(v<0 for v in margins),
                median_margin_mm=median(margins) if margins else None,
                worst_margin_mm=min(margins,default=None), expired=sum(x['expired'] for x in records))


def report(main, gate, speed, jobs):
    p = load(speed/'plan.json')
    current = load(speed/'report.json')
    table = {g['key']:g for g in current['cases']}
    extra = {g['key']:g for g in load(main/'effort/report.json')['cases']}
    check(len(table)==len(extra)==36 and set(table)==set(extra) and jobs>0,'Missing pose comparisons')
    tasks = []
    for s,k in p['order']:
        task = p['cells'][s][k]
        check(table[k]['spec']==task==extra[k]['spec'] and
              table[k]['seed']==int(s)==extra[k]['seed'], 'Different receiver task')
        folders = dict(speed=speed/s,conditional=gate/'poses'/s,effort=main/'effort'/s)
        for m in MODES:
            folder = folders.get(m,main/'stress/poses'/(m+s))
            source = extra if m=='effort' else table
            tasks.append((m,folder,k,task,source[k]['modes'][m]))
    with ProcessPoolExecutor(jobs) as pool:
        cases = list(pool.map(inspect_case,tasks))
    check(len({(v['key'],v['mode'])for v in cases})==180, 'Missing receiver trace')
    totals = {m:summary([x for x in cases if x['mode']==m]) for m in MODES}
    record_once(speed/'receivers.json',dict(script=digest(Path(__file__)), speed=digest(speed/'report.json'),
                effort=digest(main/'effort/report.json'),totals=totals,cases=cases))
    for m in MODES:
        print(m,totals[m])


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    for item in ('main','gate','speed'):
        parser.add_argument(item,type=Path)
    parser.add_argument('--jobs',type=int,default=3)
    params=parser.parse_args()
    report(params.main,params.gate,params.speed,params.jobs)
