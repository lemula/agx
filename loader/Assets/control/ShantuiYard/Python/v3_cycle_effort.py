"""Supplementary turning-effort contrast after a stall on a known noisy trajectory.

Reuse every registered high-heap pose and joint actor in the stress panel.
No performance selection. Change one coordinate and run 36 new mean actions.
The three arms are fixed checkpoints, not three fresh training repetitions.
"""
import argparse
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from v3_cycle_design import SEEDS
from v3_cycle_interactions import verified
from v3_cycle_replay import load
from v3_cycle_run import CycleActor, digest, HELD_OUT, run_group, write
from v3_cycle_stress import all_cases, design, new_tasks, weights
from v3_cycle_stress_report import paired, resample, summarize_group
from v3_cycle_testbench import pending, verify_cell
from v3_cycle_train import record_once
from v3_dataset import check


COST = .012
ARMS = ('joint','effort')
SHUFFLE = 582177


def allocation(poses):
    check(poses == new_tasks(), 'Use all prespecified poses and the same checkpoints')
    cells = {}
    for s in SEEDS:
        samples = {k:v['task'] for k,v in poses.items() if v['seed']==s}
        check(len(samples)==12 and all(t['sample'] is None and t['medium'] in HELD_OUT
              and t['goal'] is None and not t['disable']for t in samples.values()),'Altered comparison')
        cells[str(s)] = samples
    order = np.random.default_rng(SHUFFLE).permutation(sorted(poses)).tolist()
    return cells, [[str(poses[k]['seed']),k] for k in order]


def change(source, dest, nominal, create=False):
    """The motion and safety interfaces are identical. Keep sampled tensors bitwise verifiable."""
    CycleActor(source,digest(nominal))
    with np.load(source,allow_pickle=False) as z:
        expected = dict(z)
    check(np.allclose(expected['slowdown'],[.25,.32],atol=1.e-7,rtol=0.) and
          np.isclose(np.exp(expected['log_turn'][2]),.05,atol=1.e-7,rtol=0.) and
          np.exp(expected['log_turn'][3])>COST,'Expected registered joint checkpoint')
    prev = float(np.exp(expected['log_turn'][3]))
    expected['log_turn'][3] = np.log(COST)
    if create:
        with dest.open('xb') as stream:
            np.savez_compressed(stream,**expected)
    with np.load(dest,allow_pickle=False) as z:
        check(len(z.files)==len(expected) and set(z.files)==set(expected) and all(
              (z[k].shape,z[k].dtype,z[k].tobytes())==(v.shape,v.dtype,v.tobytes())
              for k,v in expected.items()),'Another tensor changed')
    CycleActor(dest,digest(nominal))
    return prev


def register(book,nominal,create=False):
    part = design(book,nominal)
    root = book.parent/'effort'
    if create:
        check(not (book.parent/'confirm').exists(),'Must precede main deployment')
        root.mkdir()
    cells, sequence = allocation(part['poses'])
    models = {}
    for s,data in cells.items():
        base = part['arms']['joint'+s]
        parent = weights(book,base)
        dest = root/(s+'.npz')
        prev = change(parent,dest,nominal,create)
        check(data==base['poses'] and digest(parent)==base['actor'],'Changed joint treatment')
        models[s] = dict(parent=base['actor'],actor=digest(dest),before=prev)
    plan = dict(cells=cells,sequence=sequence,models=models,shuffle=SHUFFLE,coefficient=COST,
                script=digest(Path(__file__)),stress=digest(book.parent/'stress/plan.json'),
                statistics=digest(Path(__file__).with_name('v3_cycle_stress_report.py')),
                nominal=digest(nominal),bootstrap=part['seed'],draws=part['draws'],
                comparison='Effort 0.012 minus learned turning cost, both with joint speed and return.',
                endpoints='Strict full-cycle completion, credited rate and non-lock intervention fraction. '
                          'Also report loaded lift peaks, leg and lateral error with explicit missingness.',
                limitation='Additional mean-action deployments after joint controls, not randomized between arms. '
                           'Twelve high-heap clusters. Known failure motivated, descriptive only.')
    if create:
        write(root/'plan.json',plan)
    check(load(root/'plan.json')==plan,'Changed supplemental plan')
    return root,plan


def dispatch(book,nominal,projects,jobs):
    check(0<len(projects)<=4 and jobs>0,'Expected up to four private workers')
    root,plan = register(book,nominal)
    all_cases(book,nominal)
    todo = {s:set(pending(root/s,root/(s+'.npz'),nominal,data,role='negative'))
            for s,data in plan['cells'].items()}
    for i in range(0,len(plan['sequence']),12):
        queue = [(root/s,root/(s+'.npz'),[k]) for s,k in plan['sequence'][i:i+12] if k in todo[s]]
        if queue:
            run_group(queue,nominal,projects)
    for s,data in plan['cells'].items():
        verify_cell(root/s,root/(s+'.npz'),nominal,data,jobs,role='negative')
        verified(root/s,plan['models'][s]['actor'],nominal,data)


def standardized(groups):
    """Use the existing two-condition cluster bootstrap with explicit arm labels."""
    return [dict(g,modes=dict(original=g['modes']['joint'],joint=g['modes']['effort'])) for g in groups]


def _compare(job):
    s,key,a,b,root = job
    item = summarize_group(('poses',int(s),key,dict(original=a,joint=b),root))
    item['modes'] = dict(joint=item['modes']['original'],effort=item['modes']['joint'])
    item['shifts'] = dict(joint_effort=item['shifts']['original_joint'])
    return item


def summarize(book,nominal,jobs):
    root,plan = register(book,nominal)
    source,_,reference = all_cases(book,nominal)
    control = {g['key']:g for g in load(source/'report.json')['cases'] if g['part']=='poses'}
    tasks, proofs = [], {}
    for s,assignment in plan['cells'].items():
        records,proofs[s] = verified(root/s,plan['models'][s]['actor'],nominal,assignment)
        for k in sorted(assignment):
            tasks.append((s,k,reference['poses']['joint'+s][k],(records[k],root/s),root))
    with ProcessPoolExecutor(jobs) as pool:
        groups = list(pool.map(_compare,tasks))
    check(len(control)==len(groups)==len({g['key'] for g in groups})==36 and all(
          g['modes']['joint']==control[g['key']]['modes']['joint'] and
          g['seed']==control[g['key']]['seed'] and g['spec']==control[g['key']]['spec']
          for g in groups),'Stress control changed')
    stats = paired(groups,ARMS)
    stats['intervals'] = resample(standardized(groups),plan['draws'],plan['bootstrap'])
    stats['transitions'] = {k:sum(''.join(str(int(g['modes'][m]['passed']))for m in ARMS)==k
                              for g in groups) for k in ('00','01','10','11')}
    data = dict(plan=digest(root/'plan.json'),previous=digest(source/'report.json'),
                cases=groups,summary=stats,proofs=proofs)
    record_once(root/'report.json',data)
    print('Paired strict outcomes',stats['transitions'],stats['intervals'])


if __name__=='__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('book',type=Path)
    cli.add_argument('nominal',type=Path)
    cli.add_argument('mode',choices=('prepare','deploy','summarize'))
    cli.add_argument('projects',type=Path,nargs='*')
    cli.add_argument('--jobs',type=int,default=4)
    opt=cli.parse_args()
    if opt.mode=='deploy':
        dispatch(opt.book,opt.nominal,opt.projects,opt.jobs)
    else:
        check(not opt.projects and opt.jobs>0,'No simulation in this mode')
        if opt.mode=='prepare':
            root,_=register(opt.book,opt.nominal,True)
            print('Registered',digest(root/'plan.json'))
        else:
            summarize(opt.book,opt.nominal,opt.jobs)
