"""Supplemental high-heap factorial and independent, paired pose challenges.

Only mean actions from pre-selected final adaptive checkpoints. No selection
by outcome, no changes to training, evaluation or the existing deployment arms.
"""
import argparse
from pathlib import Path

import numpy as np

from v3_cycle_design import artifact, MARK, read_plan, SEEDS
from v3_cycle_highheap import variant
from v3_cycle_interactions import complete, verified
from v3_cycle_replay import load
from v3_cycle_run import CycleActor, digest, HELD_OUT, run_group, trial, write
from v3_cycle_testbench import pending, verify_cell
from v3_cycle_train import record_once
from v3_dataset import check

GROUPS = ('factor', 'poses')
MODES = ('original', 'speed', 'return', 'joint')


def new_tasks():
    """Twelve distinct high-heap pose clusters. Each sees every held-out material.

    Rotate the weight assignment so that every station by seed by material
    combination occurs exactly twice. Compare the same actor within a pair.
    """
    rng = np.random.default_rng(1800549)
    tasks = {}
    for j,route in enumerate(('S','R')):
        offsets = [r for _ in range(2) for r in rng.permutation(3).tolist()]
        for i in range(6):
            idx = 2*i+j
            lo = 1.065+i*.035/6.
            height = round(float(rng.uniform(lo,lo+.035/6.)),6)
            signs = np.where(rng.integers(0,2,3),1.,-1.)
            delta = signs*rng.uniform([.065,.050,.009],[.132,.125,.018])
            pose = ([-10.,-12.8,0.]+delta).round(6).tolist()
            for v,medium in enumerate(sorted(HELD_OUT)):
                name = f'u{i+1}'+route+MARK[medium]
                spec = trial(route,medium,height,42111700+idx,spawn=pose)
                tasks[name] = dict(seed=SEEDS[(offsets[i]+v)%3],task=spec,cluster=name[:3])
    return tasks


def layout(plan):
    """Explicitly list the 70 reused and 122 additional physical rollouts."""
    previous = {k:t for k,t in plan['planned'].items() if k.startswith('g4')}
    poses = new_tasks()
    arms = {}
    for seed in SEEDS:
        for mode in MODES:
            source = ('main' if mode=='original' else 'interaction' if mode=='joint'
                      else 'blend' if seed==417 and mode=='speed' else None)
            name = mode+str(seed)
            new = {k:v['task'] for k,v in poses.items()
                   if v['seed']==seed and mode in ('original','joint')}
            arms[name] = dict(seed=seed,mode=mode,reused=source,
                              factor={} if source else previous,poses=new)
    rng = np.random.default_rng(45236711)
    sequence = {}
    for part,base in zip(GROUPS,(previous,poses)):
        order = []
        for k in rng.permutation(sorted(base)).tolist():
            names = sorted(x for x,r in arms.items() if k in r[part])
            order.extend([[a,k]for a in rng.permutation(names).tolist()])
        sequence[part] = order
    check(len(previous)==10 and len(poses)==36 and [len(sequence[k]) for k in GROUPS]==[50,72],
          'Expected 122 additional high-heap runs')
    check(not {v['task']['seed']for v in poses.values()} & {v['seed']for v in plan['planned'].values()},
          'Pose reuse')
    return dict(arms=arms,sequence=sequence,previous=previous,poses=poses,
                primary='Paired strict completion, all new high-heap assignments. Joint minus original.',
                secondary='Low-carry peak differences on complete windows, missing separately, '
                          'both-cylinder saturation, interventions and net delivery under 155 s failure charge.',
                factorial='2-by-2, speed and return. Same deployed weights. Only 2 g4 clusters.',
                sampling='Bootstrap 6 clusters per route with replacement, preserve all 3 materials and '
                         'their assigned actors within each cluster. Fixed deployed weights.',
                seed=46733,draws=10000,scope='Supplementary after known failures. Same site and material presets.')


def return_only(source,target,nominal,create=False):
    CycleActor(source,digest(nominal))
    with np.load(source,allow_pickle=False) as raw:
        vals = dict(raw)
    vals['log_turn'][2] = np.log(.050)
    if create:
        with target.open('xb') as stream:
            np.savez_compressed(stream,**vals)
    with np.load(target,allow_pickle=False) as raw:
        check(len(raw.files)==len(vals) and set(raw.files)==set(vals) and
              all((raw[k].shape,raw[k].dtype,raw[k].tobytes())==(x.shape,x.dtype,x.tobytes())
                  for k,x in vals.items()),'Modified return actor')
    CycleActor(target,digest(nominal))


def weights(book,arm):
    seed = str(arm['seed'])
    return {'original':artifact(book,'adaptive'+seed),
            'speed':book.parent/'blend'/('s'+seed+'n08.npz'),
            'return':book.parent/'stress'/('return'+seed+'.npz'),
            'joint':book.parent/'interaction'/('joint-adaptive'+seed+'.npz')}[arm['mode']]


def design(book,nominal,create=False):
    out = book.parent
    spec = layout(read_plan(book))
    check(digest(nominal)==load(book/'draws.json')['nominal'], 'Changed dynamics')
    if create:
        check(not (out/'confirm').exists(), 'Register before first unseen trial')
        (out/'stress').mkdir(exist_ok=False)
    links = load(out/'interaction/plan.json')['arms']
    for arm in spec['arms'].values():
        original = artifact(book,'adaptive'+str(arm['seed']))
        label = 'joint-adaptive'+str(arm['seed'])
        check(links[label]['parent']==digest(original),'Unknown parent')
        dest = weights(book,arm)
        if arm['mode']=='return':
            return_only(original,dest,nominal,create)
        elif arm['mode'] in ('joint','speed'):
            joint = arm['mode']=='joint'
            variant(original,nominal,dest,'joint-high' if joint else 'blend')
            check(not joint or links[label]['actor']==digest(dest),'Changed joint treatment')
        else:
            check(dest==original,'Changed original')
        arm.update(actor=digest(dest),parent=digest(original))
    check(spec['arms']['speed417']['actor']==load(out/'joint-high/design.json')['groups']['g4']['parent'],
          'Unmatched existing speed-only arm')
    spec.update(script=digest(Path(__file__)),nominal=digest(nominal),
                main=digest(book/'evaluation-plan.json'),crossed=digest(out/'interaction/plan.json'))
    target = out/'stress/plan.json'
    if create:
        write(target,spec)
    check(load(target)==spec,'Modified stress allocation')
    return spec


def inputs(book,nominal):
    spec = design(book,nominal)
    _,_,panel,_,sources = complete(book,nominal)
    out = book.parent
    check((out/'interaction/report.json').is_file(),'Finish crossed deployments first')
    root = out/'stress'
    table = {}
    for name,arm in spec['arms'].items():
        source = arm['reused']
        if not source:
            continue
        label = 'adaptive'+str(arm['seed'])
        if source=='blend':
            folder = out/'blend/g4'
            rows,_ = verified(folder,arm['actor'],nominal,spec['previous'])
            table[name] = {k:(r,folder) for k,r in rows.items()}
        else:
            a = ('joint-' if source=='interaction' else '')+label
            table[name] = {k:(panel[a][k],sources[a][k]) for k in spec['previous']}
        check(all(r['actor']==arm['actor'] and r['spec']==spec['previous'][k]
                  for k,(r,_) in table[name].items()),'Mismatched reuse')
    return root,spec,table


def dispatch(book,nominal,part,start,count,projects,jobs):
    root,spec,_ = inputs(book,nominal)
    sequence = spec['sequence'][part]
    check(0<len(projects)<=4 and jobs>0 and 0<=start<start+count<=len(sequence),'Bad stress block')
    if part=='poses':
        for a,r in spec['arms'].items():
            if r['factor']:
                verified(root/'factor'/a,r['actor'],nominal,r['factor'])
    directory = root/part
    directory.mkdir(exist_ok=True)
    models,todo = {},{}
    for a,arm in spec['arms'].items():
        if arm[part]:
            models[a] = weights(book,arm)
            todo[a] = set(pending(directory/a,models[a],nominal,arm[part],role='negative'))
    check(not any(k in todo[a] for a,k in sequence[:start]),'Missing earlier high-heap trial')
    for j in range(start,start+count,12):
        queue = [(directory/a,models[a],[k]) for a,k in sequence[j:min(start+count,j+12)] if k in todo[a]]
        if queue:
            run_group(queue,nominal,projects)
    if start+count==len(sequence):
        for name,actor in models.items():
            arm = spec['arms'][name]
            verify_cell(directory/name,actor,nominal,arm[part],jobs,role='negative')
            verified(directory/name,arm['actor'],nominal,arm[part])


def all_cases(book,nominal):
    root,spec,table = inputs(book,nominal)
    evidence = {}
    results = {}
    for part in GROUPS:
        part_rows = dict(table) if part=='factor' else {}
        for a,r in spec['arms'].items():
            if not r[part]:
                continue
            folder = root/part/a
            data,proof = verified(folder,r['actor'],nominal,r[part])
            evidence[part+'/'+a] = proof
            check(a not in part_rows,'Duplicate treatment')
            part_rows[a] = {k:(v,folder)for k,v in data.items()}
        results[part] = part_rows
    check([sum(map(len,results[k].values()))for k in GROUPS]==[120,72],'Incomplete high-heap matrix')
    record_once(root/'evidence.json',dict(plan=digest(root/'plan.json'),source=evidence,
                previous=digest(root.parent/'interaction/evidence.json'),
                primary=digest(root.parent/'confirm/sealed.json')))
    return root,spec,results


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('book',type=Path)
    cli.add_argument('nominal',type=Path)
    cli.add_argument('projects',type=Path,nargs='*')
    mode = cli.add_mutually_exclusive_group(required=True)
    mode.add_argument('--prepare',action='store_true')
    mode.add_argument('--part',choices=GROUPS)
    mode.add_argument('--audit',action='store_true')
    cli.add_argument('--start',type=int,default=0)
    cli.add_argument('--count',type=int,default=1)
    cli.add_argument('--jobs',type=int,default=4)
    args = cli.parse_args()
    if args.prepare:
        check(not args.projects,'Prepare without simulators')
        design(args.book,args.nominal,True)
        print('Registered',digest(args.book.parent/'stress/plan.json'))
    elif args.part:
        dispatch(args.book,args.nominal,args.part,args.start,args.count,args.projects,args.jobs)
    else:
        check(not args.projects,'Audit without simulators')
        all_cases(args.book,args.nominal)
        print('Verified 120 factorial and 72 additional high-heap trials')


if __name__=='__main__':
    main()
