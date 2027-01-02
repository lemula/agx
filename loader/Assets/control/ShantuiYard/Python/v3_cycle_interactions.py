"""Secondary crossed deployment experiments. Register before any unseen trial.

No optimizer step and no selection by outcome. The common engineering change
is applied symmetrically to the initial and all three updated policies. Revert
parameter families on the same three trained networks for the second experiment.
"""
import argparse
from pathlib import Path

import numpy as np

from v3_cycle_arms import GAINS, STRUCTURE, transform
from v3_cycle_design import artifact, read_plan, SEEDS
from v3_cycle_highheap import variant
from v3_cycle_mechanism import MAIN
from v3_cycle_replay import load
from v3_cycle_run import CycleActor, digest, run_group, write
from v3_cycle_testbench import grid, pending, signature, verify_cell, verify_part
from v3_cycle_train import record_once
from v3_dataset import check

PARTS = ('joint', 'components')
TARGETS = {'neural':'base_gains', 'gains':'base_network'}
FIXED = ('frozen',) + tuple('adaptive'+str(s) for s in SEEDS)


def allocation(plan):
    """Register the full denominator, including all reused observations."""
    rng = np.random.default_rng(646032)
    arms = {}
    for label in FIXED:
        for kind in (('joint',) if label=='frozen' else ('joint','neural','gains')):
            name = kind+'-'+label
            part = 'joint' if kind=='joint' else 'components'
            targets = sorted(plan['planned'] if kind=='joint' else plan['groups']['unseen'])
            reuse = [k for k in targets if label==MAIN and k.startswith('g4')]
            arms[name] = dict(label=label, variant=kind, part=part,
                              targets=targets, reuse=reuse, new=[k for k in targets if k not in reuse])
    order = {}
    for part in PARTS:
        trials = []
        for k in rng.permutation(sorted(plan['planned'])).tolist():
            choices = [a for a,r in arms.items() if r['part']==part and k in r['new']]
            trials.extend([[a,k]for a in rng.permutation(choices).tolist()])
        order[part] = trials
    check([len(order[k]) for k in PARTS]==[150,132], 'Expected 282 additional deployments')
    return dict(arms=arms, sequence=order,
                endpoint='held-out Qeff in t/h using the original strict tests, 155 s per failure',
                joint='Frozen and PPO with both slowdown terms and steering return coefficient fixed. '
                      'Supplementary high-heap evidence on the two g4 site clusters is descriptive.',
                components='Within-checkpoint neural and analytic gain reversions. No re-training.',
                effects='11-00, 10-00, 11-01, 01-00, 11-10, 11-10-01+00, same draws for every cell',
                resampling=dict(seed=4105, draws=10000, clusters='site and pose crossed with training seed'),
                status='Registered during development before the unseen panel. Exploratory only.')


def validate_arrays(old, new, initial, kind):
    """The learned scale of exploration is dormant when deploying the mean."""
    check(kind in TARGETS and set(old)==set(new)==set(initial) and
          set(GAINS+STRUCTURE+('cycle_sigma',))<=set(old), 'Incompatible parameter families')
    for k,x in new.items():
        keep = k in STRUCTURE or k=='cycle_sigma' or ((k in GAINS)==(kind=='gains'))
        y = old[k] if keep else initial[k]
        check((x.shape,x.dtype,x.tobytes())==(y.shape,y.dtype,y.tobytes()), 'Wrong component '+k)
        if k in STRUCTURE:
            check(np.array_equal(old[k],initial[k]), 'Different inherited constants')


def design(book, nominal, root, *, create=False):
    plan = read_plan(book)
    spec = allocation(plan)
    initial = artifact(book,'frozen')
    check(digest(nominal)==load(book/'draws.json')['nominal'], 'Changed nominal dynamics')
    for name,arm in spec['arms'].items():
        label, kind = arm['label'], arm['variant']
        source = artifact(book,label)
        target = root/(name+'.npz')
        if label!='frozen':
            step = load(source.parent/'step.json')
            check(step['advance'] and step['method']=='adaptive' and step['number']==8 and
                  step['update']==digest(source.parent/'update.json') and
                  load(source.parent/'update.json')['actor']==digest(source), 'Wrong parent')
        if kind=='joint':
            variant(source,nominal,target,'joint-high',create)
        else:
            if create:
                transform(source,nominal,target,TARGETS[kind],initial)
            with (np.load(source,allow_pickle=False) as o, np.load(target,allow_pickle=False) as a,
                  np.load(initial,allow_pickle=False) as b):
                validate_arrays(dict(o),dict(a),dict(b),kind)
            CycleActor(target,digest(nominal))
        arm.update(parent=digest(source),actor=digest(target))
    original = book.parent
    check(spec['arms']['joint-'+MAIN]['actor']==load(original/'joint-high/design.json')['groups']['g4']['actor'],
          'Different high heap actor')
    return dict(spec, script=digest(Path(__file__)), design=digest(book/'evaluation-plan.json'),
                other_designs={k:digest(original/k) for k in ('joint-high/design.json',
                               'interventions/plan.json','repeat/plan.json')}, nominal=digest(nominal))


def paths(root, name, arm, plan, reused):
    planned = plan['planned']
    if not reused:
        return root/name,{k:planned[k] for k in arm['new']}
    check(arm['label']==MAIN and arm['reuse'], 'Unknown reused assignment')
    folder = root.parent/('joint-high/g4' if arm['variant']=='joint'
                         else 'interventions/'+TARGETS[arm['variant']])
    return folder,{k:t for k,t in planned.items() if k.startswith('g4')}


def verified(folder, actor, nominal, expected):
    verify_part(folder,actor,nominal,expected,role='negative')
    evidence = signature(folder,expected)
    check(evidence==load(folder/'verified.json'),'Missing supplemental receipts')
    rows = load(folder/'evaluation.json')
    check(set(rows)==set(expected) and all(r['actor']==actor and r['spec']==expected[k]
          and r['name']==k and r['spec']['sample'] is None and r['scope']=='full'
          for k,r in rows.items()), 'Mismatch between evaluation and supplemental assignment')
    return rows, evidence


def check_inputs(book, nominal):
    out = book.parent
    root = out/'interaction'
    spec = design(book,nominal,root)
    check(spec==load(root/'plan.json'), 'Changed interaction experiment')
    panel,plan = grid(book,out/'confirm',nominal)
    check(load(out/'repeat/report.json')['seal']==digest(out/'confirm/sealed.json') and
          (out/'highheap-sealed.json').is_file(), 'Run the registered study before supplements')
    for name,arm in spec['arms'].items():
        check(all(x['actor']==arm['parent'] for x in panel[arm['label']].values()),
              'Changed parent assignment')
        if arm['reuse']:
            folder,expected = paths(root,name,arm,plan,True)
            verified(folder,arm['actor'],nominal,expected)
    return root, spec, panel, plan


def dispatch(book, nominal, part, start, count, projects, jobs):
    root,spec,_,plan = check_inputs(book,nominal)
    sequence = spec['sequence'][part]
    check(projects and jobs>0 and 0<=start<start+count<=len(sequence), 'Bad trial block')
    arms = {k:a for k,a in spec['arms'].items() if a['part']==part}
    todo,models = {},{}
    for name,arm in arms.items():
        folder,expected = paths(root,name,arm,plan,False)
        models[name] = root/(name+'.npz')
        todo[name] = set(pending(folder,models[name],nominal,expected,role='negative'))
    check(not any(k in todo[a] for a,k in sequence[:start]), 'Missing earlier rollout')
    for offset in range(start,start+count,8):
        work = [(root/a,models[a],[k]) for a,k in sequence[offset:min(start+count,offset+8)] if k in todo[a]]
        if work:
            run_group(work,nominal,projects)
    if start+count==len(sequence):
        for name,arm in arms.items():
            folder,expected = paths(root,name,arm,plan,False)
            verify_cell(folder,models[name],nominal,expected,jobs,role='negative')
            verified(folder,arm['actor'],nominal,expected)


def complete(book, nominal):
    root,spec,panel,plan = check_inputs(book,nominal)
    sources = {a:{k:root.parent/'confirm'/k[:2]/a for k in panel[a]} for a in FIXED}
    evidence = {}
    for name,arm in spec['arms'].items():
        panel[name], sources[name] = {},{}
        for reused in (False,True):
            keys = arm['reuse' if reused else 'new']
            if not keys:
                continue
            folder,expected = paths(root,name,arm,plan,reused)
            data,proof = verified(folder,arm['actor'],nominal,expected)
            evidence[str(folder.relative_to(root.parent))] = proof
            for k in keys:
                check(k not in panel[name] and data[k]['spec']==panel[arm['label']][k]['spec'],
                      'Duplicate or unmatched cell')
                panel[name][k] = data[k]
                sources[name][k] = folder
        check(sorted(panel[name])==arm['targets'], 'Missing cell')
    record_once(root/'evidence.json',dict(source=evidence, plan=digest(root/'plan.json'),
                seal=digest(root.parent/'confirm/sealed.json')))
    return root, spec, panel, plan, sources


def main():
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument('book',type=Path)
    cli.add_argument('nominal',type=Path)
    cli.add_argument('projects',nargs='*',type=Path)
    action=cli.add_mutually_exclusive_group(required=True)
    action.add_argument('--prepare',action='store_true')
    action.add_argument('--part',choices=PARTS)
    action.add_argument('--audit',action='store_true')
    cli.add_argument('--start',type=int,default=0)
    cli.add_argument('--count',type=int,default=1)
    cli.add_argument('--jobs',type=int,default=4)
    args=cli.parse_args()
    if args.prepare:
        root=args.book.parent/'interaction'
        check(not args.projects and not (root.parent/'confirm').exists(), 'Register before blind tests')
        root.mkdir(exist_ok=False,parents=True)
        record=design(args.book,args.nominal,root,create=True)
        write(root/'plan.json',record)
        print('Registered',digest(root/'plan.json'),{k:len(v)for k,v in record['sequence'].items()})
    elif args.part:
        dispatch(args.book,args.nominal,args.part,args.start,args.count,args.projects,args.jobs)
    else:
        check(not args.projects,'Read-only replay requires no simulators')
        _,_,panel,_,sources=complete(args.book,args.nominal)
        print('Verified supplemental rows',sum(len(panel[k])for k in sources if k not in FIXED))


if __name__=='__main__':
    main()
