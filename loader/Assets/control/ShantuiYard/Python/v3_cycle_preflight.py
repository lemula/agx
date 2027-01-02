"""Bind supplementary allocations and training receipts before unseen physics.

Independent of the separate, unchanged strict and exploratory release
programs. Hashes guarantee local consistency, not an external timestamp.
"""
import argparse
from pathlib import Path

from v3_cycle_a3_panel import closure
from v3_cycle_courses import CURRICULUM
from v3_cycle_design import artifact, read_plan, SEEDS, TRAINED
from v3_cycle_effort import register as register_effort
from v3_cycle_horizon_panel import close
from v3_cycle_run import digest, identity
from v3_cycle_stress import design
from v3_cycle_testbench import load, release_steps, verified_plan
from v3_cycle_train import record_once
from v3_dataset import check

ALLOCATIONS = ('learn/draws.json','learn/evaluation-plan.json','interventions/plan.json',
               'high/plan.json','repeat/plan.json','interaction/plan.json','stress/plan.json',
               'neutral/plan.json','neutral/sealed.json','horizon/plan.json','horizon/sealed.json',
               'effort/plan.json')


def no_test(root,allow_seal):
    panel = root/'confirm'
    if allow_seal:
        check(panel.is_dir() and not panel.is_symlink() and
              sorted(x.name for x in panel.iterdir())==['sealed.json'] and
              (panel/'sealed.json').is_file() and not (panel/'sealed.json').is_symlink(),
              'Bind immediately after the primary seal, before deployment')
    else:
        check(not panel.exists() and not panel.is_symlink(),'Record before the primary seal')
    for name in ('neutral/test','horizon/test','stress/poses','stress/factor','blend/g4','joint-high/g4',
                 *('effort/'+str(s) for s in SEEDS)):
        path = root/name
        check(not path.exists() and not path.is_symlink(),'Supplemental results already exist')


def evidence(root,steps,extensions):
    files = list(ALLOCATIONS)
    for method in (*TRAINED,'frozen'):
        for seed in SEEDS:
            label = method+str(seed)
            check(len(steps[label])==len(CURRICULUM),'Missing update')
            for n,step in enumerate(steps[label],1):
                f = f'replication/{seed}/{method}/{n:02}.json'
                proof = load(root/f)
                check(proof['exact'] and proof['inputs']['step']==step,'Missing exact training receipt')
                files.append(f)
    for name,record in extensions.items():
        for field in ('plan','report'):
            p = 'extension/'+name+'/'+field+'.json'
            check(record[field]==digest(root/p),'Missing supplemental evidence')
            files.append(p)
    check(len(files)==len(set(files)) and all((root/k).is_file() and not (root/k).is_symlink()
          and (root/k).resolve().is_relative_to(root.resolve())for k in files),'Invalid manifest source')
    return {k:digest(root/k)for k in files}


def prepare(book,nominal):
    root = book.parent
    spec = read_plan(book)
    check(load(book/'draws.json')['code']==identity(),'Changed controller')
    additions = {}
    steps = release_steps(book,exploratory_nominal=nominal,extensions=additions)
    _,a3 = closure(book,nominal)
    _,horizon = close(book,nominal)
    design(book,nominal)
    register_effort(book,nominal)
    models = {k:artifact(book,k)for k in spec['methods']}
    return dict(version=1,script=digest(Path(__file__)),nominal=digest(nominal),
                main={k:digest(p) if p else None for k,p in models.items()},
                steps=steps,extensions=additions,neutral=a3['seeds'],horizon=horizon['actors'],
                files=evidence(root,steps,additions))


def compare(before,seal):
    check(before['main']==seal['actors'] and before['steps']==seal['steps'] and
          before['nominal']==seal['nominal'] and before['extensions']==seal.get('extensions',{}) and
          before['files']['learn/evaluation-plan.json']==seal['evaluation_plan'] and
          (not before['extensions'] or seal['status']=='exploratory-scalar-extension' and
           seal['original_all_gates_passed'] is False),'Mismatch with pre-release evidence')


def preflight(book,nominal,mode):
    root = book.parent
    marker = root/'before-release.json'
    binding = root/'before-deployment.json'
    check(mode in ('record','bind','verify'),'Unknown phase')
    if mode!='verify':
        no_test(root,mode=='bind')
    expected = prepare(book,nominal)
    if mode=='record':
        no_test(root,False)
        record_once(marker,expected)
    check(not marker.is_symlink() and load(marker)==expected,'Changed prior evidence')
    if mode!='record':
        final = root/'confirm/sealed.json'
        _,sealed = verified_plan(book,root/'confirm',nominal)
        compare(expected,sealed)
        value = dict(preflight=digest(marker),deployment=digest(final))
        if mode=='bind':
            no_test(root,True)
            record_once(binding,value)
        check(not binding.is_symlink() and load(binding)==value,'Changed deployment')
    print(mode,digest(marker),len(expected['files']),'records',sorted(expected['extensions']))


if __name__=='__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('book',type=Path)
    cli.add_argument('nominal',type=Path)
    cli.add_argument('mode',choices=['record','bind','verify'])
    args = cli.parse_args()
    preflight(args.book,args.nominal,args.mode)
