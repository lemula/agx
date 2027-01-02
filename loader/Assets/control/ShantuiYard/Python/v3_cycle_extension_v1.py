"""Separate, exploratory validation after a missed secondary development gate.

The original gate and its eight outcomes stay closed. This module cannot alter
a gradient, deploy a policy, replace a failed assignment, or release the primary
arms. The original confirmatory seal remains unavailable if any strict gate fails.
"""
import argparse
from pathlib import Path

import numpy as np

from v3_cycle_archive import open_prefix
from v3_cycle_courses import CURRICULUM, GATES, SEEDS, draws
from v3_cycle_design import read_plan
from v3_cycle_replay import load, file
from v3_cycle_robustness import physical_only
from v3_cycle_run import digest, trial, write, identity
from v3_cycle_testbench import collect, signature, verify_part
from v3_cycle_train import record_once
from v3_dataset import check

RULE = 'secondary scalar only, exactly six strict passes and a proven post-Complete crash'
BUDGET = 'one new set of eight, new and pooled sets must both meet the original threshold'


def allocation(number):
    check(number in GATES and number >= 3, 'Full development gates only')
    rng = np.random.default_rng([711, number, 860145])
    result = {}
    for i, bounds in enumerate(((.912, .995), (1.051, 1.099))):
        scale = round(float(rng.uniform(*bounds)), 6)
        for j, program in enumerate(('S','R')):
            pose = np.array([-10.,-12.8,0.])
            if CURRICULUM[number-1][0] in ('L4','L5'):
                pose += rng.uniform(-1.,1.,3)*np.array([.06,.045,.008])
            for medium in ('sand','rock'):
                result[f'x{len(result)+1:02}'] = trial(program, medium, scale,
                    19000000+number*10+i*2+j, spawn=pose.round(6).tolist())
    return result


def eligible(method, number, passed, proven):
    return (method == 'scalar' and number >= 3 and number in GATES and
            passed == 6 and proven == 1 and passed/8 < GATES[number] <= (passed+proven)/8)


def outcome(number, original, additional):
    check(type(original) is type(additional) is int and 0 <= additional <= 8 and
          0 <= original <= 8 and number in GATES, 'Invalid counts')
    return dict(strict=original, strict_total=8, strict_advance=original/8 >= GATES[number],
                extra=additional, extra_total=8, pooled=original+additional, pooled_total=16,
                threshold=GATES[number], exploratory_only=True,
                new_and_pooled=additional/8 >= GATES[number] and (original+additional)/16 >= GATES[number])


def folder(book, seed, number):
    return book.parent/'extension'/f'scalar{seed}-{number:02}'


def recount(path, actor, nominal, expected):
    verify_part(path, digest(actor), nominal, expected, 'dev')
    rows = load(path/'evaluation.json')
    check(set(rows)==set(expected) and all(
        r['name']==k and r['spec']==expected[k] and r['actor']==digest(actor) and
        type(r['course_pass']) is bool and r['passed']==r['course_pass'] and
        (not r['passed'] or r['exit_ok']) for k,r in rows.items()), 'Unrelated development data')
    return rows, sum(r['course_pass'] for r in rows.values())


def registration(book, nominal, seed, number):
    check(seed in SEEDS and number in GATES and number >= 3, 'Secondary full gate required')
    read_plan(book)
    source = load(book/'draws.json')
    check(source['code']==identity() and source['nominal']==digest(nominal), 'Changed pipeline')
    location = book/str(seed)/'scalar'/f'save{number:02}'
    step = load(location/'step.json')
    actor = location/'actor.npz'
    check(step['method']=='scalar' and step['number']==number and step['seed']==seed and
          step['update']==digest(location/'update.json') and load(location/'update.json')['actor']==digest(actor)
          and not step['advance'] and step['threshold']==GATES[number] and step['total']==8,
          'Ineligible development event')
    dev = book/step['dev']
    expected = draws(number,seed,True)
    rows, passed = recount(dev, actor, nominal, expected)
    check(dev==location.parent/f'dev{number:02}' and step['passed']==passed and
          step['evaluation']==digest(dev/'evaluation.json'), 'Wrong gate')
    proven = {}
    for k,r in rows.items():
        if not r['exit_ok']:
            with open_prefix(dev,k) as prefix:
                log = file(prefix,'log')
                check(physical_only(r,log.read_bytes(),155.) and r['physical']['hits']==0.
                      and r['physical']['lpv_solves']==0., 'Invalid technical event')
                proven[k] = dict(log=digest(log), received_kg=r['kg'], seconds=r['seconds'],
                                 editor=r['unity'], strict_pass=r['passed'])
    check(eligible('scalar',number,passed,len(proven)), 'No extension for physical failure alone')
    return dict(rule=RULE, budget=BUDGET, seed=seed, method='scalar', batch=number,
                strict_passed=passed, technical=proven, original=signature(dev,expected),
                checkpoint=digest(actor), step=digest(location/'step.json'),
                design=digest(book/'evaluation-plan.json'), code=digest(Path(__file__)),
                planned=allocation(number))


def review(book, nominal, seed, number):
    base = folder(book,seed,number)
    spec = registration(book,nominal,seed,number)
    check(load(base/'plan.json')==spec, 'Changed supplemental protocol')
    actor = book/str(seed)/'scalar'/f'save{number:02}'/'actor.npz'
    val = base/'extra'
    rows,passed = recount(val,actor,nominal,spec['planned'])
    verify = signature(val,spec['planned'])
    check(verify==load(val/'verified.json'), 'Unverified extension')
    data = outcome(number,spec['strict_passed'],passed)
    data.update(seed=seed,method='scalar',batch=number,plan=digest(base/'plan.json'),step=spec['step'],
                evidence=verify,results={k:r['course_pass'] for k,r in rows.items()})
    return data


def admitted(book, nominal, step):
    check(not step['advance'] and step['method']=='scalar', 'A failed secondary gate is required')
    seed,number = step['seed'],step['number']
    root = folder(book,seed,number)
    expected = review(book,nominal,seed,number)
    check(expected==load(root/'report.json') and expected['new_and_pooled'] and
          load(book/str(seed)/'scalar'/f'save{number:02}'/'step.json')==step,
          'No successful additional set')
    return dict(path=str(root.relative_to(book.parent)),report=digest(root/'report.json'),
                step=expected['step'],plan=expected['plan'],strict=expected['strict'],
                extra=expected['extra'],pooled=expected['pooled'],threshold=expected['threshold'])


def main():
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument('book',type=Path)
    cli.add_argument('nominal',type=Path)
    cli.add_argument('seed',type=int,choices=SEEDS)
    cli.add_argument('batch',type=int,choices=sorted(GATES))
    cli.add_argument('projects',type=Path,nargs='*')
    cli.add_argument('--prepare',action='store_true')
    args=cli.parse_args()
    book,n,seed,i=args.book,args.nominal,args.seed,args.batch
    base=folder(book,seed,i)
    check(not (book.parent/'confirm').exists(), 'Supplement must precede the held-out evaluation')
    spec=registration(book,n,seed,i)
    if args.prepare:
        check(not args.projects and not (book/str(seed)/'scalar'/f'save{i+1:02}').exists(),
              'Register before further training')
        base.mkdir(parents=True,exist_ok=False)
        write(base/'plan.json',spec)
        print('Registered',base.name,digest(base/'plan.json'))
        return
    check(load(base/'plan.json')==spec, 'Missing or altered supplemental protocol')
    actor=book/str(seed)/'scalar'/f'save{i:02}'/'actor.npz'
    if args.projects:
        collect(base/'extra',actor,n,spec['planned'],args.projects,role='dev')
    r=review(book,n,seed,i)
    record_once(base/'report.json',r)
    print('Strict',r['strict'],'/ 8. Additional',r['extra'],'/ 8. Pooled',r['pooled'],'/ 16.',
          'Exploratory only',r['new_and_pooled'])


if __name__=='__main__':
    main()
