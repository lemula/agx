"""Versioned, exploratory supplemental sets for secondary scalar comparisons.

The first procedure, including its source hash, remains in v3_cycle_extension_v1.
Its original eligibility checks still apply by default. A separate opt-in
protocol handles an observed editor abort AFTER a task already failed. This
cannot qualify that task or permit a subsequent gradient update.
"""
import argparse
from pathlib import Path

import v3_cycle_extension_v1 as initial
from v3_cycle_archive import open_prefix
from v3_cycle_courses import GATES, SEEDS, draws
from v3_cycle_design import read_plan
from v3_cycle_extension_v1 import allocation, eligible, folder, outcome, recount
from v3_cycle_recovery import teardown
from v3_cycle_replay import load, file
from v3_cycle_robustness import physical_only
from v3_cycle_run import digest, identity, write
from v3_cycle_testbench import collect, signature
from v3_cycle_train import record_once
from v3_dataset import check


AMENDMENT = 'supplement after concurrent physical failure and confirmed editor teardown'
RULE = initial.RULE
BUDGET = initial.BUDGET


def classify(row, log):
    """Only the completed physical task can be a qualifying technical incident."""
    p = row['physical']
    check(not row['passed'] and not row['course_pass'] and p['hits'] == 0. and
          p['lpv_solves'] == 0. and teardown(row, log), 'Not a verified teardown')
    if physical_only(row, log, 155.):
        return 'technical'
    check(p['final'] == 'Fault' and not p['pass'] and p['reason'] and
          row['ticks'] == p['ticks'] and 0 < row['seconds'] < 155., 'Unproven physical failure')
    return 'physical'


def registration(book, nominal, seed, number, *, compound=False):
    if not compound:
        return initial.registration(book, nominal, seed, number)
    check(number == 8 and seed in SEEDS, 'Only a secondary final gate is eligible')
    read_plan(book)
    source = load(book/'draws.json')
    check(source['code'] == identity() and source['nominal'] == digest(nominal), 'Changed pipeline')
    location = book/str(seed)/'scalar'/f'save{number:02}'
    step = load(location/'step.json')
    actor = location/'actor.npz'
    check(step['method'] == 'scalar' and step['number'] == number and step['seed'] == seed and
          step['update'] == digest(location/'update.json') and
          load(location/'update.json')['actor'] == digest(actor) and not step['advance'] and
          step['threshold'] == GATES[number] and step['total'] == 8, 'Ineligible development gate')
    dev = book/step['dev']
    expected = draws(number, seed, True)
    rows, passed = recount(dev, actor, nominal, expected)
    check(dev == location.parent/f'dev{number:02}' and step['passed'] == passed and
          step['evaluation'] == digest(dev/'evaluation.json'), 'Wrong gate')
    events = dict(technical={}, physical={})
    for k, r in rows.items():
        if r['exit_ok']:
            continue
        with open_prefix(dev, k) as prefix:
            log = file(prefix, 'log')
            kind = classify(r, log.read_bytes())
            events[kind][k] = dict(log=digest(log), received_kg=r['kg'], seconds=r['seconds'],
                                   editor=r['unity'], strict_pass=r['passed'],
                                   terminal=r['physical']['final'], reason=r['physical']['reason'])
    check(len(events['physical']) == 1 and eligible('scalar', number, passed, len(events['technical'])),
          'Require six strict successes, one post-success teardown, one fault with later teardown')
    return dict(rule=RULE, budget=BUDGET, amendment=AMENDMENT, seed=seed, method='scalar', batch=number,
                strict_passed=passed, technical=events['technical'], physical_failures=events['physical'],
                original=signature(dev, expected), checkpoint=digest(actor), step=digest(location/'step.json'),
                design=digest(book/'evaluation-plan.json'), code=digest(Path(__file__)),
                first_version=digest(Path(initial.__file__)), planned=allocation(number))


def review(book, nominal, seed, number):
    base=folder(book,seed,number)
    plan=load(base/'plan.json')
    if 'amendment' not in plan:
        return initial.review(book,nominal,seed,number)
    spec=registration(book,nominal,seed,number,compound=True)
    check(plan==spec, 'Changed supplemental protocol')
    actor = book/str(seed)/'scalar'/f'save{number:02}'/'actor.npz'
    val = base/'extra'
    rows,passed = recount(val,actor,nominal,spec['planned'])
    verify = signature(val,spec['planned'])
    check(verify==load(val/'verified.json'), 'Unverified extension')
    data = outcome(number,spec['strict_passed'],passed)
    data.update(seed=seed,method='scalar',batch=number,plan=digest(base/'plan.json'),step=spec['step'],
                evidence=verify,results={k:r['course_pass'] for k,r in rows.items()})
    data.update(amendment=AMENDMENT, physical_failures=spec['physical_failures'])
    return data


def admitted(book, nominal, step):
    check(not step['advance'] and step['method']=='scalar', 'A failed secondary gate is required')
    seed,number = step['seed'],step['number']
    root = folder(book,seed,number)
    expected = review(book,nominal,seed,number)
    check(expected==load(root/'report.json') and expected['new_and_pooled'] and
          load(book/str(seed)/'scalar'/f'save{number:02}'/'step.json')==step,
          'No successful additional set')
    result = dict(path=str(root.relative_to(book.parent)),report=digest(root/'report.json'),
                  step=expected['step'],plan=expected['plan'],strict=expected['strict'],
                  extra=expected['extra'],pooled=expected['pooled'],threshold=expected['threshold'])
    if 'amendment' in expected:
        result.update(amendment=expected['amendment'], physical_failures=expected['physical_failures'])
    return result


def main():
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument('book',type=Path)
    cli.add_argument('nominal',type=Path)
    cli.add_argument('seed',type=int,choices=SEEDS)
    cli.add_argument('batch',type=int,choices=sorted(GATES))
    cli.add_argument('projects',type=Path,nargs='*')
    cli.add_argument('--prepare',action='store_true')
    cli.add_argument('--compound-exit',action='store_true',
                     help='Register and verify the separate last-gate compound incident protocol')
    args=cli.parse_args()
    book,n,seed,i=args.book,args.nominal,args.seed,args.batch
    base=folder(book,seed,i)
    check(not (book.parent/'confirm').exists(), 'Supplement must precede the held-out evaluation')
    spec=registration(book,n,seed,i,compound=args.compound_exit)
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
