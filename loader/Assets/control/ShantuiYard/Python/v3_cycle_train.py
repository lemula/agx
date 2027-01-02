"""Run or resume the preregistered phase-4 simulator curriculum.

Only use fresh per-worker Unity project copies. Never attaches to a live scene.
Results are append-only: technical interruptions are distinct from task failures.
"""
import argparse
from pathlib import Path
from tempfile import TemporaryDirectory

from v3_cycle_batch import assess, ProcessExitError
from v3_cycle_recovery import quarantine, follow, duplicate_check
from v3_cycle_courses import CURRICULUM, GATES, SEEDS, acquire, design
from v3_cycle_objective import METHODS
from v3_cycle_ppo import update
from v3_cycle_run import digest, write
from v3_cycle_replay import load
from v3_dataset import check


def record_once(path, value):
    if path.exists():
        check(load(path) == value, 'Conflicting experiment record '+str(path))
    else:
        write(path, value)


def common_prefix(folder, method, name, actor, dev=False):
    """An exact common draw is reusable only when the *entire* policy is identical.

    In particular, adaptive/fixed are the same up to the first price update.
    Their optimizer steps are always recomputed separately. No trace collected
    under a different checkpoint is used. Budget counts include common draws.
    """
    own = folder/method/name
    if own.exists():
        return own
    if method == 'fixed':
        source = folder/'adaptive'/name
        p = source/'protocol.json'
        if p.is_file() and load(p)['actor'] == digest(actor):
            return source
    if dev and method == 'frozen':
        source = folder.parent/str(SEEDS[0])/method/name
        if (source/'evaluation.json').is_file() and load(source/'protocol.json')['actor'] == digest(actor):
            return source
    return own


def check_update(book, target, batch, actor, method, seed, i, prev):
    u = load(target/'update.json')
    check(u['draws'] == digest(book/'draws.json') and u['behavior'] == digest(actor) and
          u['actor'] == digest(target/'actor.npz') and u['optimizer'] == digest(target/'optimizer.pt')
          and u['rollout'] == digest(batch/'protocol.json') and
          u['evidence'] == digest(batch/'evaluation.json') and u['method'] == method and
          u['seed'] == seed and u['number'] == i and
          u['parent'] == (digest(prev/'update.json') if prev else None), 'Update chain mismatch')
    return u


def publish(book, batch, target, nominal, number, seed, method, previous, jobs):
    """Only expose a complete, verified checkpoint to the next training step."""
    target.parent.mkdir(parents=True, exist_ok=True)
    check(not target.exists(), 'Checkpoint directory already present')
    actor = previous/'actor.npz' if previous else book/'start.npz'
    with TemporaryDirectory(prefix='.fit-', dir=target.parent) as staging:
        pending = Path(staging)/'pending'
        update(book, batch, pending, nominal, number, seed, method, previous, jobs)
        check_update(book, pending, batch, actor, method, seed, number, previous)
        check(not target.exists(), 'Concurrent training of the same arm')
        pending.rename(target)


def step(book, nominal, projects, seed, method, number, jobs=4, domain=71, *, exploratory=False):
    """Acquire one batch, fit once, and apply that stage's deterministic gate."""
    check(seed in SEEDS and method in METHODS and 1 <= number <= len(CURRICULUM), 'Invalid run')
    root = book/str(seed)
    track = root/method
    code = f'{number:02}'
    prev = track/f'save{number-1:02}' if number > 1 else None
    extension = None
    if prev:
        history = load(prev/'step.json')
        check(history['update'] == digest(prev/'update.json') and
              (history['method'],history['seed'],history['number'])==(method,seed,number-1),
              'Changed curriculum stage')
        if not history['advance']:
            check(exploratory and method=='scalar', 'Unreleased curriculum stage')
            from v3_cycle_extension import admitted
            extension = admitted(book, nominal, history)
    actor = prev/'actor.npz' if prev else book/'start.npz'
    target = track/('save'+code)
    batch = (root/'common01' if number == 1 else
             common_prefix(root, method, 'train'+code, actor))
    batch = follow(batch)
    if not (target/'update.json').exists():
        for attempt in range(2):
            acquire(book, batch, actor, nominal, projects, number, seed, domain=domain)
            try:
                publish(book, batch, target, nominal, number, seed, method, prev, jobs)
                break
            except ProcessExitError:
                quarantine(batch, actor, nominal, jobs)
                if attempt:
                    raise
                batch = follow(batch)
    summary = check_update(book, target, batch, actor, method, seed, number, prev)
    duplicate_check(batch)
    record = dict(seed=seed, method=method, number=number, update=digest(target/'update.json'),
                  stage=summary['stage'], train=str(batch.relative_to(book)), advance=True)
    if extension is not None:
        record['exploratory_parent'] = extension
    if number in GATES:
        checkpoint = target/'actor.npz'
        dev = common_prefix(root, method, 'dev'+code, checkpoint, dev=True)
        acquire(book, dev, checkpoint, nominal, projects, number, seed, True, domain)
        if not (dev/'evaluation.json').exists():
            assess(dev, checkpoint, nominal, jobs)
        report = load(dev/'evaluation.json')
        allocation = load(dev/'protocol.json')['trials']
        check(set(allocation) == set(report) and all(
              r['actor'] == summary['actor'] and r['spec'] == allocation[k] for k, r in report.items()),
              'Incomplete development batch')
        passed = sum(r['course_pass'] for r in report.values())
        ratio = passed/len(report)
        record.update(dev=str(dev.relative_to(book)), evaluation=digest(dev/'evaluation.json'),
                      passed=passed, total=len(report), threshold=GATES[number], advance=ratio >= GATES[number])
        print('Gate', method, seed, number, summary['stage'], passed, len(report),
              record['advance'], flush=True)
    record_once(target/'step.json', record)
    return record


def campaign(book, nominal, projects, seeds=SEEDS, methods=('adaptive',), through=len(CURRICULUM),
             jobs=4, domain=71, *, exploratory=False):
    check(0 < through <= len(CURRICULUM) and len(set(methods)) == len(methods) and
          len(set(seeds)) == len(seeds) and jobs > 0, 'Invalid training matrix')
    check(not exploratory or tuple(methods)==('scalar',), 'Supplement applies to the scalar arm only')
    held = {}
    for number in range(1, through+1):
        for method in methods:
            for seed in seeds:
                if (method, seed) not in held:
                    row = step(book, nominal, projects, seed, method, number, jobs, domain,
                               exploratory=exploratory)
                    if not row['advance']:
                        if exploratory:
                            from v3_cycle_extension import admitted
                            admitted(book, nominal, row)
                        else:
                            held[method, seed] = number
    if held:
        raise RuntimeError(f'Development gate not met, inspect {held}')


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('book', type=Path)
    cli.add_argument('nominal', type=Path)
    cli.add_argument('projects', nargs='*', type=Path)
    cli.add_argument('--init', nargs=2, type=Path, metavar=('CALIBRATED_ACTOR', 'TIMING_JSON'))
    cli.add_argument('--seeds', nargs='+', type=int, choices=SEEDS, default=SEEDS)
    cli.add_argument('--methods', nargs='+', choices=METHODS, default=['adaptive'])
    cli.add_argument('--through', type=int, default=len(CURRICULUM))
    cli.add_argument('--jobs', type=int, default=4)
    cli.add_argument('--domain', type=int, default=71)
    cli.add_argument('--exploratory-scalar', action='store_true',
                     help='Require verified separate extension for a missed scalar development gate')
    opt = cli.parse_args()
    if opt.init:
        design(opt.book, opt.init[0], opt.nominal, opt.init[1])
    if opt.projects:
        campaign(opt.book, opt.nominal, opt.projects, opt.seeds, opt.methods, opt.through,
                 opt.jobs, opt.domain, exploratory=opt.exploratory_scalar)


if __name__ == '__main__':
    main()
