"""Frozen development courses and rollouts for the isolated Unity V3 study."""
import argparse
from pathlib import Path

from v3_travel_run import freeze, run, trial

GUARD_WEIGHT = 8.

EMPTY_TRAIN = ('a1', 'a2', 'a3', 'a4', 'a5', 'a6', 't1', 't2', 't3', 't4',
               'a1', 'a2', 'tr1', 'tr2', 'tr3', 'tr4')


def training(i, seed_offset=0, *, loaded=False, paired=False):
    seed = 41000+seed_offset+100*i
    sample = seed+20000
    tasks = {f'e{j:02}': trial(course, seed+j, sample=sample+j)
             for j, course in enumerate(EMPTY_TRAIN)}
    if loaded:
        # Keep six straights, four curves, four reversing examples.
        # Swap the physical assignment each round.
        for n, j in enumerate((10, 11)):
            tasks[f'e{j:02}'] = trial('haul', seed+j, program=('S', 'R')[n],
                                      fixture=('standard', 'cross')[i % 2],
                                      height=(.99, 1.01, 1., .985)[(i+n) % 4],
                                      sample=sample+j)
        if paired:
            # Four genuine loaded rollouts per batch. The two additional
            # layouts swap physical material without changing route labels.
            for n, j in enumerate((2, 3)):
                tasks[f'e{j:02}'] = trial('haul', seed+j, program=('S', 'R')[n],
                                          fixture=('cross', 'standard')[i % 2],
                                          height=(1.015, .995, 1.005, .985)[(i+n) % 4],
                                          sample=sample+j)
    elif paired:
        raise ValueError('Paired curriculum requires loaded episodes')
    return tasks


def longest_first(task):
    code = task['course']
    return 0 if code == 'haul' else 1 if code.startswith('tr') else 2 if code[0] == 't' else 3


def command(args):
    from v3_rl import update
    root = args.root
    for i in range(args.start, args.stop):
        parent = root/(f'ppo{i:02}' if i else 'initial')
        folder = root/f'train{i:02}'
        dest = root/f'ppo{i+1:02}'
        if dest.exists():
            raise FileExistsError(dest)
        cases = training(i, args.offset, loaded=i >= args.loaded_from, paired=args.paired_loads)
        if not folder.exists():
            freeze(folder, parent/'actor.npz', args.nominal, cases, 'train')
        else:
            import json
            if json.loads((folder/'protocol.json').read_text())['trials'] != cases:
                raise ValueError('Unexpected frozen curriculum')
        remaining = [n for n in cases if not (folder/f'{n}.run.json').exists()]
        if remaining:
            run(folder, parent/'actor.npz', args.nominal, args.projects,
                sorted(remaining, key=lambda name: longest_first(cases[name])), args.domain)
        metrics = update(folder, parent, args.nominal, dest, seed=72100+args.offset+i,
                         lr=args.lr, gain_lr=args.gain_lr, objective=getattr(args, 'objective', 'adaptive'))
        if metrics['trace'][-1]['kl'] > .04:
            raise RuntimeError('Inspect large policy change before new rollouts')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('root', type=Path)
    parser.add_argument('nominal', type=Path)
    parser.add_argument('start', type=int)
    parser.add_argument('stop', type=int, help='Exclusive batch number')
    parser.add_argument('projects', type=Path, nargs='+')
    parser.add_argument('--domain', type=int, default=91)
    parser.add_argument('--offset', type=int, default=0)
    parser.add_argument('--loaded-from', type=int, default=4)
    parser.add_argument('--paired-loads', action='store_true')
    parser.add_argument('--lr', type=float, default=1.e-4)
    parser.add_argument('--gain-lr', type=float, default=.0015)
    parser.add_argument('--objective', choices=('adaptive', 'single', 'fixed', 'guard'), default='adaptive')
    command(parser.parse_args())
