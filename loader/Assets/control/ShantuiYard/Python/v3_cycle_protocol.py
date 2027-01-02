"""Create the complete preregistration or run one secondary simulation experiment."""
import argparse
from pathlib import Path

from v3_cycle_arms import transform
from v3_cycle_courses import design
from v3_cycle_design import preregister, read_plan
from v3_cycle_factor import prepare as high_plan
from v3_cycle_mechanism import calibrate, goal_summary, prepare, probe
from v3_cycle_replay import load
from v3_cycle_run import digest, write
from v3_cycle_train import record_once
from v3_dataset import check


def initialize(root, nominal, parent, timing):
    book = root/'learn'
    actor = design(book, parent, nominal, timing)
    write(book/'prior.json', transform(actor, nominal, book/'prior.npz'))
    preregister(book)
    prepare(book, root/'interventions')
    high_plan(book, root/'interventions', root/'high')
    return digest(book/'evaluation-plan.json')


def run(root, nominal, mode, projects, start=0, count=1):
    book, target = root/'learn', root/'interventions'
    read_plan(book)
    check(digest(nominal) == load(book/'draws.json')['nominal'], 'Different nominal model')
    if mode == 'calibrate':
        calibrate(book, target, nominal, projects)
        record_once(target/'calibration'/'pairs.json', goal_summary(target/'calibration'))
    elif mode == 'probe':
        probe(book, root/'confirm', target, nominal, projects, start, count)
    elif mode == 'pairs':
        check(not projects, 'No simulation needed')
        record_once(target/'pairs.json', goal_summary(target))
    else:
        raise ValueError('Unknown action')


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('mode', choices=('init', 'calibrate', 'probe', 'pairs'))
    cli.add_argument('root', type=Path)
    cli.add_argument('nominal', type=Path)
    cli.add_argument('projects', nargs='*', type=Path)
    cli.add_argument('--sources', nargs=2, type=Path, metavar=('INITIAL', 'TIMING'))
    cli.add_argument('--start', type=int, default=0)
    cli.add_argument('--count', type=int, default=1)
    args = cli.parse_args()
    if args.mode == 'init':
        check(args.sources and not args.projects, 'Supply the pre-PPO actor and timing file')
        print(initialize(args.root, args.nominal, *args.sources))
    else:
        check(not args.sources, 'Sources are only accepted for initialization')
        run(args.root, args.nominal, args.mode, args.projects, args.start, args.count)
