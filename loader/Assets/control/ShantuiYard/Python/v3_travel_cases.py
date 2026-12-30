"""Fixed single-bucket validation and negative controls. Same actor throughout."""
import argparse
from pathlib import Path

from v3_travel_run import freeze, run, trial


def development():
    return dict(u=trial('haul', 37020, program='S'), v=trial('haul', 37021, program='R'),
                cr1=trial('cr1', 37012), cr2=trial('cr2', 37013),
                a=trial('d1', 37001), b=trial('d4', 37002),
                c1=trial('c1', 37010), c2=trial('c2', 37011))


def regression():
    # Observed training fault. No exploration. Keep out of all test counts.
    return dict(s=trial('haul', 49010, program='S', height=.99))


def evaluation(mode='policy'):
    # s replays the Phase 2 paired geometry and seeds. f, h, hr and the
    # eight loaded conditions are reserved for one frozen model selection.
    if mode not in ('policy', 'lpv'):
        raise ValueError('Invalid validation writer')
    tasks = {}
    for j, height in enumerate((.98, 1.02)):
        for i, (program, fixture) in enumerate((('S', 'standard'), ('R', 'standard'),
                                               ('S', 'cross'), ('R', 'cross'))):
            tasks[f'l{4*j+i+1}'] = trial('haul', 39500+2*j+i % 2, program=program, mode=mode,
                                         height=height, fixture=fixture)
    for prefix, count, start in (('s', 6, 34401), ('f', 6, 39101), ('h', 4, 39201), ('hr', 4, 39301)):
        for j in range(count):
            key = f'{prefix}{j+1}'
            tasks[key] = trial(key, start+j, mode=mode)
    return tasks


def ablations():
    # Disable a single normalized command after inference. Zeroing lift
    # or curl means holding the previous accepted position. The full policy
    # has no access to the mask. No intervention on the preparation stage.
    return dict(nolift=trial('haul', 39500, mode='no_lift', height=.98),
                nocurl=trial('haul', 39500, mode='no_curl', height=.98),
                norate=trial('h1', 39201, mode='no_rate'),
                nodrive=trial('f3', 39103, mode='no_drive'),
                none=trial('f3', 39103, mode='all_off'))


def circuit():
    """Separate integrated runs. Do not count as policy-controlled digging or tipping."""
    return {f'c{4*j+i+1}': trial('circuit', 39700+2*j+i % 2, program=program,
                                 fixture=fixture, height=height)
            for j, height in enumerate((.96, 1.04))
            for i, (program, fixture) in enumerate((('S', 'standard'), ('R', 'standard'),
                                                    ('S', 'cross'), ('R', 'cross')))}


def disturbances():
    # Paired with the two long-leg AGX samples in each early transfer
    # batch. Same sensor and exploration seeds. Never used for PPO updates.
    from v3_curriculum import training
    return {f'b{i}{j}': spec for i in range(3)
            for j, spec in training(i, 4000, loaded=True).items() if spec['course'] == 'haul'}


def training_replay():
    """Matched reruns of two observed training faults, never held-out tests."""
    from v3_curriculum import training
    return {f'b{i}{name}': training(i, 8000, loaded=True)[name] for i, name in
            ((0, 'e10'), (3, 'e11'))}


def extended():
    return {name: trial(name, 39801+i)
            for i, name in enumerate(('long1', 'long2', 'pose1', 'pose2'))}


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('design', choices=('dev', 'test', 'lpv', 'negative', 'stress', 'extended',
                                           'circuit', 'replay', 'regression'))
    for key in ('folder', 'actor', 'nominal'):
        parser.add_argument(key, type=Path)
    parser.add_argument('projects', type=Path, nargs='+')
    parser.add_argument('--domain', type=int, default=91)
    parser.add_argument('--only', nargs='+', help='Fresh names in an already frozen protocol')
    args = parser.parse_args()
    if not args.only:
        choices = dict(dev=development(), test=evaluation(), lpv=evaluation('lpv'), negative=ablations(),
                       stress=disturbances(), extended=extended(), circuit=circuit(),
                       replay=training_replay(), regression=regression())
        role = {'replay': 'stress', 'regression': 'dev'}.get(args.design, args.design)
        freeze(args.folder, args.actor, args.nominal, choices[args.design], role)
    run(args.folder, args.actor, args.nominal, args.projects, args.only, args.domain)
