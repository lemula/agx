"""Test learned temporal equilibrium offsets within the four-output travel actor.

The prior results remain frozen. Development includes earlier gain-search
outcomes. Mechanism replays are selected known events. Only the last groups
use new seeded assignments, with one actor throughout each run.
"""
import argparse
from pathlib import Path

import numpy as np

from v3_collect import write
from v3_trace import check
from v3_travel_data import validate
from v3_travel_lift_fit import SHAPE, extend, fit, read, verify
from v3_travel_pace import design as prior_tasks
from v3_travel_run import digest, freeze, run_queue
from v3_travel_runtime import LIFT, identity, install
from v3_travel_shock import tasks, response
from v3_travel_report import read as evaluated

CASES = (
    ('shock/test/candidate/haul', 'shock/selected', 'h2 h12'),
    ('shock/test/candidate/noise', 'shock/selected', 'h8'),
    ('approach/main-route', 'selected', 'l3'),
    ('approach/main-loop', 'selected', 'c5'),
    ('approach/ppo-route', 'approach/ppo02', 'l3 l6'),
    ('reverse/freshRef', 'selected', 'n2 n6'),
    ('refine/test/refined/route', 'refine/selected', 'l8'),
    ('shock/test/primary/haul', 'selected', 'h2 h12'),
    ('shock/test/primary/noise', 'selected', 'h8'),
    ('approach/fit-route', 'approach/initial', 'l3'),
    ('reverse/freshNew', 'reverse/margin', 'n2 n6'))
METHODS = ('zero', 'mild', 'fit', 'tail', 'strong', 'late')
ARMS = ('zero', 'trained')


def variants(stats):
    plain = np.array(stats['coefficients'], np.float32)
    stronger = 1.8*plain
    late = np.pad(stronger[:-2], ((2, 0), (0, 0)))
    return dict(zip(METHODS, [np.zeros(SHAPE, np.float32), np.array(stats['low_weight']), plain,
                              np.array(stats['high_weight']), stronger, late]))


def known():
    return [(p, m, k) for p, m, ids in CASES for k in ids.split()]


def development(stats):
    # Include the three severe responses. Large predicted offsets in
    # otherwise in-range episodes are difficult negative controls.
    severe, other = [], []
    for v in stats['trials']:
        (severe if v['peak_mm'] > 2. else other).append(v)
    check(len(severe) == 3, 'Changed lift training population')
    other.sort(key=lambda v: (-v['peak_prediction_mm'], v['source']))
    out = []
    for v in severe+other[:5]:
        path = Path(v['source'])
        out.append((str(path.parent), str(path.parents[1]), path.name))
    return out


def tests():
    base = prior_tasks('primary')
    empty = {k:dict(s, seed=610101+i) for i, (k, s) in enumerate(base['route'][1].items())
             if s['course'] != 'haul'}
    posture = {k:dict(s, seed=610151+i) for i, (k, s) in enumerate(base['pose'][1].items())}
    def heights(*m):
        return tuple(v for v in m for _ in range(4))
    return dict(empty=('test', empty), pose=('extended', posture),
                haul=('test', tasks(24, 610201, heights(.919, .947, .989, 1.011, 1.051, 1.093))),
                loop=('circuit', tasks(12, 610301, heights(.909, 1.021, 1.091), course='circuit')),
                noise=('stress', tasks(12, 610401, heights(.929, .997, 1.089), sample=True)))


def prescribed(root, name, model, key):
    p = read(root/name/'protocol.json')
    check(p['actor_sha256'] == digest(root/model/'actor.npz'), 'Unexpected lift parent')
    role = 'test' if p['role'] == 'fit' else p['role']
    return role, {key:p['trials'][key]}


def prepare(root, nominal, create=False):
    base = root/'lift'
    if create:
        base.mkdir()
        write(base/'fit.json', fit(root))
    stats = read(base/'fit.json')
    check(stats['code'] == digest(Path(__file__).with_name('v3_travel_lift_fit.py')), 'Changed fit')
    schedule = dict(runtime=identity(LIFT), script=digest(Path(__file__)), fit=digest(base/'fit.json'),
                    motion=digest(Path(__file__).with_name('v3_travel_runtime.py')),
                    nominal=digest(nominal), primary=digest(root/'selected/actor.npz'),
                    methods={k:v.tolist() for k, v in variants(stats).items()},
                    cases={}, fresh={k:[role, jobs] for k, (role, jobs) in tests().items()},
                    regression={})
    for k in ('policy', 'extended'):
        p = read(root/'validation'/k/'protocol.json')
        check(p['actor_sha256'] == schedule['primary'], 'Wrong regression parent')
        schedule['regression'][k] = [p['role'], p['trials']]
    for study, cases in [('development', development(stats)), ('known', known())]:
        schedule['cases'][study] = [
            [path, model, key, *prescribed(root, path, model, key)] for path, model, key in cases]
    if create:
        write(base/'plan.json', schedule)
    check(read(base/'plan.json') == schedule and
          schedule['primary'] == read(root/'selection.json')['selected'], 'Changed temporal study')
    return base, schedule


def assignments(schedule, winner=None):
    """One model per protocol, one common primary for all held-out conditions."""
    if winner is None:
        for method in METHODS:
            for j, (path, parent, key, role, spec) in enumerate(schedule['cases']['development']):
                yield (f'development/{method}/d{j+1:02}', method, parent, role, spec, path)
        return
    check(winner in METHODS[1:], 'Expected a nonzero variant')
    for arm in ARMS:
        method = 'zero' if arm == 'zero' else winner
        for j, (path, parent, key, role, spec) in enumerate(schedule['cases']['known']):
            yield (f'known/{arm}/k{j+1:02}', method, parent, role, spec, path)
        for name, (role, spec) in schedule['fresh'].items():
            yield (f'test/{arm}/{name}', method, 'selected', role, spec, None)
    for name, (role, spec) in schedule['regression'].items():
        yield (f'regression/{name}', winner, 'selected', role, spec, 'validation/'+name)


def groups(root, nominal, schedule, create, winner=None):
    """Generate or independently reconstruct a versioned protocol inventory."""
    out, verified = {}, set()
    for label, method, parent, role, spec, source in assignments(schedule, winner):
        folder = root/'lift'/label
        ref = root/parent/'actor.npz'
        weights = schedule['methods'][method]
        model = 'lift/actors/'+method+'/m'+digest(ref)[:18]
        actor = root/model/'actor.npz'
        if actor not in verified:
            if create and not actor.exists():
                extend(ref, actor, nominal, weights)
            verify(ref, actor, nominal, weights)
            verified.add(actor)
        if create:
            freeze(folder, actor, nominal, spec, role, runtime=LIFT)
        target = read(folder/'protocol.json')
        expected = dict(schedule['runtime'], actor_sha256=digest(actor), nominal_sha256=digest(nominal),
                        role=role, trials=spec)
        check(all(target[k] == v for k, v in expected.items()), 'Changed lift assignment')
        out['lift/'+label] = dict(model=model, method=method, source=source, parent=parent,
                                  role=role, tasks=spec, actor=digest(actor),
                                  protocol=digest(folder/'protocol.json'))
    return out


def development_plan(root, nominal, create=False):
    base, schedule = prepare(root, nominal, create)
    entries = groups(root, nominal, schedule, create)
    proof = dict(plan=digest(base/'plan.json'), groups=entries)
    if create:
        write(base/'development.json', proof)
    check(proof == read(base/'development.json'), 'Changed development plan')
    return base, schedule, entries


def ledger(root, folder, entry):
    meta, rows = evaluated(root/folder, entry['tasks'], entry['role'])
    check(meta['actor_sha256'] == entry['actor'] and
          all(r['command_replay_error'] <= 2.e-6 for r in rows.values()), 'Replay not certified')
    return rows


def score(items):
    """Rank on physical outcomes, then editor status, then peak and side effects."""
    peaks = [r['carry_peak_mm'][0] for r, _ in items]
    missed = sum(not r['physical_passed'] for r, _ in items)
    bad_exit = sum(r['unity_exit'] not in (0, 1) for r, _ in items)
    outside = sum(r['drive']['with_motor_outside'] for r, _ in items)
    both = sum(s['both'] for _, s in items)
    rmse = 1000.*float(np.mean([r['spatial_rmse'][0] for r, _ in items]))
    worst, mean = max(peaks), float(np.mean(peaks))
    cost = .6*worst+.4*mean+.01*both+.002*outside+.01*rmse
    return dict(missed=missed, bad_exit=bad_exit, worst=worst, mean=mean, both=both,
                outside=outside, rmse=rmse, cost=cost)


def order(scores):
    check(set(scores) == set(METHODS), 'Incomplete set of lift variants')
    # Zero is the paired comparator, not a competing treatment.
    return sorted(METHODS[1:], key=lambda k: (scores[k]['missed'], scores[k]['bad_exit'],
                                              scores[k]['cost'], METHODS.index(k)))


def lock(root, nominal, create=False, *, measure=False):
    base, schedule, entries = development_plan(root, nominal)
    scores, records, hashes = {}, {}, {}
    stored = None if create or measure else read(base/'selection.json')['measurements']
    for method in METHODS:
        items = []
        for folder, entry in entries.items():
            if entry['method'] != method:
                continue
            rows = ledger(root, folder, entry)
            key, = rows
            hashes[folder] = digest(root/folder/'evaluation.json')
            signals = (response(root/folder, key, rows[key]) if stored is None else stored[folder])
            records[folder] = signals
            items.append((rows[key], signals))
        check(len(items) == 8, 'Missing development cases')
        scores[method] = score(items)
    ranking = order(scores)
    selection = dict(plan=digest(base/'development.json'), hashes=hashes, measurements=records,
                     scores=scores, ranking=ranking, winner=ranking[0])
    if create:
        write(base/'selection.json', selection)
    check(read(base/'selection.json') == selection, 'Changed lift choice')
    entries.update(groups(root, nominal, schedule, create, ranking[0]))
    proof = dict(selection=digest(base/'selection.json'), groups=entries)
    if create:
        write(base/'manifest.json', proof)
    check(proof == read(base/'manifest.json'), 'Changed locked lift test')
    return entries


def execute(root, nominal, projects, domain, prefix):
    if prefix == 'development':
        entries = development_plan(root, nominal)[2]
    else:
        entries = lock(root, nominal)
    chosen = {k:v for k, v in entries.items() if k.startswith('lift/'+prefix+'/') or k == 'lift/'+prefix}
    check(chosen and 1 <= domain <= 102-len(projects), 'Invalid group or ROS domain')
    queue = []
    for folder, entry in chosen.items():
        for key in entry['tasks']:
            if not (root/folder/(key+'.run.json')).exists():
                queue.append((root/folder, root/entry['model']/'actor.npz', key))
    if queue:
        try:
            for project in projects:
                install(project, LIFT)
            run_queue(queue, nominal, projects, domain)
        finally:
            for project in projects:
                install(project, None)
    for folder, entry in chosen.items():
        if not (root/folder/'evaluation.json').exists():
            validate(root/folder, root/entry['model']/'actor.npz', nominal)
        ledger(root, folder, entry)


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('root', type=Path)
    cli.add_argument('nominal', type=Path)
    cli.add_argument('--domain', type=int, default=71)
    cli.add_argument('--prefix', help='development, known, regression, or test/ARM[/GROUP]')
    mode = cli.add_mutually_exclusive_group(required=True)
    mode.add_argument('--fit', action='store_true')
    mode.add_argument('--lock', action='store_true')
    mode.add_argument('--run', type=Path, nargs='+')
    args = cli.parse_args()
    if args.fit:
        development_plan(args.root, args.nominal, True)
    elif args.lock:
        lock(args.root, args.nominal, True)
    else:
        if not args.prefix:
            cli.error('Supply --prefix with --run')
        execute(args.root, args.nominal, args.run, args.domain, args.prefix)
