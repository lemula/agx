"""Exploratory AGX search for loaded turns after observing short lift-force peaks.

The input and four means retain the original architecture. Fit seven gains
of one PPO actor from whole, closed-loop physical returns. Existing sensors
are unchanged. No scoring traces or simulator truth enter the observation.
Use a separate common selection set before measuring the candidate and the
frozen primary on new seeds. The 1.085 high-pile geometry is a regression.
"""
import argparse
import csv
import json
from pathlib import Path
from shutil import copyfile

import numpy as np

from v3_collect import write
from v3_trace import check
from v3_travel_capacity import LIFT_FORCE
from v3_travel_data import TravelActor, validate
from v3_travel_followup import summarize
from v3_travel_pace import design as pace_cases
from v3_travel_report import csv_rows, paired, read
from v3_travel_run import YARD, digest, run_queue, source, trial
from v3_travel_value import execute, protocols

ROUNDS = 4
COUNT = 6
SEED = 522711
# lead time, outward drag, spring, steering effort, curvature, yaw, lateral.
LOW = (.055, .45, .014, .040, .055, 4.8, .92)
HIGH = (.17, 2.4, .135, .23, .325, 8., 1.98)
FIRST = ((.105, 1.3, .042, .074, .14, 6.6, 1.60), (.14, 1.4, .04, .075, .32, 7.2, 1.65),
         (.08, .8, .062, .135, .185, 6.7, 1.48), (.105, .65, .056, .08, .28, 5.75, 1.24),
         (.11, 1.7, .082, .115, .18, 5.92, 1.35))
ENDPOINTS = dict(primary='selected', candidate='shock/selected')


def get(path):
    return json.loads(path.read_text())


def tasks(n, offset, levels, *, course='haul', sample=False):
    return {f'h{i+1}': trial(course, offset+i, program=('S', 'R')[i % 2],
                            fixture=('standard', 'cross')[i//2 % 2], height=levels[i % len(levels)],
                            sample=offset+10000+i if sample else None) for i in range(n)}


def lessons(step):
    # The last 12 trials per finalist use fresh assignments. They are selection
    # data and will never appear in the table of unseen sensor/action seeds.
    levels = ((1.062, 1.08, 1.08, 1.062), (1.082, 1.06, 1.06, 1.082),
              (.942, .929, 1.072, 1.076), (1.084, 1.073, .918, .939),
              (.927,)*4+(1.064,)*4+(1.081,)*4)
    return tasks(len(levels[step]), 521001+step*100, levels[step])


def holdout():
    spec = pace_cases('primary')
    route = {k: dict(v, seed=531001+j) for j, (k, v) in enumerate(spec['route'][1].items())
             if v['course'] != 'haul'}
    pose = {k: dict(v, seed=531101+j) for j, (k, v) in enumerate(spec['pose'][1].items())}
    return dict(empty=('test', route), pose=('extended', pose),
                haul=('test', tasks(16, 531201, (.916,)*4+(.977,)*4+(1.069,)*4+(1.085,)*4)),
                loop=('circuit', tasks(8, 531301, (.931,)*4+(1.083,)*4, course='circuit')),
                noise=('stress', tasks(8, 531401, (.923,)*4+(1.077,)*4, sample=True)))


def excursion(height, lag=15):
    """Largest finite-time rise and drop of the lip in mm, not cylinder travel."""
    data = np.asarray(height, dtype=np.float64)
    check(data.ndim == 1 and len(data) and lag >= 1 and np.isfinite(data).all(),
          'Invalid cutting-edge measurements')
    if len(data) <= lag:
        return 0., 0.
    delta = 1000.*(data[lag:]-data[:-lag])
    return max(0., float(delta.max())), max(0., float(-delta.min()))


def response(base, key, result):
    """Monitor incoming travel only, before the authorized pre-lift zone."""
    empty = dict(frames=0, rise_mm=None, drop_mm=None, force_n=None, both=0, touched=0,
                 peak_gamma=None, speed_difference=None)
    if len(result.get('legs', ())) < 2:
        return empty
    t = np.arange(result['legs'][1]['start_tick'], result['t1']+1)
    with np.load(base/(key+'.shadow.npz'), allow_pickle=False) as data:
        check(str(data['actor_sha256']) == result['actor_sha256'], 'Changed policy record')
        t = t[30.*data['observation'][t//5, 68] >= 5.]
    if not len(t):
        return empty
    check(np.all(np.diff(t) == 1), 'Split pre-lift interval')
    with (base/(key+'.exec.csv')).open() as f:
        stream = csv.DictReader(f)
        logs = [v for i, v in enumerate(stream) if t[0] <= i <= t[-1]]
    check(len(logs) == len(t) and all(int(v['tick']) == k and v['accepted'] == '1' and
          v['stage'] == 'EnterDock' for v, k in zip(logs, t)), 'Missing turn evidence')
    h, a, b, g, v, w = np.array([[float(item[k]) for k in
                                 ('lip_y', 'left_n', 'right_n', 'gamma', 'speed', 'wheel_speed')]
                                for item in logs]).T
    rise, drop = excursion(h)
    force = abs(np.stack([a, b]))
    check(force.max() <= LIFT_FORCE+1., 'Invalid lifting force')
    sat = force >= LIFT_FORCE-1.
    return dict(frames=len(t), rise_mm=rise, drop_mm=drop, force_n=float(force.max()),
                both=int(sat.all(0).sum()), touched=int(sat.any(0).sum()),
                peak_gamma=float(abs(g).max()), speed_difference=float(abs(v-w).max()))


def cost(item, shock):
    if not shock['frames']:
        check(not item['passed'], 'Missing incoming section in an accepted haul')
        return 120.
    guard = item['drive']['with_motor_outside']
    ref = 22. if item['spec']['program'] == 'S' else 35.
    stroke = max(item['carry_peak_mm'])
    # Development-only policy search. Misses dominate the ordering. The
    # dimensionless terms below never enter the controller or its limiter.
    return (60.*(not item['passed']) + 4.*(guard > 0) + .012*guard
            + .55*(shock['drop_mm']/65.)**2 + .30*(shock['rise_mm']/55.)**2
            + .20*(max(0., shock['speed_difference']-.14)/.12)**2
            + .45*(max(0., shock['peak_gamma']-.384)/.012)**2
            + .45*(max(0., shock['force_n']/LIFT_FORCE-.80)/.20)**2
            + .045*shock['touched'] + .075*shock['both'] + .60*(stroke/2.)**2
            + .85*item['spatial_rmse'][0]/.020 + 1.25*item['duration_s']/ref)


def parameters(parent, point):
    result = {k: a.copy() for k, a in parent.items()}
    if point is not None:
        p = np.asarray(point, np.float64)
        check(p.shape == (7,) and np.all(p >= LOW) and np.all(p <= HIGH),
              'Gain search outside its bounds')
        result['log_turn'][:] = np.log(p[:5])
        result['log_gain'][6:8] = np.log(p[5:])
    return result


def candidates(i, history):
    check(len(history) == i and 0 <= i <= ROUNDS, 'Wrong generation')
    if not i:
        return [None]+[list(p) for p in FIRST]
    if i == ROUNDS:
        # Re-evaluate unique alternatives together. Keep the original as a reference.
        options = []
        for rank in range(COUNT-1):
            for group in reversed(history):
                point = group['points'][group['order'][rank]]
                if point not in options:
                    options.append(point)
                    if len(options) == COUNT-1:
                        return [None]+options
        raise ValueError('Missing distinct finalists')
    ref = history[-1]
    best = [ref['points'][k] for k in ref['order'][:3]]
    x = np.log(best)
    center = np.average(x, axis=0, weights=[.5, .3, .2])
    spread = np.maximum(x.std(0)*.90, (.76**i)*np.array([.16, .28, .38, .26, .34, .105, .12]))
    draws = np.random.default_rng(SEED+i).normal(center, spread, (COUNT-3, len(center)))
    return [None, best[0], best[1]]+np.clip(np.exp(draws), LOW, HIGH).tolist()


def plan(root, nominal, create=False):
    base = root/'shock'
    ref = digest(root/'selected/actor.npz')
    check(ref == get(root/'selection.json')['selected'], 'Changed frozen primary')
    data = dict(primary=ref, nominal=digest(nominal), runtime=source(YARD),
                code=digest(Path(__file__)), seed=SEED, count=COUNT, rounds=ROUNDS,
                search=[lessons(i) for i in range(ROUNDS+1)],
                tests={k: [r, p] for k, (r, p) in holdout().items()})
    if create:
        base.mkdir()
        write(base/'plan.json', data)
    check(data == get(base/'plan.json'), 'Changed shock study')
    return base


def build(folder, i, ref, nominal, points, create=False):
    records = []
    with np.load(ref, allow_pickle=False) as parent:
        for j, point in enumerate(points):
            member = folder/f'p{j}'
            path = member/'actor.npz'
            weights = parameters(parent, point)
            if create:
                member.mkdir(parents=True)
                if point is None:
                    copyfile(ref, path)
                else:
                    with path.open('xb') as f:
                        np.savez_compressed(f, **weights)
            with np.load(path, allow_pickle=False) as actual:
                check(set(weights) == set(actual) and
                      all(np.array_equal(actual[k], v) for k, v in weights.items()), 'Wrong feedback gains')
            TravelActor(path, digest(nominal))
            proof = protocols(member, {'rollouts': ('fit', lessons(i))}, path, nominal, create)
            records.append(dict(actor=digest(path), point=point, protocol=proof['rollouts']))
    check(len({m['actor'] for m in records}) == COUNT, 'Duplicate stage member')
    return records


def measure(folder, rows):
    return {k: response(folder, k, r) for k, r in rows.items()}


def aggregate(rows, data):
    values = [cost(r, data[k]) for k, r in rows.items()]
    return dict(score=.65*float(np.mean(values))+.35*max(values),
                passed=sum(r['passed'] for r in rows.values()),
                corrections=sum(r['drive']['with_motor_outside'] for r in rows.values()),
                drop=max((v['drop_mm'] or 0.) for v in data.values()),
                touched=sum(v['touched'] for v in data.values()),
                pose=max(max(r['carry_peak_mm']) for r in rows.values()),
                rmse=1000.*float(np.mean([r['spatial_rmse'][0] for r in rows.values()])),
                seconds=sum(r['duration_s'] for r in rows.values()))


def rank(stats):
    # p0 is reported but not eligible for the supplementary pair.
    return sorted(range(1, COUNT), key=lambda j: (-stats[j]['passed'], stats[j]['score'], j))


def evaluate_group(folder, i, design, *, measured):
    scores, outcomes, signals = [], [], []
    stored = get(folder/'ranking.json')['signals'] if not measured else None
    for j, entry in enumerate(design):
        path = folder/f'p{j}'/'rollouts'
        protocol, rows = read(path, lessons(i), 'fit')
        check(protocol['actor_sha256'] == entry['actor'] and
              all(r['command_replay_error'] <= 2.e-6 for r in rows.values()), 'Unverified physical trial')
        values = measure(path, rows) if measured else stored[j]
        outcomes.append(digest(path/'evaluation.json'))
        signals.append(values)
        scores.append(aggregate(rows, values))
    return dict(scores=scores, order=rank(scores), signals=signals, trials=outcomes,
                points=[v['point'] for v in design])


def fit(root, nominal, projects=(), domain=81, stop=ROUNDS+1, *, measured=False):
    base = plan(root, nominal)
    check(1 <= stop <= ROUNDS+1, 'Invalid population count')
    history = []
    for i in range(stop):
        folder = base/f'g{i:02}'
        pop, ranking = folder/'population.json', folder/'ranking.json'
        create = bool(projects) and not pop.exists()
        params = candidates(i, history)
        design = build(folder, i, root/'selected/actor.npz', nominal, params, create)
        proof = dict(design=design, plan=digest(base/'plan.json'),
                     parent=digest(base/f'g{i-1:02}'/'ranking.json') if i else None)
        if create:
            write(pop, proof)
        check(proof == get(pop), 'Changed simulation population')
        if projects and not ranking.exists():
            queue = []
            for key in sorted(lessons(i), key=lambda k: lessons(i)[k]['program'] != 'R'):
                for j in range(COUNT):
                    member = folder/f'p{j}'
                    path = member/'rollouts'
                    if not (path/(key+'.run.json')).exists():
                        queue.append((path, member/'actor.npz', key))
            if queue:
                run_queue(queue, nominal, projects, domain)
            for j in range(COUNT):
                member = folder/f'p{j}'
                validate(member/'rollouts', member/'actor.npz', nominal)
            write(ranking, evaluate_group(folder, i, design, measured=True))
        actual = evaluate_group(folder, i, design, measured=measured)
        check(actual == get(ranking), 'Changed training score')
        history.append(actual)
        print('Stage', i+1, 'best', actual['order'][0],
              actual['scores'][actual['order'][0]], flush=True)
    return history


def endpoints(root, nominal, create=False, *, measured=False):
    history = fit(root, nominal, measured=measured)
    base = root/'shock'
    winner = history[-1]['order'][0]
    path = base/f'g{ROUNDS:02}'/f'p{winner}'/'actor.npz'
    dest = base/'selected'
    if create:
        dest.mkdir()
        copyfile(path, dest/'actor.npz')
        copyfile(nominal, dest/'nominal.json')
    check(digest(path) == digest(dest/'actor.npz') and digest(nominal) == digest(dest/'nominal.json'),
          'Changed finalist')
    test = {name: protocols(base/'test'/name, holdout(), root/model/'actor.npz', nominal, create)
            for name, model in ENDPOINTS.items()}
    meta = dict(winner=winner, model=digest(path), ranking=digest(path.parent.parent/'ranking.json'),
                tests=test, plan=digest(base/'plan.json'))
    if create:
        write(base/'selection.json', meta)
    check(meta == get(base/'selection.json'), 'Changed test assignment')
    return history


def report(root, nominal, output):
    history = endpoints(root, nominal, measured=True)
    base = root/'shock'
    summary, saved, events, scores = {}, {}, [], []
    for i, group in enumerate(history):
        for j, data in enumerate(group['scores']):
            scores.append(dict(generation=i, member=j, finalist=i == ROUNDS,
                               reference=j == 0, **data))
    for arm in ENDPOINTS:
        summary[arm], saved[arm] = {}, {}
        for section, (role, spec) in holdout().items():
            folder = base/'test'/arm/section
            _, ledgers = read(folder, spec, role)
            saved[arm][section] = ledgers
            q = summarize(ledgers, section == 'loop')
            if section == 'haul':
                for key, high in (('known_1085', True), ('other_heights', False)):
                    subset = {k: r for k, r in ledgers.items() if (r['spec']['height'] == 1.085) == high}
                    q[key] = summarize(subset, False)
            if section == 'pose':
                q['recovered'] = sum(bool(r['recovery'] and r['recovery']['met_probe'])
                                     for r in ledgers.values())
            summary[arm][section] = q
            if section not in ('haul', 'loop', 'noise'):
                continue
            for key, r in ledgers.items():
                window = r.get('sections', {}).get('haul') if section == 'loop' else r
                if window is None:
                    check(not r['passed'], 'Missing loaded window')
                    continue
                signals = response(folder, key, window)
                events.append(dict(arm=arm, section=section, key=key, program=r['spec']['program'],
                                   height=r['spec']['height'], material=r['material'], passed=r['passed'],
                                   known_1085=r['spec']['height'] == 1.085,
                                   mission_outside=r['drive']['with_motor_outside'],
                                   haul_outside=window['drive']['with_motor_outside'], **signals))
    comparisons = {key: paired(saved['candidate'][key], saved['primary'][key])
                   for key in ('empty', 'haul', 'noise')}
    output.mkdir(exist_ok=False)
    write(output/'summary.json', dict(scores=summary, comparisons=comparisons))
    csv_rows(output/'members.csv', scores)
    csv_rows(output/'motion.csv', events)


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('root', type=Path)
    cli.add_argument('nominal', type=Path)
    cli.add_argument('--domain', type=int, default=81)
    cli.add_argument('--stop', type=int, default=ROUNDS+1)
    cli.add_argument('--arm', choices=tuple(ENDPOINTS))
    cli.add_argument('--groups', nargs='+', choices=tuple(holdout()))
    mode = cli.add_mutually_exclusive_group(required=True)
    mode.add_argument('--plan', action='store_true')
    mode.add_argument('--fit', nargs='+', type=Path)
    mode.add_argument('--lock', action='store_true')
    mode.add_argument('--test', nargs='+', type=Path)
    mode.add_argument('--report', type=Path)
    args = cli.parse_args()
    if args.plan:
        plan(args.root, args.nominal, True)
    elif args.fit:
        fit(args.root, args.nominal, args.fit, args.domain, args.stop)
    elif args.lock:
        endpoints(args.root, args.nominal, True, measured=True)
    elif args.report:
        report(args.root, args.nominal, args.report)
    else:
        if args.arm is None:
            cli.error('--test requires --arm')
        endpoints(args.root, args.nominal)
        execute(args.root/'shock/test'/args.arm, args.root/ENDPOINTS[args.arm]/'actor.npz',
                args.nominal, holdout(), args.test, args.domain, args.groups)
