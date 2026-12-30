"""Small model-free policy search on *training* AGX hauls after the PPO study.

Four continuous interpolation coefficients modify only learned chassis gains
in a single checkpoint. The GRU, implement responses, exploration scale and
all external limits stay fixed. Search feedback is never read at deployment.
Separate from the original PPO score, development choice and confirmation.
"""
import argparse
import json
from pathlib import Path
from shutil import copyfile

import numpy as np

from v3_collect import write
from v3_trace import check
from v3_travel_confirm import select
from v3_travel_data import TravelActor, validate
from v3_travel_report import csv_rows, flat_row, paired, read
from v3_travel_run import YARD, digest, run_queue, source, trial
from v3_travel_value import execute, protocols, tests
from v3_travel_followup import summarize

PARENTS = ('confirm/candidate', 'selected', 'speed/initial')
FOLDERS = dict(primary='selected', parent='confirm/candidate', refined='refine/selected')
ROUNDS = 5
COUNT = 6
SEED = 32803


def read_json(p):
    return json.loads(p.read_text())


def lessons(step):
    heights = ((.995, 1.01, 1.005, .99), (1.05, .96, .95, 1.04),
               (.945, 1.055, 1.045, .955), (1.065, .935, .965, 1.035),
               (.975, 1.025, 1.06, .94))[step]
    return {f'h{i}': trial('haul', 352001+step*10+i, program=('S', 'R')[i % 2],
                           fixture=('standard', 'cross')[i//2], height=h) for i, h in enumerate(heights)}


def holdout():
    """New assignments, same geometry. No dependency on observed test results."""
    result = {}
    n = 364000
    for group, (role, tasks) in tests().items():
        sub = {}
        for k, spec in tasks.items():
            n += 1
            height = spec['height']
            if spec['fixture'] != 'empty':
                height = .915 if height < 1. else 1.085
            sub[k] = dict(spec, seed=n, height=height, sample=n+10000 if role == 'stress' else None)
        result[group] = role, sub
    return result


def blend(parent, primary, speed, fractions):
    """Interpolate in log space. No new mode, network, action or online blend."""
    t = np.asarray(fractions, dtype=np.float64)
    check(t.shape == (4,) and np.all((t >= 0.) & (t <= 1.)), 'Invalid gain fractions')
    check(set(parent) == set(primary) == set(speed), 'Different controller schemas')
    out = {k: p.copy() for k, p in parent.items()}

    def move(name, region, toward, f):
        a, b = parent[name][region], toward[name][region]
        out[name][region] = (1.-f)*a.astype(np.float64)+f*b.astype(np.float64)

    move('log_gain', slice(4, 11), primary, t[0])
    move('log_turn', slice(0, 3), primary, t[1])
    move('log_turn', slice(3, 5), primary, t[2])
    speed_ref = (primary if np.array_equal(parent['log_gain'][:3], speed['log_gain'][:3]) else speed)
    move('log_gain', slice(0, 3), speed_ref, t[3])
    check(np.array_equal(parent['log_gain'][11:], out['log_gain'][11:]), 'Changed implement response')
    return out


def penalty(result):
    """Minimize measured travel costs. Failed runs never gain from a short duration."""
    check(result['unity_exit'] in (0, 1), 'Do not score an incomplete editor exit')
    d = result['drive']
    charge = d['with_motor_outside']
    time = result['duration_s']/(24. if result['spec']['program'] == 'S' else 38.)
    error = result['spatial_rmse'][0]/.05
    peak = result['spatial_peak'][0]/.10
    pose = max(result['carry_peak_mm'])/2.
    reserve = max(0., (result['max_abs_hinge_rad']-.385)/.015)
    return (100.*(not result['passed']) + 4.*(charge > 0) + 20.*charge/result['steps']
            + time + error + .2*peak + .25*pose + .14*reserve**2)


def generation(step, history):
    check(0 <= step < ROUNDS and len(history) == step, 'Missing earlier generations')
    if not step:
        return np.array([[0., 0., 0., 0.], [1., 1., 1., 0.], [.50, .50, .50, .50],
                         [.88, .30, .45, .15], [.65, .78, .20, .25], [.25, .25, .80, .65]])
    # Three elites, diagonal variance floor. Remeasure the incumbent and
    # parent on this round's new physical assignments before every update.
    old = history[-1]
    elite = np.array([old['members'][j]['fraction'] for j in old['order'][:3]])
    mean = np.array([.5, .3, .2])@elite
    spread = np.maximum(elite.std(0), .19*.82**(step-1))
    rng = np.random.default_rng(SEED+step)
    rows = [np.zeros(4), elite[0], mean]
    unique = []
    for item in rows:
        if not any(np.allclose(item, v) for v in unique):
            unique.append(item)
    for perturb in rng.normal(size=(100, 4)):
        point = np.clip(mean+spread*perturb, 0., 1.)
        if min(np.linalg.norm(point-v) for v in unique) > .04:
            unique.append(point)
            if len(unique) == COUNT:
                break
    check(len(unique) == COUNT, 'Insufficient distinct candidates')
    return np.asarray(unique)


def plan(root, nominal, create=False):
    select(root, nominal)
    base = root/'refine'
    proof = dict(selection=digest(root/'confirm/selection.json'), nominal=digest(nominal),
                 parents={k: digest(root/k/'actor.npz') for k in PARENTS}, code=source(YARD),
                 method=digest(Path(__file__)), tasks=[lessons(i) for i in range(ROUNDS)],
                 independent=holdout(), population=COUNT, search_seed=SEED)
    if create:
        base.mkdir()
        write(base/'plan.json', proof)
    check(read_json(base/'plan.json') == json.loads(json.dumps(proof)), 'Changed policy search design')
    return base


def member(root, nominal, i, j, point, create=False):
    path = root/'refine'/f'g{i:02}'/f'p{j}'
    model = path/'actor.npz'
    with np.load(root/PARENTS[0]/'actor.npz', allow_pickle=False) as a, \
            np.load(root/PARENTS[1]/'actor.npz', allow_pickle=False) as b, \
            np.load(root/PARENTS[2]/'actor.npz', allow_pickle=False) as c:
        params = blend(a, b, c, point)
    if create:
        path.mkdir(parents=True)
        if j == 0:
            copyfile(root/PARENTS[0]/'actor.npz', model)
        else:
            with model.open('xb') as stream:
                np.savez_compressed(stream, **params)
    with np.load(model, allow_pickle=False) as data:
        check(set(params) == set(data.files) and all(np.array_equal(data[k], params[k]) for k in params),
              'Unexpected search checkpoint')
    TravelActor(model, digest(nominal))
    label = protocols(path, {'rollouts': ('fit', lessons(i))}, model, nominal, create)
    return dict(fraction=point.tolist(), actor=digest(model), data=label['rollouts'])


def ranking(base, i, design):
    evaluations, score = {}, []
    for j, candidate in enumerate(design):
        folder = base/f'g{i:02}'/f'p{j}'/'rollouts'
        protocol, rows = read(folder, lessons(i), 'fit')
        check(protocol['actor_sha256'] == candidate['actor'] and all(r['command_replay_error'] <= 2.e-6
              for r in rows.values()), 'Unverified member')
        price = [penalty(r) for r in rows.values()]
        evaluations[str(j)] = digest(folder/'evaluation.json')
        score.append(dict(cost=.75*float(np.mean(price))+.25*max(price),
                          passed=sum(r['passed'] for r in rows.values()),
                          outside=sum(r['drive']['with_motor_outside'] for r in rows.values()),
                          time=sum(r['duration_s'] for r in rows.values()),
                          rear_mm=1000.*float(np.mean([r['spatial_rmse'][0] for r in rows.values()])),
                          carry=max(max(r['carry_peak_mm']) for r in rows.values())))
    order = sorted(range(COUNT), key=lambda n: (-score[n]['passed'], score[n]['cost'], n))
    return dict(members=design, scores=score, order=order, evaluations=evaluations)


def search(root, nominal, projects=(), domain=91, stop=ROUNDS):
    base = plan(root, nominal)
    check(1 <= stop <= ROUNDS, 'Unknown generation')
    history = []
    for i in range(stop):
        folder = base/f'g{i:02}'
        design_path = folder/'population.json'
        fresh = bool(projects) and not design_path.exists()
        coords = generation(i, history)
        population = [member(root, nominal, i, j, z, fresh) for j, z in enumerate(coords)]
        proof = dict(plan=digest(base/'plan.json'), population=population,
                     previous=digest(base/f'g{i-1:02}'/'ranking.json') if i else None)
        if fresh:
            write(design_path, proof)
        check(read_json(design_path) == proof, 'Changed sampling or incomplete generation')
        record = folder/'ranking.json'
        if projects and not record.exists():
            jobs = []
            for key in sorted(lessons(i), key=lambda k: lessons(i)[k]['program'] != 'R'):
                for j in range(COUNT):
                    p = folder/f'p{j}'
                    if not (p/'rollouts'/(key+'.run.json')).exists():
                        jobs.append((p/'rollouts', p/'actor.npz', key))
            if jobs:
                run_queue(jobs, nominal, projects, domain)
            for j in range(COUNT):
                p = folder/f'p{j}'
                validate(p/'rollouts', p/'actor.npz', nominal)
            result = ranking(base, i, population)
            write(record, result)
            print('Generation', i, 'order', result['order'], 'winner',
                  result['scores'][result['order'][0]], flush=True)
        current = ranking(base, i, population)
        check(read_json(record) == current, 'Changed rank or outcomes')
        history.append(current)
    return history


def freeze_tests(root, nominal, create=False):
    rounds = search(root, nominal)
    info = rounds[-1]
    best = info['order'][0]
    parent = info['members'][best]['actor']
    base = root/'refine'
    winner = base/'selected'
    src = base/f'g{ROUNDS-1:02}'/f'p{best}'/'actor.npz'
    if create:
        winner.mkdir()
        copyfile(src, winner/'actor.npz')
        copyfile(nominal, winner/'nominal.json')
    check(digest(src) == parent == digest(winner/'actor.npz') and
          digest(winner/'nominal.json') == digest(nominal), 'Changed final member')
    proof = dict(plan=digest(base/'plan.json'), winner=best, actor=parent,
                 ranking=digest(src.parent.parent/'ranking.json'), tests={})
    for label, folder in FOLDERS.items():
        proof['tests'][label] = protocols(base/'test'/label, holdout(), root/folder/'actor.npz',
                                          nominal, create)
    if create:
        write(base/'selection.json', proof)
    check(read_json(base/'selection.json') == proof, 'Changed refinement comparison')
    return rounds


def report(root, nominal, output):
    results, rows, evolution, saved = {}, [], [], {}
    rounds = freeze_tests(root, nominal)
    base = root/'refine'
    for i, entry in enumerate(rounds):
        for j in entry['order']:
            member_record = entry['members'][j]
            evolution.append(dict(generation=i, member=j, rank=entry['order'].index(j)+1,
                                  actor=member_record['actor'],
                                  **dict(zip(('tracking', 'restoring', 'turn_speed', 'feedback'),
                                             member_record['fraction'])), **entry['scores'][j]))
    for label in FOLDERS:
        results[label], saved[label] = {}, {}
        for group, (role, cases) in holdout().items():
            folder = base/'test'/label/group
            _, data = read(folder, cases, role)
            saved[label][group] = data
            stats = summarize(data, group == 'loop')
            if group == 'route':
                for name, loaded in [('empty', False), ('loaded', True)]:
                    part = {k: v for k, v in data.items() if (v['spec']['course'] == 'haul') == loaded}
                    stats[name] = summarize(part, False)
            stats['physical'] = sum(v['physical_passed'] for v in data.values())
            stats['unclean'] = [k for k, v in data.items() if v['unity_exit'] not in (0, 1)]
            results[label][group] = stats
            for name, trial_row in data.items():
                for section, row in trial_row.get('sections', {'full': trial_row}).items():
                    rows.append(dict(section=section, group=group, overall=trial_row['passed'],
                                     **flat_row(label, name, row, folder)))
    comparisons = {}
    for anchor in ('primary', 'parent'):
        values = comparisons[anchor] = {}
        for key in ('route', 'noise'):
            a, b = saved['refined'][key], saved[anchor][key]
            values[key] = paired(a, b)
            values[key]['refined_only'] = [k for k in a if a[k]['passed'] and not b[k]['passed']]
            values[key]['anchor_only'] = [k for k in a if b[k]['passed'] and not a[k]['passed']]
    output.mkdir(parents=True, exist_ok=False)
    csv_rows(output/'population.csv', evolution)
    csv_rows(output/'trials.csv', rows)
    write(output/'summary.json', dict(groups=results, comparisons=comparisons))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ('root', 'nominal'):
        parser.add_argument(key, type=Path)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument('--plan', action='store_true')
    mode.add_argument('--fit', nargs='+', type=Path)
    mode.add_argument('--lock', action='store_true')
    mode.add_argument('--test', nargs='+', type=Path)
    mode.add_argument('--report', type=Path)
    parser.add_argument('--arm', choices=tuple(FOLDERS))
    parser.add_argument('--groups', nargs='+', choices=tuple(holdout()))
    parser.add_argument('--stop', type=int, default=ROUNDS)
    parser.add_argument('--domain', type=int, default=91)
    args = parser.parse_args()
    if args.plan:
        plan(args.root, args.nominal, create=True)
    elif args.fit:
        search(args.root, args.nominal, args.fit, args.domain, args.stop)
    elif args.lock:
        freeze_tests(args.root, args.nominal, True)
    elif args.report:
        report(args.root, args.nominal, args.report)
    else:
        check(args.arm is not None, 'Run one frozen arm at a time')
        freeze_tests(args.root, args.nominal)
        execute(args.root/'refine/test'/args.arm, args.root/FOLDERS[args.arm]/'actor.npz',
                args.nominal, holdout(), args.test, args.domain, args.groups)
