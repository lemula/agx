"""Plan known-versus-held-out physics, paired PPO controls and goal interventions.

This file describes fixed-geometry generalization. It is NOT a joint hold-out
of the site layout. No execution, parameter search or scoring happens here.
"""
from pathlib import Path
import numpy as np

from v3_cycle_run import digest, trial, write, SUPPORTED, HELD_OUT
from v3_cycle_courses import SEEDS, CURRICULUM, GATES
from v3_cycle_replay import load
from v3_dataset import check

FINAL = len(CURRICULUM)
TRAINED = ('adaptive', 'scalar', 'fixed')
COMMON = ('reference', 'prior', 'frozen')
MARK = dict(sand='S', rock='R', dirt='D', wet='W', lime='L')
HEIGHT = (.905, .969, 1.036, 1.097)
STARTS = ((-.082, .052, .010), (.074, -.061, -.012),
          (.085, .079, -.011), (-.103, -.062, .013))


def cases():
    """Materials cross the same four poses per station. Yaw in radians."""
    result = {}
    for i, (height, (dx, dy, angle)) in enumerate(zip(HEIGHT, STARTS)):
        for j, station in enumerate(('S', 'R')):
            name = f'g{i+1}{station}'
            pose = [round(-10.+dx, 5), round(-12.8+dy, 5), angle]
            for substance in SUPPORTED:
                result[name+MARK[substance]] = trial(station, substance, height, 15203100+2*i+j, spawn=pose)
    return result


def allocation():
    rng = np.random.default_rng(831421)
    # Blocking each order by height and methods prevents grouping every
    # run of the same policy at either the start or end of the experiment.
    methods = list(COMMON)+[m+str(s) for m in TRAINED for s in SEEDS]
    manifest = cases()
    groups = []
    for k in (3, 2, 4, 1):
        for method in rng.permutation(methods):
            names = [n for n in manifest if n[1] == str(k)]
            groups.append(dict(arm=str(method), part=f'g{k}', trials=rng.permutation(names).tolist()))
    return dict(format='v3-cycle-evaluation-v1', seeds=list(SEEDS), planned=manifest,
                cluster={n:n[:3] for n in manifest}, sequence=groups, methods=methods,
                groups=dict(unseen=[k for k, v in manifest.items() if v['medium'] in HELD_OUT],
                            familiar=[k for k, v in manifest.items() if v['medium'] not in HELD_OUT]),
                main_comparison=['frozen', 'adaptive'], primary='unseen',
                primary_outcome='candidate minus base, strict Qeff (t/h), full penalty at 155 s',
                selection='fixed final update for every seed after passing all gates',
                inference='paired seed and geometry/site-cluster bootstrap, 10000 draws, 95% CI',
                boundary='seen layout and two job routes; held-out physical presets, poses, heights and noise',
                shared_previews=[.28, 0.], gate_denominator=8, max_ticks=15500,
                rules=['No ranking by blind tests', 'Include faults and post-rollout process failures',
                       'No update of the actor, priors, normalization or assignments from test results'])


def preregister(book):
    record = allocation()
    record.update(design_hash=digest(Path(__file__)), curriculum=digest(book/'draws.json'),
                  actor=digest(book/'start.npz'), prior=digest(book/'prior.npz'))
    write(book/'evaluation-plan.json', record)
    return record


def read_plan(book):
    spec = load(book/'evaluation-plan.json')
    check(spec['curriculum'] == digest(book/'draws.json') and spec['actor'] == digest(book/'start.npz')
          and spec['prior'] == digest(book/'prior.npz') and spec['design_hash'] == digest(Path(__file__))
          and all(spec[k] == v for k, v in allocation().items()), 'Changed evaluation design')
    return spec


def artifact(book, name):
    if name == 'reference':
        return None
    if name in ('prior', 'frozen'):
        return book/('prior.npz' if name == 'prior' else 'start.npz')
    method, seed = name[:-3], int(name[-3:])
    check(method in TRAINED and seed in SEEDS, 'Unknown evaluation arm')
    return book/str(seed)/method/f'save{FINAL:02}'/'actor.npz'


def final_check(book, method, seed):
    """Prove equal budget, checkpoint lineage and mean-action gate performance."""
    from v3_cycle_train import check_update
    prev = None
    track = book/str(seed)/method
    used = []
    for i in range(1, FINAL+1):
        dest = track/f'save{i:02}'
        step = load(dest/'step.json')
        check(step['advance'] and step['update'] == digest(dest/'update.json')
              and step['method'] == method and step['number'] == i and step['seed'] == seed,
              'Missing successful training step '+str(dest))
        actor = prev/'actor.npz' if prev else book/'start.npz'
        train = book/step['train']
        check_update(book, dest, train, actor, method, seed, i, prev)
        results = load(train/'evaluation.json')
        check(len(results) == 16 and all(r['actor'] == digest(actor) and r['exit_ok']
                                        for r in results.values()), 'Invalid on-policy allocation')
        if i in GATES:
            dev = book/step['dev']/'evaluation.json'
            check(step['evaluation'] == digest(dev) and step['passed']/step['total'] >= GATES[i]
                  and step['total'] == 8 and all(
                      r['actor'] == digest(dest/'actor.npz') and r['spec']['sample'] is None
                      for r in load(dev).values()), 'Unverified gate')
        if method == 'frozen':
            check(digest(dest/'actor.npz') == digest(book/'start.npz'), 'Sham arm changed')
        used.append(digest(dest/'step.json'))
        prev = dest
    return used


def seal(book, nominal, output):
    """Release material tests only after all experimental arms are frozen."""
    spec = read_plan(book)
    trained = {m+str(s): final_check(book, m, s) for m in (*TRAINED, 'frozen') for s in SEEDS}
    paths = {k: artifact(book, k) for k in spec['methods']}
    hashes = {k: digest(p) if p is not None else None for k, p in paths.items()}
    check(digest(nominal) == load(book/'draws.json')['nominal'], 'Mismatched reference')
    output.mkdir(exist_ok=False, parents=True)
    write(output/'sealed.json', dict(steps=trained, actors=hashes, nominal=digest(nominal),
                                     evaluation_plan=digest(book/'evaluation-plan.json')))
