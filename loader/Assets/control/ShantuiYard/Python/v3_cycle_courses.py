"""Reproducible physical draws for one-bucket on-policy experiments.

The same draw is reused across methods, *not* across changed policies.
No test families are generated here. All heights are scale factors.
"""
from pathlib import Path

import numpy as np

from v3_cycle_run import trial, digest, freeze, run, write, identity, init_actor
from v3_cycle_replay import load
from v3_cycle_objective import STAGES, initial_price
from v3_dataset import check

CURRICULUM = (('L2', 1.), ('L2', 1.), ('L3', 1.), ('L4', .5), ('L4', 0.),
              ('L5', 0.), ('L5', 0.), ('L5', 0.))
SEEDS = (417, 521, 643)
GATES = {2: .85, 3: .85, 4: .8, 5: .8, 8: .8}


def draws(number, seed, dev=False):
    """Cross both original routes and materials in every stratum."""
    stage, _ = CURRICULUM[number-1]
    check(1 <= number <= len(CURRICULUM) and seed in SEEDS, 'Unknown training block')
    # Fixed development templates for the entire seed x objective matrix.
    rng = np.random.default_rng([711 if dev else seed, number, 860144])
    bouts = 2 if dev else 4
    trials = {}
    for i in range(bouts):
        lo, hi = ((.912, .995) if i == 0 else (1.051, 1.099)) if dev else (
            (.912, .969), (.97, 1.023), (1.024, 1.064), (1.065, 1.099))[i]
        scale = round(float(rng.uniform(lo, hi)), 6)
        for j, program in enumerate(('S', 'R')):
            spawn = [-10., -12.8, 0.]
            if stage in ('L4', 'L5'):
                displacement = rng.uniform(-1., 1., 3)*np.array([.06, .045, .008])
                spawn = np.round(spawn+displacement, 6).tolist()
            sensor = (9000000 if dev else 2000000+seed*1000) + number*10+i*2+j
            for medium in ('sand', 'rock'):
                sample = None if dev else int(rng.integers(1, 2**31-1))
                trials[f'e{len(trials)+1:02}'] = trial(program, medium, scale, sensor,
                                                       sample=sample, spawn=spawn)
    return trials


def design(out, parent, nominal, timing_path):
    out.mkdir(parents=True, exist_ok=False)
    start = out/'start.npz'
    init_actor(parent, nominal, start, slowdown=(.28, 0.), goal=1.17, seed=10473)
    data = dict(format='v3-cycle-draws-v1', seeds=list(SEEDS), steps=CURRICULUM, gates=GATES,
                design_sha256=digest(Path(__file__)), start=digest(start), parent=digest(parent),
                nominal=digest(nominal), calibration=digest(timing_path), code=identity(),
                price=initial_price(load(timing_path)['timing']),
                train={str(s): {str(i): draws(i, s) for i in range(1, len(CURRICULUM)+1)} for s in SEEDS},
                dev={str(i): draws(i, SEEDS[0], True) for i in GATES})
    write(out/'draws.json', data)
    return start


def acquire(book, folder, actor, nominal, projects, number, seed, dev=False, domain=71):
    """Resume only missing episodes, never discard a physical failure."""
    spec = load(book/'draws.json')
    tag = str(number)
    trials = spec['dev'][tag] if dev else spec['train'][str(seed)][tag]
    stage = spec['steps'][number-1][0]
    role = 'dev' if dev else 'train'
    check(spec['nominal'] == digest(nominal) and spec['code'] == identity() and
          spec['start'] == digest(book/'start.npz') and trials == draws(number, seed, dev),
          'Changed training allocation')
    if not folder.exists():
        freeze(folder, actor, nominal, trials, role, STAGES[stage])
    p = load(folder/'protocol.json')
    check(p['scope'] == STAGES[stage] and p['role'] == role and p['trials'] == trials and
          p['code'] == identity() and p['actor'] == digest(actor) and
          p['nominal'] == digest(nominal), 'Batch changed on resume')
    todo = [k for k in trials if not (folder/(k+'.index.json')).exists()]
    if todo:
        run(folder, actor, nominal, projects, names=todo, domain=domain, compress=True)
