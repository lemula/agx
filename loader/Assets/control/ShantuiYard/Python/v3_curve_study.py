"""Frozen regression matrix for the phase-3 loaded-turn stroke failures.

Run exactly the same contact and unloading controller as before. Only the
speed neuron is changed. These are known failures, never held-out material.
"""
import argparse
import json
from pathlib import Path

import numpy as np

from v3_travel_backend import CURVE, configured
from v3_travel_data import validate
from v3_travel_run import digest, freeze, run_queue, trial, write
from shantui_yard.v3_rl_actor import RESERVE

# Deterministic programs from V3 phase 3. Geometry, sensors and actors must
# agree with the recorded experiment. Include all subsequent unload faults.
HISTORY = {
    'h17': ('lift/test/zero/haul', trial('haul', 610217, height=1.051)),
    'n2': ('reverse/freshRef', trial('circuit', 120402, program='R', height=.95)),
    'n6': ('reverse/freshRef', trial('circuit', 120406, program='R', height=1.05)),
    'l3': ('approach/main-route', trial('haul', 151103, height=.965, fixture='cross')),
    'c5': ('approach/main-loop', trial('circuit', 151125, height=1.045)),
    'l4': ('pace/test/primary/loop', trial('circuit', 441104, program='R', height=.935, fixture='cross')),
}
ARMS = dict(parent=(0., 0.), early=(.28, 0.), half=(.46, 0.),
            slow=(.62, 0.), late=(0., .55), mix=(.25, .32))


def export(actor, dst, coefficients):
    with np.load(actor, allow_pickle=False) as params:
        assert str(params['format']) == RESERVE
        with dst.open('xb') as f:
            np.savez_compressed(f, **{k: params[k] for k in params.files if k != 'format'},
                                format=CURVE, slowdown=np.asarray(coefficients, dtype=np.float32))


def prepare(src, out):
    out.mkdir(parents=True, exist_ok=False)
    actor, nominal = src/'selected/actor.npz', src/'selected/nominal.json'
    for name, (folder, spec) in HISTORY.items():
        original = json.loads((src/folder/'protocol.json').read_text())
        if original['trials'][name] != spec or original['nominal_sha256'] != digest(nominal):
            raise ValueError('Historical input mismatch')
    for arm, factor in ARMS.items():
        path = out/(arm+'.npz')
        export(actor, path, factor)
        freeze(out/arm, path, nominal, {name: spec for name, (_, spec) in HISTORY.items()},
               'test', runtime=CURVE)
    write(out/'experiment.json', dict(parent=digest(actor), coefficients=ARMS, references=HISTORY,
                                      protocols={a: digest(out/a/'protocol.json') for a in ARMS}))


def execute(src, out, projects, include=None):
    nominal = src/'selected/nominal.json'
    lock = json.loads((out/'experiment.json').read_text())
    if (lock['parent'] != digest(src/'selected/actor.npz') or
            lock['protocols'] != {a: digest(out/a/'protocol.json') for a in ARMS}):
        raise ValueError('Experiment changed')
    jobs = [(out/a, out/(a+'.npz'), name)
            for name in HISTORY for a in ARMS if include is None or a+'/'+name in include]
    with configured(projects, CURVE):
        run_queue(jobs, nominal, projects, first_domain=71)


if __name__ == '__main__':
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('source', type=Path)
    ap.add_argument('destination', type=Path)
    ap.add_argument('projects', nargs='*', type=Path)
    ap.add_argument('--prepare', action='store_true')
    ap.add_argument('--check', action='store_true')
    ap.add_argument('--only', nargs='+')
    a = ap.parse_args()
    if a.prepare:
        prepare(a.source, a.destination)
    if a.projects:
        execute(a.source, a.destination, a.projects, a.only)
    if a.check:
        for arm in ARMS:
            validate(a.destination/arm, a.destination/(arm+'.npz'), a.source/'selected/nominal.json')
