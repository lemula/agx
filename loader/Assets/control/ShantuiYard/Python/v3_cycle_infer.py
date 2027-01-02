"""Offline, read-only replay of the exported NumPy policy. No actuator interface."""
import argparse
import hashlib
import json
from pathlib import Path
import sys

import numpy as np


def verify(folder):
    info = json.loads((folder/'manifest.json').read_text())
    for name, expected in info['files'].items():
        file = (folder/name).resolve(strict=True)
        if not file.is_relative_to(folder.resolve()) or hashlib.sha256(file.read_bytes()).hexdigest() != expected:
            raise ValueError('Changed bundle member '+name)
    return info


def infer(folder):
    info = verify(folder)
    sys.path.insert(0, str(folder.resolve()))
    from shantui_yard.v3_cycle_actor import CycleActor
    actor = CycleActor(folder/'actor.npz', info['files']['nominal.json'])
    with np.load(folder/'example.npz', allow_pickle=False) as archive:
        obs, action, goals = (archive[k] for k in ('observation', 'action', 'goals'))
    if (obs.ndim != 2 or obs.shape[1] != 160 or obs.dtype != np.float32 or len(obs) < 1 or
            action.shape != (len(obs), 4) or goals.shape != (len(obs), 2) or
            not all(np.isfinite(a).all() for a in (action, obs, goals))):
        raise ValueError('Expected one finite, complete policy sequence')
    output, targets = [], []
    for sample in obs:
        output.append(actor.step(sample))
        targets.append((actor.prediction, actor.goal))
    change = float(np.abs(np.asarray(output)-action).max())
    goal = float(np.abs(np.asarray(targets)-goals).max())
    if not (change <= 3.e-5 and goal <= 2.e-6):
        raise ValueError(f'Inference discrepancy {change} / {goal}')
    return dict(checkpoint=info['files']['actor.npz'], decisions=len(obs), action_max_abs=change,
                goal_max_abs_m=goal, artifact='offline sequence replay', passed=True)


if __name__ == '__main__':
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('bundle', nargs='?', type=Path, default=Path(__file__).resolve().parent)
    print(json.dumps(infer(ap.parse_args().bundle), indent=2))
