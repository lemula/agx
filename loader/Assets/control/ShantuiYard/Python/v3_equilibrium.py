"""Estimate a two-coordinate feature offset for the travel network.

Use the *measured* stroke at entry to the long loaded leg, never an action
from that leg. The observation stays the signed distance to the terminal
interval. Neither a future time-indexed signal nor a low-level command is
provided by the supervisor.
"""
import argparse
from pathlib import Path

import numpy as np

from v3_trace import check, fingerprint
from v3_collect import write
from v3_travel_model import SPLIT


def measure(root):
    # The onset of EnterDock is a training-only sample boundary. Its
    # phase name and the material label are never actor inputs.
    samples = {}
    for i in SPLIT['fit']:
        for suffix in 'ab':
            name = f'p{i:02}{suffix}'
            filename = root/f'{name}.signals.npz'
            with np.load(filename, allow_pickle=False) as archive:
                states, phase = archive['si'], archive['stage_pre']
                inbound = phase == 'EnterDock'
                starts = np.flatnonzero(inbound & ~np.r_[False, inbound[:-1]])
                check(starts.size and np.all(phase[starts-1] == 'ExitBay'), 'Unexpected handover')
                actual = states[starts, 82:84].astype(float)
                check(np.max(abs(actual-[.070, .112])) < .002, 'Invalid calibration pose')
                offset = 1000.*(np.clip(actual, [.2695, .0945], [.2705, .0955])-actual)
                samples[name] = dict(starts=starts.tolist(), error_mm=offset.tolist(),
                                     digest=fingerprint(filename))
    points = np.vstack([s['error_mm'] for s in samples.values()])
    return dict(median_mm=np.median(points, axis=0).tolist(), examples=len(points), inputs=samples)


def initialize(root, actor, out):
    from v3_rl import export, load_policy
    import torch
    digest = fingerprint(root/'nominal.json')
    model = load_policy(actor, digest)
    info = measure(root)
    check(model.equilibrium_mm is None, 'Expected parent without the equilibrium feature')
    model.equilibrium_mm = torch.nn.Parameter(torch.tensor(info['median_mm'], dtype=torch.float32))
    out.mkdir(parents=True, exist_ok=False)
    export(model, out/'actor.npz', digest)
    write(out/'equilibrium.json', dict(info, parent=fingerprint(actor),
                                      actor_sha256=fingerprint(out/'actor.npz')))
    print(info['examples'], info['median_mm'])


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    for arg in ('phase2', 'actor', 'out'):
        parser.add_argument(arg, type=Path)
    args = parser.parse_args()
    initialize(args.phase2, args.actor, args.out)
