"""Separate first-update effects from different AGX realizations.

No new simulation or model selection. At batch zero every source has the
same policy, sensor/action seeds and schedule. Cross the distinct training
tensors with all objectives, resetting both optimizers on every call. Do
not reuse a later batch this way: those policies have already diverged.
"""
import argparse
from hashlib import sha256
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from v3_collect import write
from v3_trace import check
from v3_travel_data import load
from v3_travel_run import digest
from v3_travel_value import OFFSET

SOURCES = dict(adaptive='value/adaptive', single='value/single', fixed='value/fixed', guard='guard')
# Native means scaled to mm/s, mrad/s, mm, mm. The two strokes are increments.
UNITS = np.array([2000., 300., 4.2, 5.75])


def tensor_digest(batch):
    """Identify identical training inputs; elapsed time and post-handover logs are irrelevant."""
    h = sha256()
    for key in sorted(batch):
        data = np.ascontiguousarray(batch[key])
        h.update(json.dumps([key, data.dtype.str, data.shape]).encode())
        h.update(data.tobytes())
    return h.hexdigest()


def differences(a, b):
    check(a.shape == b.shape and a.ndim == 2 and a.shape[1] == 4 and len(a) and
          np.isfinite(a).all() and np.isfinite(b).all(), 'Mismatched four-axis predictions')
    d = np.abs((a.astype(np.float64)-b.astype(np.float64))*UNITS)
    return dict(rms=np.sqrt(np.mean(d*d, axis=0)).tolist(), peak=d.max(0).tolist())


def collect(folder, nominal):
    from v3_rl import signals, stack, guard_inputs
    stages = folder/'train00'
    parent = folder/'initial/actor.npz'
    rollouts, attempts = [], {}
    protocol = json.loads((stages/'protocol.json').read_text())
    check(protocol['role'] == 'train' and len(protocol['trials']) == 16 and
          not (folder/'initial/trainer.pt').exists(), 'Need first on-policy batch only')
    for name in protocol['trials']:
        data = load(stages, name, parent, nominal)
        seq, _ = signals(data, strict=True, electric=True)
        seq['guard_inputs'] = guard_inputs(data, len(seq['active']))
        rollouts.append(seq)
        attempts[name] = dict(first_tick=int(data.ticks[0]), steps=int(seq['active'].sum()),
                              signal=tensor_digest(seq))
    batch = stack(rollouts)
    return batch, attempts


def first_change(base, other, name):
    """First divergent 100 Hz execution row. Tick zero follows the CSV header."""
    from itertools import zip_longest
    if base == other:
        return None
    filename = name+'.exec.csv'
    with (base/'train00'/filename).open('rb') as a, (other/'train00'/filename).open('rb') as b:
        check(next(a) == next(b), 'Different execution schemas')
        for i, (left, right) in enumerate(zip_longest(a, b)):
            if left != right:
                return i
    return None


def report(root, nominal, out):
    import torch
    from v3_rl import update, load_policy
    torch.set_num_threads(1)
    dirs = {k: root/v for k, v in SOURCES.items()}
    ref = dirs['adaptive']
    check(len({digest(p/'train00/protocol.json') for p in dirs.values()}) == 1 and
          len({digest(p/'initial/actor.npz') for p in dirs.values()}) == 1, 'Unmatched batch zero')
    runs, blocks = {}, {}
    for name, path in dirs.items():
        tensors, cases = collect(path, nominal)
        key = tensor_digest(tensors)
        label = blocks.setdefault(key, name)
        runs[name] = dict(source=label, tensors=key, steps=int(tensors['active'].sum()), cases=cases)
        if name == 'adaptive':
            ref_batch = tensors
        for k, row in cases.items():
            tick = first_change(ref, path, k)
            row['first_exec_change'] = tick
            row['changed_before_start'] = tick is not None and tick < min(
                row['first_tick'], runs['adaptive']['cases'][k]['first_tick'])
    models, actions = {}, {}
    with TemporaryDirectory(prefix='v3-first-update-') as tmp, torch.no_grad():
        for sample in blocks.values():
            models[sample] = {}
            for objective in dirs:
                dest = Path(tmp)/(sample+'-'+objective)
                with torch.enable_grad():
                    stats = update(dirs[sample]/'train00', ref/'initial', nominal, dest,
                                   seed=72100+OFFSET, objective=objective)
                path = dest/'actor.npz'
                actor = load_policy(path, digest(nominal))
                mu = actor(ref_batch['observation'])[0].tanh()[ref_batch['active']]
                actions[(sample, objective)] = mu.numpy()
                models[sample][objective] = dict(actor=digest(path), next_rho=stats['next_rho'],
                                                 kl=stats['trace'][-1]['kl'])
            check(models[sample]['adaptive']['actor'] == models[sample]['fixed']['actor'],
                  'Time price must be identical within the first update')
    for name, path in dirs.items():
        sample = runs[name]['source']
        check(digest(path/'ppo01/actor.npz') == models[sample][name]['actor'],
              'Crossed first update failed to reproduce '+name)
    for (sample, obj), means in actions.items():
        row = models[sample][obj]
        row['objective_delta'] = differences(means, actions[sample, 'adaptive'])
        row['data_delta'] = differences(means, actions['adaptive', obj])
    result = dict(protocol=digest(ref/'train00/protocol.json'), fixed_states='value/adaptive/train00',
                  units=['mm/s', 'mrad/s', 'mm', 'mm'], trials=runs, crossed=models)
    out.mkdir(parents=True, exist_ok=False)
    write(out/'summary.json', result)
    return result


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    for key in ('root', 'nominal', 'out'):
        p.add_argument(key, type=Path)
    args = p.parse_args()
    report(args.root, args.nominal, args.out)
