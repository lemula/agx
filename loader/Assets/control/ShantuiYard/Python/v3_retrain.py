"""Reproduce CPU PPO weights and optimizer state from recorded on-policy rolls.

Never use the saved post-update optimizer as input to the next step. Rebuild
it from the corresponding stage start and compare all tensors after each
update. This is a numerical reproducibility check, not fresh simulation.
"""
import argparse
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import torch

from v3_collect import write
from v3_rl import check, fingerprint, update


STAGES = {'warm': ('', 5, 0), 'transfer': ('transfer', 3, 4000),
          'adaptive': ('adaptive', 6, 8000), 'reserve': ('reserve', 3, 12000),
          'repeat1': ('replicates/repeat1', 2, 16000), 'repeat2': ('replicates/repeat2', 2, 22000),
          'approach': ('approach', 2, 34000)}


def compare(x, y, field='state'):
    """Use exact comparison on the reference host, including Adam moments."""
    check(type(x) is type(y), 'State type changed at '+field)
    if isinstance(x, torch.Tensor):
        check(x.dtype == y.dtype and torch.equal(x, y), 'Tensor mismatch at '+field)
        return x.numel()
    if isinstance(x, dict):
        check(x.keys() == y.keys(), 'State keys changed at '+field)
        return sum(compare(v, y[k], field+'.'+str(k)) for k, v in x.items())
    if isinstance(x, (list, tuple)):
        check(len(x) == len(y), 'State size changed at '+field)
        return sum(compare(a, b, field+'.'+str(i)) for i, (a, b) in enumerate(zip(x, y)))
    check(x == y, 'State changed at '+field)
    return 0


def stage(root, nominal, name, *, definition=None, objective='adaptive'):
    prefix, n, offset = STAGES[name] if definition is None else definition
    original = root/prefix
    previous = original/'initial'
    check(not (previous/'trainer.pt').exists(), 'Need fresh optimizer state')
    results = []
    with TemporaryDirectory(prefix='v3-ppo-replay-') as tmp:
        for i in range(n):
            model = f'ppo{i+1:02}'
            dest = Path(tmp)/model
            ref = original/model
            original_update = json.loads((ref/'update.json').read_text())
            seed = 72100+offset+i
            check(seed == original_update['seed'] and original_update['source_sha256'] ==
                  fingerprint(previous/'actor.npz'), 'Broken update chain')
            check(original_update.get('objective', 'adaptive') == objective, 'Wrong training objective')
            log = update(original/f'train{i:02}', previous, nominal, dest, seed=seed, objective=objective)
            actor = fingerprint(dest/'actor.npz')
            check(actor == original_update['model_sha256'] == fingerprint(ref/'actor.npz'),
                  f'Actor checkpoint differs after {name}/{model}')
            def state(path):
                return torch.load(path/'trainer.pt', weights_only=True, map_location='cpu')
            elements = compare(state(ref), state(dest))
            for key in ('trace', 'seed', 'train_steps', 'rho', 'next_rho', 'ratio', 'epochs',
                        'lr', 'gain_lr', 'entropy', 'lam', 'clip'):
                check(log[key] == original_update[key], f'{name}/{model} changed {key}')
            results.append(dict(actor=actor, trainer_elements=elements, decisions=log['train_steps']))
            previous = dest
    return results


def verify(root, nominal, stages):
    check(len(set(stages)) == len(stages), 'Duplicate stage')
    return {label: stage(root, nominal, label) for label in stages}


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    for arg in ('root', 'nominal', 'output'):
        parser.add_argument(arg, type=Path)
    parser.add_argument('--stages', nargs='+', choices=tuple(STAGES), default=tuple(STAGES))
    args = parser.parse_args()
    check(not args.output.exists(), 'Choose a fresh output file')
    write(args.output, verify(args.root, args.nominal, args.stages))
