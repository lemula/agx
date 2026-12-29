"""Matched, exploratory ablation of the six numerical residual inputs.

Run with --train in a new experiment directory, or omit it to rescore existing
paired models. Retain all six validity flags, the actuator history and raw forces.
Never use the resulting scores for checkpoint choice or for a closed-loop claim.
"""
import argparse
import csv
from pathlib import Path

import numpy as np
import torch

from v3_bc import ACTION_SCALE, ID, SPLITS, STEP, check, fingerprint, load_torch, names, read_buckets, train
from v3_dataset import write_json
from v3_validate import read


SEEDS = (1429, 1430, 1431, 1432, 1433)
CHECKS = {'held_out': SPLITS['held_out'], 'additional': (15, 16)}


def protocol():
    return dict(seeds=list(SEEDS), mask=list(range(138, 144)), keep=list(range(144, 150)), epochs=64,
                batch=4, train_pairs=list(SPLITS['fit']), check_pairs=list(CHECKS['held_out']),
                extra_pairs=list(CHECKS['additional']), strata=['all', 'contact'],
                metric='mean across four channel RMSEs divided by their 50 ms slew budget',
                scope='Exploratory paired intervention on supervised open-loop prediction only; the physical policy never acts.')


def train_pairs(root, destination):
    destination.mkdir(parents=True, exist_ok=False)
    spec = protocol()
    write_json(destination/'protocol.json', spec)
    for seed in SEEDS:
        for mode in ('all', 'drop'):
            train(root, destination/f'{seed}_{mode}', spec['epochs'], seed, spec['batch'],
                  remove_residual=mode == 'drop')


def evaluate(x, y, m, output, contact):
    use = m & ((x[:, ID['contact']] > .5) if contact else np.ones(len(m), bool))[:, None]
    check(use.any(0).all(), 'No labels in a channel of this stratum')
    errors = (output-y).astype(float)
    rms = np.sqrt(((errors*use)**2).sum(0)/use.sum(0))
    return dict(score=float(np.mean(rms/STEP)), rmse=(rms*ACTION_SCALE).tolist(),
                windows=int(use.any(1).sum()))


def summary(rows):
    out = {}
    for part in CHECKS:
        out[part] = {}
        for group in ('all', 'contact'):
            entries = [r for r in rows if r['partition'] == part and r['group'] == group]
            delta = np.array([r['drop_minus_all'] for r in entries])
            out[part][group] = dict(
                all_mean=float(np.mean([r['all'] for r in entries])),
                drop_mean=float(np.mean([r['drop'] for r in entries])),
                delta_mean=float(delta.mean()), better_seeds=int((delta > 0.).sum()),
                delta_range=[float(delta.min()), float(delta.max())],
                mean_physical_rmse={k: np.mean([r[k+'_rmse'] for r in entries], axis=0).tolist()
                                    for k in ('all', 'drop')},
                deltas_by_seed=delta.tolist())
    return out


@torch.inference_mode()
def audit(root, destination):
    spec = protocol()
    check(read(destination/'protocol.json') == spec, 'Changed ablation design')
    digest = fingerprint(root/'nominal.json')
    original = read(root/'bc/protocol.json')
    datasets, eval_hashes = {}, {}
    for part, pairs in CHECKS.items():
        folder = root/'verification' if part == 'additional' else root
        for name in names(pairs):
            key = name+'.policy.npz'
            measured = fingerprint(folder/key)
            check(measured == read(folder/f'{name}.quality.json')['hashes'][key], 'Changed evaluation input')
            eval_hashes[name] = measured
        items = read_buckets(folder, names(pairs))
        check(len(items) == 2*len(pairs), 'Expected single-bucket paired trials')
        datasets[part] = [torch.cat([getattr(b, k) for b in items]).numpy() for k in ('x', 'y', 'mask')]
        datasets[part].append(items)
    rows = []
    hashes = {}
    for seed in SEEDS:
        models = {}
        for mode in ('all', 'drop'):
            path = destination/f'{seed}_{mode}'
            plan = read(path/'protocol.json')
            expected = dict(original, seed=seed)
            if mode == 'drop':
                expected['zeroed_columns'] = spec['mask']
            check(plan == expected, 'Unmatched budgets, seed or input hashes')
            frozen = path/'actor.npz'
            hashes[path.name] = fingerprint(frozen)
            check(read(path/'metrics.json')['model_sha256'] == hashes[path.name], 'Changed weights')
            model = models[mode] = load_torch(frozen, digest)
            if mode == 'drop':
                check(torch.count_nonzero(model.enc[2][0].weight[:, 16:22]).item() == 0,
                      'Residual columns must be identically zero')
        for part, (x, y, mask, items) in datasets.items():
            outputs = {k: torch.cat([model(b.x[None])[0] for b in items]).numpy()
                       for k, model in models.items()}
            for group in spec['strata']:
                runs = {k: evaluate(x, y, mask, value, group == 'contact') for k, value in outputs.items()}
                a, b = runs['all'], runs['drop']
                rows.append(dict(seed=seed, partition=part, group=group, windows=a['windows'],
                                 all=a['score'], drop=b['score'], drop_minus_all=b['score']-a['score'],
                                 all_rmse=a['rmse'], drop_rmse=b['rmse']))
    result = dict(metric=spec['metric'], positive_favors_residual=True,
                  matches_reference=hashes['1429_all'] == fingerprint(root/'bc/actor.npz'),
                  seeds=list(SEEDS), models=hashes, evaluation_sha256=eval_hashes, summary=summary(rows))
    write_json(destination/'summary.json', result)
    with (destination/'comparison.csv').open('w', newline='', encoding='utf-8') as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    return result


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('root', type=Path)
    parser.add_argument('--directory', type=Path)
    parser.add_argument('--train', action='store_true')
    args = parser.parse_args()
    folder = args.directory or args.root/'ablation'
    torch.set_num_threads(1)
    if args.train:
        train_pairs(args.root, folder)
    print(audit(args.root, folder)['summary'])
