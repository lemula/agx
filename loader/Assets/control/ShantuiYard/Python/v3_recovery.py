"""Offline correction at recorded deviations. No correction labels at inference.

The LPV tracker and implementation of the five static-state calls are required
only to regenerate labels. Stored labels let CPU PyTorch rerun the fit alone.
"""
import argparse
from pathlib import Path

import numpy as np
import torch
from torch import nn

from v3_bc import (Bucket, SPLITS, check, evaluate, export, fingerprint, load_torch,
                   names, read_buckets, train_loss, write_json)
from v3_short_check import ACTION_SCALE, CASES, inspect_leg, load_short, training_pair
from v3_short_fit import AUX, batch, perturb


DEVIATIONS = [f'{p}{k}' for p in ('b', 'r') for k in range(1, 7)]


def label_leg(root, name):
    from shantui_lpv import Tracker
    from shantui_planning import Leg
    from shantui_scoop import CARRY, move
    check(name in DEVIATIONS, 'Only first-round short-leg deviations can be used')
    rows, (_, sent, _, stages, _, _), shadow = load_short(root, name)
    start = int(np.flatnonzero(stages == 'ToBay')[0])
    path = rows[start]['path_pre']
    geom = path['geometry']
    tracker = Tracker()
    tracker.start(Leg(np.array(geom['arc']), np.array(geom['poses']), path['forward'], path['speed_limit']))
    n = len(sent)//5
    y, mask = np.zeros((n, 4), np.float32), np.zeros((n, 4), bool)
    for k in range(start, n*5, 5):
        m = rows[k]['obs']
        pose = tuple(m[key] for key in ('x', 'y', 'yaw', 'gamma'))
        last = sent[k-1]
        # Seed a fresh solve from the last accepted command at every visit.
        # The leg projection is causal. Only the current pose is used during
        # the five-step approximation; never read the future plant response.
        tracker._hold = 0
        tracker._rest.reset()
        tracker.applied_v, tracker.applied_rate, lift, curl = last
        for _ in range(5):
            v, w, _ = tracker.step(pose, m['speed'])
            lift = move(float(np.clip(lift, m['lift']-.009, m['lift']+.009)), CARRY[0], .084)
            curl = move(float(np.clip(curl, m['curl']-.014, m['curl']+.014)), CARRY[1], .115)
        if v*CASES[name][0] < 0:
            v = 0.
        y[k//5] = [v, w, lift-last[2], curl-last[3]]/ACTION_SCALE
        mask[k//5] = True
    check(np.max(abs(y)) <= 1.00001 and np.isfinite(y).all() and start == 115
          and np.array_equal(shadow['tick'][:n], np.arange(n)*5), 'Invalid relabel')
    return y.clip(-1., 1.), mask


def labels(root):
    destination = root/'short/labels'
    destination.mkdir(exist_ok=False)
    for name in DEVIATIONS:
        inspect_leg(root, name)
        y, mask = label_leg(root, name)
        with (destination/f'{name}.npz').open('xb') as f:
            np.savez_compressed(f, target=y, mask=mask)


def relabeled(root, name):
    check(name in DEVIATIONS, 'Nontraining leg')
    with np.load(root/f'short/labels/{name}.npz', allow_pickle=False) as data:
        y, mask = data['target'], data['mask']
    with np.load(root/f'short/{name}.shadow.npz', allow_pickle=False) as data:
        x = data['observation'][:len(y)]
    check(x.shape == (len(y), 160) and y.shape == mask.shape == (len(x), 4) and
          mask.dtype == np.bool_ and not mask[:23].any() and mask[23:].all()
          and np.isfinite(y).all() and np.max(abs(y)) <= 1., 'Bad correction data')
    return Bucket(name, *map(torch.from_numpy, (x, y, mask)))


def train(root, dest):
    dest.mkdir(exist_ok=False)
    epochs, seed = 32, 4211
    torch.manual_seed(seed)
    torch.use_deterministic_algorithms(True)
    rng = np.random.default_rng(seed)
    digest = fingerprint(root/'nominal.json')
    parent = root/'short/refit/actor.npz'
    model = load_torch(parent, digest)
    full = read_buckets(root, names(SPLITS['fit']))
    clean = batch([Bucket(k, *map(torch.from_numpy, training_pair(root, k))) for k in AUX])
    correction = batch([relabeled(root, k) for k in DEVIATIONS])
    hashes = {str(p.relative_to(root)): fingerprint(p)
              for p in [root/'short/refit/protocol.json',
                        *[root/f'short/{k}.{s}' for k in DEVIATIONS
                          for s in ('obs.jsonl', 'exec.csv', 'shadow.npz')],
                        *[root/f'short/labels/{k}.npz' for k in DEVIATIONS]]}
    write_json(dest/'protocol.json', dict(seed=seed, epochs=epochs, torch=str(torch.__version__),
               parent=fingerprint(parent), nominal=digest, train=names(SPLITS['fit']), auxiliary=AUX,
               corrections=DEVIATIONS, hashes=hashes,
               scope='Post-failure relabeling; same-scene s1..s6 is development only. Fresh h1..h6 frozen.'))
    optim = torch.optim.AdamW(model.parameters(), lr=.00032, weight_decay=.0001)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(optim, epochs, eta_min=.000025)
    losses = []
    model.train()
    for _ in range(epochs):
        rolling = []
        for inds in np.array_split(rng.permutation(len(full)), 4):
            optim.zero_grad(set_to_none=True)
            fullsample = batch([full[j] for j in inds])
            terms = [train_loss(model(x), y, mask, x, model.step)
                     for x, y, mask in (fullsample, clean, perturb(*clean), correction)]
            loss = sum(w*z for w, z in zip((1., .32, .08, .24), terms))
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1., error_if_nonfinite=True)
            optim.step()
            rolling.append([z.item() for z in terms])
        sched.step()
        losses.append(np.mean(rolling, axis=0).tolist())
    export(model.eval(), dest/'actor.npz', digest)
    model = load_torch(dest/'actor.npz', digest)
    metrics = {k: evaluate(model, read_buckets(root, names(pairs)))[0] for k, pairs in SPLITS.items()}
    write_json(dest/'metrics.json', dict(model_sha256=fingerprint(dest/'actor.npz'),
               correction_windows=int(correction[2].all(-1).sum()), losses=losses, metrics=metrics))
    print(metrics['held_out']['gru'])


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('root', type=Path)
    parser.add_argument('--output', type=Path)
    parser.add_argument('--labels', action='store_true', help='regenerate labels using the original LPV')
    args = parser.parse_args()
    torch.set_num_threads(1)
    if args.labels:
        labels(args.root)
    train(args.root, args.output or args.root/'short/recovery')
