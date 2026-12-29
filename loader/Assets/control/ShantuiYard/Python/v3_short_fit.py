"""Exploratory refit with auxiliary empty legs and local setpoint perturbations.

The original BC weights, 20 demonstrations and evaluation distances are kept
separate. Perturbed features are loss regularizers, never simulation records.
"""
import argparse
from pathlib import Path

import numpy as np
import torch
from torch import nn

from v3_bc import (Bucket, SPLITS, check, evaluate, export, fingerprint, load_torch,
                   names, read_buckets, train_loss, write_json)
from v3_short_check import CASES, training_pair


AUX = sorted(name for name in CASES if name.startswith('a'))


def batch(items):
    return tuple(nn.utils.rnn.pad_sequence([getattr(b, k) for b in items], batch_first=True)
                 for k in ('x', 'y', 'mask'))


def perturb(x, y, mask):
    """Local negative feedback prior around constant, straight carry motion only."""
    x, y = x.clone(), y.clone()
    active = mask.all(-1)
    n, width = x.shape[:2]
    # Perturbations include a shared setpoint offset and a 10 ms slope.
    def noise(scale):
        per = torch.rand((n, 1, len(scale)))*2.-1.
        rnd = torch.rand((n, width, len(scale)))*2.-1.
        return (.65*per+.35*rnd)*torch.tensor(scale)*active[..., None]
    offset = noise([.045, .035, .007, .009])
    slope = noise([.004, .003, .00022, .00026])
    cap = torch.tensor([2., .3, .52, .15])
    for i in range(3):
        x[..., 122+5*i:126+5*i] += (offset-i*slope)/cap
    x[..., 76:78] += offset[..., :1]/1.5
    x[..., 79] += offset[..., 1]/.3
    x[..., 82:84] += offset[..., 2:]/torch.tensor([.45, .15])
    x[..., 84:86] += slope[..., 2:]/torch.tensor([.001, .0015])
    # Recompute the measured stroke interval error after perturbation.
    err = torch.tensor([.070, .095])-x[..., 82:84]*torch.tensor([.45, .15])
    target = (err-err.clamp(-.002, .002))/torch.tensor([.45, .25])
    x[..., 72:74] = torch.where(active[..., None], target, x[..., 72:74])
    # Encourage return towards the held empty posture, never feed teacher
    # targets or perturbation identifiers to the policy.
    y[..., 2:] -= .16*offset[..., 2:]/torch.tensor([.0042, .00575])
    # Empirical residual and previous guard flags can change after a correction.
    x[..., 138:144] = (x[..., 138:144]+noise([1., 2., 1., 1., .3, .3])*x[..., 144:150]).clamp(-5., 5.)
    x[..., 137] = torch.where(active, (torch.rand((n, width)) < .08).float(), x[..., 137])
    return x, y.clamp(-1., 1.), mask


def train(root, dest):
    dest.mkdir(exist_ok=False)
    seed, epochs = 1741, 24
    torch.manual_seed(seed)
    torch.use_deterministic_algorithms(True)
    rng = np.random.default_rng(seed)
    digest = fingerprint(root/'nominal.json')
    parent = root/'bc/actor.npz'
    model = load_torch(parent, digest)
    full = read_buckets(root, names(SPLITS['fit']))
    legs = [Bucket(k, *map(torch.from_numpy, training_pair(root, k))) for k in AUX]
    record = dict(seed=seed, epochs=epochs, torch=str(torch.__version__), parent=fingerprint(parent),
                  nominal=digest, train=names(SPLITS['fit']), auxiliary=AUX,
                  hashes={str(p.relative_to(root)): fingerprint(p)
                          for p in [*[root/f'{n}.policy.npz' for n in names(SPLITS['fit'])],
                                    *[root/f'short/{n}.{s}' for n in AUX
                                      for s in ('obs.jsonl', 'exec.csv', 'shadow.npz')]]},
                  scope='Engineering pilot only. The intervention was designed after inspecting 0.8 m failures.')
    write_json(dest/'protocol.json', record)
    optim = torch.optim.AdamW(model.parameters(), lr=.00027, weight_decay=.0001)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(optim, epochs, eta_min=.000025)
    losses = []
    model.train()
    short = batch(legs)
    for _ in range(epochs):
        losslog = []
        for inds in np.array_split(rng.permutation(len(full)), 4):
            optim.zero_grad(set_to_none=True)
            x, y, mask = batch([full[j] for j in inds])
            loss = train_loss(model(x), y, mask, x, model.step)
            x, y, mask = short
            clean = train_loss(model(x), y, mask, x, model.step)
            x, y, mask = perturb(*short)
            perturbed = train_loss(model(x), y, mask, x, model.step)
            total = loss+.30*clean+.10*perturbed
            total.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1., error_if_nonfinite=True)
            optim.step()
            losslog.append([loss.item(), clean.item(), perturbed.item()])
        losses.append(np.mean(losslog, axis=0).tolist())
        sched.step()
    export(model.eval(), dest/'actor.npz', digest)
    model = load_torch(dest/'actor.npz', digest)
    metrics = {k: evaluate(model, read_buckets(root, names(pairs)))[0]
               for k, pairs in SPLITS.items()}
    check(len(legs) == 8, 'Expected all short training legs')
    write_json(dest/'metrics.json', dict(model_sha256=fingerprint(dest/'actor.npz'),
               auxiliary_windows=sum(int(b.mask.all(1).sum()) for b in legs),
               losses=losses, metrics=metrics))
    print(metrics['held_out']['gru'])


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('root', type=Path)
    parser.add_argument('--output', type=Path)
    args = parser.parse_args()
    torch.set_num_threads(1)
    train(args.root, args.output or args.root/'short/refit')
