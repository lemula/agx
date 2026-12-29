"""Optional V3 A2 feasibility run. Single actor, four proposals, no actuator interface.

Requires PyTorch only for offline training and parity checks. Use whole paired
templates and full-bucket BPTT, including invalid-label transitions as context.
"""
import argparse
from dataclasses import dataclass
import json
from pathlib import Path
import sys
import time

import numpy as np
import torch
from torch import nn

from v3_dataset import ACTION_SCALE, ID, check, fingerprint, schema, write_json

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/'ROS2/src/shantui_yard'))
from shantui_yard.v3_bc_actor import (Actor, DELTA_SCALE, FORMAT, PARTS, SCHEMA_HASH, STEP, WIDTH)
sys.path.pop(0)


SPLITS = {'fit': (1, 2, 3, 4, 9, 10), 'development': (5, 6), 'held_out': (7, 8)}


def names(pairs):
    return [f'p{pair:02}{suffix}' for pair in pairs for suffix in ('a', 'b')]


@dataclass
class Bucket:
    name: str
    x: torch.Tensor
    y: torch.Tensor
    mask: torch.Tensor


def read_buckets(folder, ids):
    buckets = []
    for name in ids:
        with np.load(folder/(name+'.policy.npz'), allow_pickle=False) as data:
            x, y, m = data['observation'], data['target'], data['mask']
            n = len(x)
            check(x.shape == (n, 160) and x.dtype == np.float32 and np.isfinite(x).all()
                  and np.max(abs(x)) <= 5. and y.shape == m.shape == (n, 4)
                  and np.isfinite(y).all() and np.max(abs(y)) <= 1.0001 and m.dtype == np.bool_
                  and np.array_equal(data['tick'], np.arange(n)*5), 'Invalid policy file')
            resets = data['reset']
            check(resets.shape == (n,) and resets.dtype == np.bool_ and resets[0], 'Invalid reset mask')
            # No input from next_observation, truth, phase, or a future command.
            points = np.r_[np.flatnonzero(resets), n]
            for start, end in zip(points, points[1:]):
                buckets.append(Bucket(name, *[torch.from_numpy(a[start:end]) for a in (x, y, m)]))
    return buckets


class Policy(nn.Module):
    def __init__(self):
        super().__init__()
        self.enc = nn.ModuleList(nn.Sequential(nn.Linear(dim, 64), nn.SiLU(), nn.LayerNorm(64))
                                 for dim in PARTS)
        self.gru = nn.GRU(WIDTH, WIDTH, batch_first=True)
        self.head = nn.Sequential(nn.Linear(WIDTH+16, 128), nn.SiLU(), nn.Linear(128, 128),
                                  nn.SiLU(), nn.Linear(128, 4))
        self.register_buffer('step', torch.from_numpy(STEP.copy()), persistent=False)
        self.register_buffer('delta', torch.from_numpy(DELTA_SCALE.copy()), persistent=False)

    def forward(self, x):
        encoded = torch.cat([enc(part) for enc, part in zip(self.enc, torch.split(x, PARTS, -1))], -1)
        h, _ = self.gru(encoded)
        lag = ((x[..., 122:126]-x[..., 127:131])*self.delta).clamp(-1., 1.)
        lag = lag*x[..., 126:127]*x[..., 131:132]
        logits = self.head(torch.cat((h, x[..., 64:76], lag), -1))*self.step
        prev = (x[..., 122:124]*x[..., 126:127]).clamp(-.99999, .99999)
        return torch.tanh(torch.cat((logits[..., :2]+torch.atanh(prev), logits[..., 2:]), -1))


def train_loss(pred, y, mask, x, step):
    # Normalize errors by the per-window change budget. Increase support for
    # actuation onset, contact, and rest without looking up privileged phases.
    hold = torch.cat([x[..., 122:124]*x[..., 126:127], torch.zeros_like(y[..., 2:])], -1)
    changing = ((y-hold)/step).abs() > .08
    focus = (x[..., ID['contact']] > .5) | (x[..., ID['path_valid']] < .5)
    weight = mask*(1.+2.*changing.float()+focus[..., None].float())
    loss = nn.functional.smooth_l1_loss((pred-y)/step, torch.zeros_like(pred), beta=.15, reduction='none')
    return ((loss*weight).sum((0, 1))/weight.sum((0, 1)).clamp_min(1.)).mean()


def baselines(x):
    hold = np.zeros((len(x), 4), dtype=np.float32)
    hold[:, :2] = x[:, 122:124]*x[:, 126:127]
    lag = np.clip((x[:, 122:126]-x[:, 127:131])*DELTA_SCALE, -1., 1.)
    slope = np.clip(hold+lag*x[:, 126:127]*x[:, 131:132]*STEP, -1., 1.)
    return dict(hold=hold, extrapolate=slope)


def score(x, y, mask, action):
    check(action.shape == y.shape and np.isfinite(action).all() and abs(action).max() <= 1.0001,
          'Unusable behavior prediction')
    err = (action-y)*ACTION_SCALE
    rmse = np.sqrt(((err*mask)**2).sum(0)/np.maximum(1, mask.sum(0)))
    mae = abs(err*mask).sum(0)/np.maximum(1, mask.sum(0))
    moving = mask[:, 0] & (abs(y[:, 0]*ACTION_SCALE[0]) > .06)
    reverse = moving & (y[:, 0] < 0.)
    wrong = (action[:, 0]*y[:, 0]) <= 0.
    stopped = mask[:, 0] & (abs(y[:, 0]*ACTION_SCALE[0]) < .005)
    creep = (abs(action[:, 0]*ACTION_SCALE[0]) > .04)
    deviation = abs(action-baselines(x)['hold'])
    over = ((deviation > STEP+1e-5) & mask).sum(0)
    return dict(rmse=rmse.tolist(), mae=mae.tolist(), wrong_sign=int((wrong & moving).sum()),
                moving=int(moving.sum()), wrong_reverse=int((wrong & reverse).sum()), reverse=int(reverse.sum()),
                creep=int((stopped & creep).sum()), stopped=int(stopped.sum()), over_slew=over.tolist(),
                mask_count=mask.sum(0).tolist())


@torch.inference_mode()
def evaluate(model, buckets):
    model.eval()
    preds = [model(b.x.unsqueeze(0))[0].numpy() for b in buckets]
    x, y, m = [torch.cat([getattr(b, k) for b in buckets]).numpy() for k in ('x', 'y', 'mask')]
    pred = np.vstack(preds)
    focus = (x[:, ID['contact']] > .5)
    scores = {k: score(x, y, m, a) for k, a in dict(baselines(x), gru=pred).items()}
    scores.update(windows=len(x), loads=len(buckets), contact_windows=int(focus.sum()),
                  gru_contact=score(x[focus], y[focus], m[focus], pred[focus]))
    return scores, preds


def export(model, path, digest):
    with path.open('xb') as stream:
        np.savez_compressed(stream, format=FORMAT, schema=SCHEMA_HASH, nominal_sha256=digest,
                            **{k: v.detach().cpu().numpy() for k, v in model.state_dict().items()})


def load_torch(path, digest):
    actor = Actor(path, digest)
    model = Policy()
    model.load_state_dict({k: torch.from_numpy(v.copy()) for k, v in actor.params.items()})
    return model.eval()


def train(folder, out, epochs, seed, batch, *, remove_residual=False):
    check(batch >= 1 and epochs >= 1, 'Positive batch and epoch count required')
    design = json.loads((folder/'schema.json').read_text())
    check(design == json.loads(json.dumps(dict(schema(), action_scale=ACTION_SCALE.tolist()))),
          'Wrong observation or label definition')
    digest = fingerprint(folder/'nominal.json')
    check(digest == json.loads((folder/'pilot.json').read_text())['nominal_sha256'], 'Changed nominal model')
    check(sorted(sum(SPLITS.values(), ())) == list(range(1, 11)), 'Invalid paired split')
    out.mkdir(parents=True, exist_ok=False)
    torch.manual_seed(seed)
    torch.use_deterministic_algorithms(True)
    rng = np.random.default_rng(seed)
    ids = {k: names(p) for k, p in SPLITS.items()}
    hashes = {n: fingerprint(folder/(n+'.policy.npz')) for group in ids.values() for n in group}
    plan = dict(architecture=FORMAT, schema=SCHEMA_HASH, nominal_sha256=digest,
                torch=str(torch.__version__), seed=seed, epochs=epochs, batch=batch, splits=ids,
                sha256=hashes, inference='offline only', units=['m/s', 'rad/s', 'm/50ms', 'm/50ms'])
    if remove_residual:
        plan['zeroed_columns'] = list(range(138, 144))
    write_json(out/'protocol.json', plan)
    data = read_buckets(folder, ids['fit'])
    model = Policy()
    if remove_residual:
        # Retain the six quality flags, raw forces and sensor histories.
        # Exactly zero columns ensure that a saved model evaluated on the
        # ordinary 160-vector also cannot use residual values.
        with torch.no_grad():
            model.enc[2][0].weight[:, 16:22].zero_()
    optimizer = torch.optim.AdamW(model.parameters(), lr=.002, weight_decay=1.e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, epochs, eta_min=.00012)
    losses = []
    # Unidirectional GRU. Pad only on the right and zero the corresponding loss.
    # Each pass recomputes a whole bucket, without artificial truncation/reset.
    for epoch in range(epochs):
        start, total = time.perf_counter(), []
        model.train()
        order = rng.permutation(len(data))
        for i in range(0, len(order), batch):
            items = [data[j] for j in order[i:i+batch]]
            x, y, mask = (nn.utils.rnn.pad_sequence([getattr(b, k) for b in items], batch_first=True)
                          for k in ('x', 'y', 'mask'))
            if remove_residual:
                x[..., 138:144] = 0.
            optimizer.zero_grad(set_to_none=True)
            loss = train_loss(model(x), y, mask, x, model.step)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1., error_if_nonfinite=True)
            optimizer.step()
            total.append(loss.item())
        scheduler.step()
        losses.append(float(np.mean(total)))
        print(f'epoch={epoch+1} loss={losses[-1]:.7f} seconds={time.perf_counter()-start:.2f}', flush=True)
    # Fixed budget. The two diagnostic splits never choose a checkpoint.
    if remove_residual:
        check(torch.count_nonzero(model.enc[2][0].weight[:, 16:22]).item() == 0, 'Residual control leaked')
    export(model.eval(), out/'actor.npz', digest)
    frozen = load_torch(out/'actor.npz', digest)
    report = dict(model_sha256=fingerprint(out/'actor.npz'), losses=losses,
                  parameters=sum(a.numel() for a in model.parameters()), metrics={})
    for split, trials in ids.items():
        buckets = data if split == 'fit' else read_buckets(folder, trials)
        results, _ = evaluate(frozen, buckets)
        report['metrics'][split] = results
        print(split, results['gru'], flush=True)
    write_json(out/'metrics.json', report)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('folder', type=Path)
    parser.add_argument('output', type=Path)
    parser.add_argument('--epochs', type=int, default=64)
    parser.add_argument('--batch', type=int, default=4)
    parser.add_argument('--seed', type=int, default=1429)
    parser.add_argument('--threads', type=int, default=1)
    parser.add_argument('--remove-residual', action='store_true',
                        help='matched ablation of residual values only, leaving quality flags intact')
    args = parser.parse_args()
    torch.set_num_threads(args.threads)
    train(args.folder, args.output, args.epochs, args.seed, args.batch, remove_residual=args.remove_residual)
