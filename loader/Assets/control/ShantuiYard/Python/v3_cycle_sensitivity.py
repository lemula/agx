"""Read-only sensitivity of the four means to weights, residuals and GRU state.

Each contrast fixes a recorded observation and acknowledgement sequence. These
off-policy evaluations yield no trajectory, delivery or safety conclusion.
"""
import argparse
import json
from pathlib import Path

import numpy as np
import torch

from v3_cycle_archive import open_prefix
from v3_cycle_design import SEEDS, artifact
from v3_cycle_replay import file
from v3_cycle_run import digest
from v3_cycle_testbench import grid
from v3_cycle_torch import load_actor
from v3_cycle_train import record_once
from v3_dataset import check
from shantui_yard.v3_observation import GROUPS
from shantui_yard.v3_short import SCALE


def mask_residual(x):
    result = x.clone()
    a, b = GROUPS['residual']
    result[..., a:b] = 0.  # six errors and their six availability flags
    return result


@torch.no_grad()
def means(model, x, rise):
    mu, _, _, goal = model(x, rise)
    out = torch.tanh(mu)[0].double().numpy()*SCALE
    return out, goal[0].numpy()


def cleared(model, x, rise, reference):
    """Clear GRU once before the first valid weighed observation, keep inputs.

    At this point contact has ended and the goal filter is reset in the real
    controller. A split sequence therefore changes only the recurrent state.
    """
    valid = torch.nonzero(x[0, :, 119] == 1.).flatten()
    if not valid.numel():
        return None
    k = int(valid[0])
    check(k > 0 and not x[0, k, 120], 'Weigh reset overlaps active goal filter')
    tail, _ = means(model, x[:, k:], rise[:, k:])
    return k, np.concatenate([reference[:k], tail])


def measure(diff, goal, mask, touch):
    """SI mean absolute deviations on this trajectory. Empty bands stay missing."""
    n = int(mask.sum())
    active = mask & touch
    axes = abs(diff[mask])
    return dict(decisions=n, active=int(active.sum()),
                mean_abs=axes.mean(0).tolist() if n else None,
                max_abs=axes.max(0).tolist() if n else None,
                goal_abs_m=float(abs(goal[active]).mean()) if active.any() else None)


def probe(prefix, report, current, frozen, source_sha):
    n = report['decisions']
    with np.load(file(prefix, 'shadow.npz'), allow_pickle=False) as z:
        check(int(z['sample']) == -1 and str(z['actor_sha256']) == report['actor'] == source_sha
              and np.array_equal(z['tick'][:n], 5*np.arange(n)) and sum(z['reset']) == 1
              and z['reset'][0], 'Wrong deterministic history')
        x = torch.from_numpy(z['observation'][:n]).float()[None, ...]
        rise = torch.from_numpy(z['rise'][:n]).float()[None, ...]
        recorded = z['action'][:n]
        goals = z['goals'][:n, 1]
    with file(prefix, 'obs.jsonl').open() as stream:
        stages = np.asarray([json.loads(line)['stage_pre'] for k, line in enumerate(stream)
                             if k % 5 == 0 and k < report['ticks']])
    with torch.no_grad():
        reference, g = means(current, x, rise)
        initial, init_goal = means(frozen, x, rise)
        ablated, no_goal = means(current, mask_residual(x), rise)
        zero = cleared(current, x, rise, reference)
    parity = float(abs(reference/SCALE-recorded).max())
    check(len(stages) == n and parity < 3.e-5 and abs(g-goals).max() < 2.e-6,
          'Mean-action replay mismatch')
    touch = x[0, :, 120].bool().numpy()
    windows = dict(all=np.ones(n, bool), contact=touch, haul=np.isin(stages, ['ExitBay', 'EnterDock']),
                   tip=stages == 'Tip', home=stages == 'ReturnPark')
    pairs = {'ppo':(reference-initial, g-init_goal), 'residual':(reference-ablated, g-no_goal)}
    if zero:
        k, arm = zero
        windows['weigh_first_s'] = (np.arange(n) >= k) & (np.arange(n) < k+20)
        pairs['memory'] = (reference-arm, np.zeros_like(g))
    return dict(mean_replay_max=parity, reset_tick=zero[0]*5 if zero else None,
                details={key:{name:measure(dx, dg, mask, touch)
                              for name, mask in windows.items()
                              if key != 'memory' or name in ('weigh_first_s', 'haul', 'tip', 'home')}
                         for key, (dx, dg) in pairs.items()})


def diagnostics(book, panel, nominal, out):
    torch.set_num_threads(1)
    rows, plan = grid(book, panel, nominal)
    frozen = load_actor(artifact(book, 'frozen'), digest(nominal)).eval()
    out.mkdir(exist_ok=True, parents=True)
    for s in SEEDS:
        label = 'adaptive'+str(s)
        actor = artifact(book, label)
        current = load_actor(actor, digest(nominal)).eval()
        records = {}
        for name in plan['planned']:
            with open_prefix(panel/name[:2]/label, name) as prefix:
                records[name] = probe(prefix, rows[label][name], current, frozen, digest(actor))
        result = dict(label=label, seal=digest(panel/'sealed.json'), actor=digest(actor),
                      units=['m/s', 'rad/s', 'm per 50 ms', 'm per 50 ms'],
                      interpretation='Same recorded histories. No physical counterfactual outcomes.',
                      data=records)
        record_once(out/(label+'.json'), result)
        print('History', label, len(records), flush=True)


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    for name in ('book', 'panel', 'nominal', 'out'):
        cli.add_argument(name, type=Path)
    args = cli.parse_args()
    diagnostics(args.book, args.panel, args.nominal, args.out)
