"""Prefix audit for trials that replay one explicit, common exploration seed.

Factorial mean-action testing retains its separate no-sampling validation.
This analysis never changes trajectories, parameters, masks or test admission.
"""
import numpy as np

from v3_dataset import check


def sampled_shift(left, right, *, sample):
    """Compare raw sampled actions, common observations, and accepted receipts."""
    a, b = left['identity'], right['identity']
    check(type(sample) is int and 0 < sample < 2**31 and len(a) == len(b) == 3
          and a[2] == b[2] == sample and left['scene'] == right['scene'] and a[0] == b[0],
          'Different material replay, sensor or exploration seed')
    for trial in (left, right):
        actions, observations, commands = (trial[k] for k in ('action', 'obs', 'cmd'))
        check(actions is not None and actions.shape == (len(actions), 4)
              and observations.shape == (len(actions), 160)
              and commands.ndim == 2 and commands.shape[1] == 4 and len(actions) > 0
              and all(np.isfinite(x).all() for x in (actions, observations, commands)),
              'Invalid sampled policy stream')
    n = min(len(t['action']) for t in (left, right))
    m = min(len(t['cmd']) for t in (left, right))
    acts = left['action'][:n] != right['action'][:n]
    diff = np.flatnonzero(acts.any(axis=1))
    rec = np.flatnonzero((left['cmd'][:m] != right['cmd'][:m]).any(axis=1))
    tick = int(rec[0]) if len(rec) else None
    out = dict(sample=sample, speed_first=False, matched=False, command_tick=tick,
               action_tick=None, axes=[])
    if len(diff):
        i = int(diff[0])
        axes = np.flatnonzero(acts[i]).tolist()
        matched = (m >= 5*i and np.array_equal(left['obs'][:i+1], right['obs'][:i+1])
                   and np.array_equal(left['cmd'][:5*i], right['cmd'][:5*i])
                   and np.array_equal(left['grid'], right['grid']))
        out.update(action_tick=5*i, axes=axes, matched=matched,
                   speed_first=bool(matched and axes == [0] and tick is not None and tick >= 5*i))
    return out
