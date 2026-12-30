"""Sensitivity of direction-specific LPV comparisons to decimal distance ticks.

Do not change a frozen score, actor, stopping rule or physical completion.
Recompute only the post-run lateral-error samples on an integer fifth-metre
grid, including exact endpoints previously lost to binary multiplication.
"""
import argparse
from pathlib import Path

import numpy as np

from v3_trace import check
from v3_travel_data import first_crossings, load, spatial_errors
from v3_travel_report import by_direction, csv_rows
from v3_travel_scope import source_rows

PROFILES = {
    'reference': ('validation/lpv', 'initial'),
    'validation': ('validation/policy', 'selected'),
    'lpv': ('pace/test/lpv/route', 'selected'),
    'primary': ('pace/test/primary/route', 'selected'),
    'fitted': ('pace/test/fitted/route', 'pace/fitted'),
    'trained': ('pace/test/trained/route', 'pace/matched'),
}


def integer_crossings(progress):
    """First reach on a grid k/5. Never extrapolate a partial final bin."""
    data = np.asarray(progress, dtype=float)
    check(data.ndim == 1 and data.size and np.isfinite(data).all(), 'Invalid reach')
    reached = np.maximum.accumulate(data)
    step = np.arange(1, int(reached[-1]*5.)+2)/5.
    return np.searchsorted(reached, step[step <= reached[-1]])


def recompute(root, nominal, name):
    folder, actor = PROFILES[name]
    table = source_rows(root, folder, nominal)
    revised, detail = {}, []
    for key, trial in table.items():
        e = load(root/folder, key, root/actor/'actor.npz', nominal)
        spatial, progress = spatial_errors(e, with_progress=True)
        ticks = np.array([r['tick'] for r in e.truth if e.ticks[0] <= r['tick'] <= e.ticks[-1]])
        check(len(ticks) == len(progress), 'Changed truth clock')
        legs = []
        for leg in trial['legs']:
            mask = (ticks >= leg['start_tick']) & (ticks <= leg['tick'])
            p, x = progress[mask], spatial[mask, 0]
            if not len(x):
                check(not leg.get('lateral_every_20cm_m'), 'Missing truth trace')
                legs.append(leg)
                continue
            old, new = first_crossings(p), integer_crossings(p)
            saved = leg['lateral_every_20cm_m']
            check(np.array_equal(x[old], saved), 'Frozen distance samples changed')
            common = min(len(old), len(new))
            shifted = int(np.sum(old[:common] != new[:common]))
            detail.append(dict(group=folder, trial=key, leg=leg['index'], maximum_m=float(p.max()),
                               frozen=len(old), alternate=len(new), shifted=shifted))
            legs.append(dict(leg, lateral_every_20cm_m=x[new].tolist()))
        revised[key] = dict(trial, legs=legs)
    return table, revised, detail


def compare(name, policy, lpv):
    observed = by_direction(policy[0], lpv[0])
    alternate = by_direction(policy[1], lpv[1])
    check(observed.keys() == alternate.keys(), 'Changed directional groups')
    rows = []
    for group, a in observed.items():
        b = alternate[group]
        check(a['joint_time_s'] == b['joint_time_s'] and a['legs'] == b['legs'],
              'Changed motion outcome')
        def delta(q):
            v, w = q['rmse_m']
            return 1000.*(v-w) if q['bins'] else None
        u, v = delta(a), delta(b)
        rows.append(dict(arm=name, direction=group, legs=a['legs'], frozen=a['bins'],
                         alternate=b['bins'], frozen_delta_mm=u, alternate_delta_mm=v,
                         change_mm=v-u if u is not None and v is not None else None))
    return rows


def report(root, nominal, output):
    samples, effects = [], []
    for ref, policies in [('reference', ('validation',)), ('lpv', ('primary', 'fitted', 'trained'))]:
        baseline = recompute(root, nominal, ref)
        samples.extend(baseline[-1])
        for name in policies:
            policy = recompute(root, nominal, name)
            samples.extend(policy[-1])
            effects.extend(compare(name, policy, baseline))
    output.mkdir(exist_ok=False)
    csv_rows(output/'samples.csv', samples)
    csv_rows(output/'directions.csv', effects)


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    for arg in ('root', 'nominal', 'output'):
        cli.add_argument(arg, type=Path)
    args = cli.parse_args()
    report(args.root, args.nominal, args.output)
