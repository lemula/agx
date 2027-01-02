"""Descriptive common-reference-arc check, including truncated travel.

For each original/candidate episode, match by travel stage, ordinal, direction
and exact geometry. Project the rear truth onto the reference, intersect the
visited arc ranges, then clip each observation interval to the intersection.
The weight remains the distance actually driven, never elapsed time. Geometry
or speed-permission differences and empty intersections stay in the ledger.
"""
import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from math import fsum, isclose, sqrt
from pathlib import Path

import numpy as np

from v3_cycle_archive import open_prefix
from v3_cycle_audit import _read
from v3_cycle_design import SEEDS
from v3_cycle_distance import GROUPS, _legs, _project
from v3_cycle_run import digest
from v3_cycle_testbench import grid
from v3_cycle_train import record_once
from v3_dataset import check


def coordinates(xy, poses, arc):
    """Nearest point with first-segment tie break, as in the primary audit."""
    d = np.diff(poses[:, :2], axis=0)
    length = (d*d).sum(1)
    keep = length > 0.
    check(keep.any() and np.all(np.diff(arc) >= 0.), 'Invalid geometry')
    u, v = poses[:-1, :2][keep], d[keep]
    begin, span = arc[:-1][keep], np.diff(arc)[keep]
    den = length[keep]
    s = np.empty(len(xy))
    dx, dy = v.T
    for i, (x, y) in enumerate(xy):
        rx, ry = x-u[:, 0], y-u[:, 1]
        t = np.clip((rx*dx+ry*dy)/den, 0., 1.)
        j = np.argmin((rx-t*dx)**2+(ry-t*dy)**2)
        s[i] = begin[j]+span[j]*t[j]
    return s


def band(s, lateral, ds, low, high):
    """Exact clipping of the piecewise-linear interpolation of *squared* error."""
    check(0 <= low <= high and s.shape == lateral.shape == (len(ds)+1,)
          and all(np.isfinite(x).all() for x in (s,lateral,ds)) and np.all(ds >= 0.), 'Invalid samples')
    x = s[:-1]
    dx = np.diff(s)
    moving = dx != 0.
    a = np.divide(low-x, dx, out=np.zeros_like(dx, dtype=float), where=moving)
    b = np.divide(high-x, dx, out=np.ones_like(dx, dtype=float), where=moving)
    left = np.clip(np.minimum(a,b), 0., 1.)
    right = np.clip(np.maximum(a,b), 0., 1.)
    # A stalled projection still counts lateral travel when it lies inside the band.
    right[~moving & ((x < low) | (x > high))] = 0.
    w = ds*(right-left)
    q = lateral*lateral
    middle = q[:-1]*(1.-.5*(left+right))+q[1:]*(.5*(left+right))
    return dict(weight_m=float(w.sum()), integral_m3=float(w@middle))


def profile(folder, name, r):
    out, seen = {}, Counter()
    with open_prefix(folder, name) as prefix:
        _, rows, exe, truth, _, _ = _read(prefix, prefix.parent/f"plan_{r['spec']['program']}.json")
    check(len(exe) == r['ticks']+1 and exe[-1]['stage'] == r['physical']['final'], 'Wrong physical trace')
    for leg in _legs(rows[:-1] if len(rows) == len(exe) else rows, truth):
        step, stop = leg['start_tick'], leg['end_tick']
        path = rows[step]['path_pre']['geometry']
        poses, arc = (np.asarray(path[key], float) for key in ('poses','arc'))
        xy = np.asarray([(v['x'],v['y']) for v in truth if step <= int(v['tick']) <= stop],
                        float).reshape(-1, 2)
        phase = leg['stage']
        seen[phase] += 1
        slot = f'{phase}/{seen[phase]}'
        data = None
        if leg['weight_m'] > 0.:
            data = (coordinates(xy, poses, arc), _project(xy, poses), np.linalg.norm(np.diff(xy, axis=0), axis=1))
            full = band(*data, 0., arc[-1])
            check(all(isclose(leg[k],v,abs_tol=1.e-10) for k,v in full.items()), 'Changed quadrature')
        out[slot] = dict(leg=leg, data=data)
    return out


def paired(a, b):
    result = {}
    for name in sorted(set(a)|set(b)):
        p,q = a.get(name), b.get(name)
        row = result[name] = dict(status='missing', group=(p or q)['leg']['group'])
        if p is None or q is None:
            continue
        x, y = p['leg'], q['leg']
        if x['group'] != y['group'] or x['geometry_sha256'] != y['geometry_sha256']:
            row['status'] = 'different_path'
            continue
        row['permission'] = all(x[k] == y[k] for k in ('speed_limits','stop_at_end'))
        if p['data'] is None or q['data'] is None:
            row['status'] = 'no_motion'
            continue
        u, v = p['data'][0], q['data'][0]
        lo = max(float(u.min()),float(v.min()))
        hi = min(float(u.max()),float(v.max()))
        if hi <= lo:
            row['status'] = 'disjoint'
            continue
        left, right = (band(*z['data'],lo,hi) for z in (p,q))
        if not min(left['weight_m'],right['weight_m']) > 0.:
            row['status'] = 'no_motion'
            continue
        row.update(status='overlap', arc_m=[lo,hi], base=left, candidate=right,
                   truncated=x['truncated'] or y['truncated'])
    return result


def pool(data, require_permission):
    rows = [x for x in data if x['status'] == 'overlap' and (not require_permission or x['permission'])]
    out = dict(legs=len(rows), truncated=sum(x['truncated'] for x in rows),
               common_reference_m=fsum(x['arc_m'][1]-x['arc_m'][0] for x in rows))
    for k in ('base','candidate'):
        w = fsum(x[k]['weight_m'] for x in rows)
        q = fsum(x[k]['integral_m3'] for x in rows)
        out[k] = dict(distance_m=w, rmse_mm=1000.*sqrt(q/w) if w else None)
    return out


def _pair(job):
    test, name, entries = job
    trained = [k for k in entries if k.startswith('adaptive')]
    data = {k:profile(test/name[:2]/k, name, r) for k,r in entries.items()}
    return name, {k:{m:paired(data[k],data[m]) for m in trained} for k in ('reference','frozen')}


def summarize(book, test, nominal, out, jobs=4):
    panel, plan = grid(book, test, nominal)
    who = ['reference','frozen']+['adaptive'+str(s) for s in SEEDS]
    tasks = [(test,k,{a:panel[a][k] for a in who}) for k in plan['planned']]
    with ProcessPoolExecutor(jobs) as executor:
        detail = dict(executor.map(_pair, tasks))
    tables = {}
    for subset, names in {**plan['groups'], 'all':list(plan['planned'])}.items():
        tables[subset] = {}
        for base in ('reference','frozen'):
            legs = [x for n in names for group in detail[n][base].values() for x in group.values()]
            result = dict(pairs=len(names)*len(SEEDS), status=dict(Counter(x['status'] for x in legs)))
            for group in GROUPS:
                part = [x for x in legs if x['group'] == group]
                result[group] = dict(geometry=pool(part,False), matched=pool(part,True))
            tables[subset][base] = result
    record_once(out, dict(seal=digest(test/'sealed.json'), tables=tables, details=detail))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    for argument in ('book','test','nominal','out'):
        parser.add_argument(argument, type=Path)
    parser.add_argument('--jobs', type=int, default=4)
    args = parser.parse_args()
    summarize(args.book, args.test, args.nominal, args.out, args.jobs)
