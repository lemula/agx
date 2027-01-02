"""V3 H1b. Rear-axle cross-track error integrated over actual ground travel.

Only incoming directed path segments are eligible. Neither the estimated pose
nor the tracker cursor supplies a position or an integration weight. This
audit complements cycle acceptance. It does not certify controller identity,
material, external protection, delivery or safety.
"""
from hashlib import sha256
from itertools import groupby
import json
from math import cos, dist, fsum, isfinite, sin, sqrt
from pathlib import Path

import numpy as np

from v3_cycle_archive import open_prefix
from v3_cycle_audit import _read, TRANSIT
from v3_cycle_contrast import _keys, _signature, _resample, _interval, _divide
from v3_cycle_run import digest, plan, trial
from v3_trace import check


GROUPS = ('empty_forward', 'empty_reverse', 'loaded_forward', 'loaded_reverse')
_NEXT = dict(ToBay='Start', ExitBay='EnterDock', EnterDock='Raise', ReturnPark='Parking')
_TOTALS = ('weight_m', 'integral_m3', 'travel_seconds', 'reference_m')
_FORMAT = 'v3-cycle-distance-v1'


def _project(xy, poses):
    """Nearest point on the directed polyline. Yaw is body yaw even on reverse."""
    a, d = poses[:-1, :2], np.diff(poses[:, :2], axis=0)
    norm2 = np.sum(d*d, axis=1)
    good = norm2 > 0.
    check(good.any(), 'Path has no spatial extent')
    ax, ay = a[good].T
    dx, dy = d[good].T
    denom = norm2[good]
    yaw = np.unwrap(poses[:, 2])
    heading, turn = yaw[:-1][good], np.diff(yaw)[good]
    e = np.empty(len(xy))
    for k, (x, y) in enumerate(xy):
        u, v = x-ax, y-ay
        t = np.clip((u*dx+v*dy)/denom, 0., 1.)
        rx, ry = u-t*dx, v-t*dy
        j = int(np.argmin(rx*rx+ry*ry))
        theta = heading[j]+t[j]*turn[j]
        e[k] = ry[j]*cos(theta)-rx[j]*sin(theta)
    return e


def _integrate(points, poses):
    """Trapezoid of squared lateral error on nonzero rear displacement."""
    ticks = np.array([r['tick'] for r in points], float)
    xy = np.array([(r['x'], r['y']) for r in points], float).reshape(-1, 2)
    dt = np.diff(ticks)
    check(np.isfinite(xy).all() and np.all((dt > 0) & (dt <= 5)), 'Invalid truth samples')
    ds = np.linalg.norm(np.diff(xy, axis=0), axis=1)
    errors = _project(xy, poses)
    w = float(ds.sum())
    integral = float(ds @ (.5*(errors[:-1]**2 + errors[1:]**2)))
    return dict(samples=len(points), stationary_intervals=int((ds == 0.).sum()),
                moving_seconds=float(dt[ds > 0.].sum())*.01,
                sampled_seconds=float(dt.sum())*.01, weight_m=w, integral_m3=integral,
                rmse_m=sqrt(integral/w) if w else None,
                start_gap_m=dist(xy[0], poses[0, :2]) if len(xy) else None,
                end_gap_m=dist(xy[-1], poses[-1, :2]) if len(xy) else None)


def _legs(rows, truth):
    """rows contains accepted pre-action frames only, never the terminal hold."""
    legs = []
    for rev, incoming in groupby(rows, lambda r: (r['path_pre'] or {}).get('revision')):
        segment = list(incoming)
        if rev is None:
            check(all(r['path_pre'] is None and r['stage_pre'] not in TRANSIT for r in segment),
                  'Missing or unassigned travel geometry')
            continue
        first, last = segment[0], segment[-1]
        start, end = first['tick'], last['tick']
        stage, path = first['stage_pre'], first['path_pre']
        check(type(rev) is int and (not legs or rev == legs[-1]['revision']+1)
              and end-start+1 == len(segment) and stage in TRANSIT and path.get('geometry'),
              'Missing or reused path revision')
        check(type(path['forward']) is bool and type(path['stop_at_end']) is bool,
              'Missing direction or stopping permission')
        fixed = ('forward', 'length', 'goal', 'stop_at_end')
        for r in segment[1:]:
            p = r['path_pre']
            check(r['stage_pre'] == stage and not p.get('geometry') and
                  all(p[k] == path[k] for k in fixed), 'Changed path within a revision')
        geometry = path['geometry']
        poses = np.asarray(geometry['poses'], dtype='<f8')
        arc = np.asarray(geometry['arc'], dtype='<f8')
        check(arc.ndim == 1 and len(arc) >= 2 and poses.shape == (len(arc), 4)
              and np.isfinite(arc).all() and np.isfinite(poses).all() and abs(arc[0]) < 1.e-7
              and (np.diff(arc) >= 0.).all() and arc[-1] > 0.
              and abs(arc[-1]-path['length']) < 1.e-6 and path['goal'] == geometry['poses'][-1],
              'Invalid directed path geometry')
        points = [q for q in truth if start <= int(q['tick']) <= end]
        metrics = _integrate(points, poses)
        # The B0 approach can roll into Raise. Test spatial coverage here and
        # report the distinct stop permission. The physical audit checks stops.
        successor = rows[end+1]['stage_pre'] if end+1 < len(rows) else None
        finished = (successor in (stage, _NEXT[stage]) and metrics['weight_m'] > 0.
                    and max(metrics['start_gap_m'], metrics['end_gap_m']) <= .14)
        # Keep the assigned phase even if a delivery fails or the load spills.
        load = 'loaded' if stage in ('ExitBay', 'EnterDock') else 'empty'
        label = load+('_forward' if path['forward'] else '_reverse')
        limits = [speed for speed, _ in groupby(r['path_pre']['speed_limit'] for r in segment)]
        check(all(isfinite(v) and v >= 0. for v in limits), 'Invalid path speed limit')
        legs.append(dict(group=label, stage=stage, revision=rev, start_tick=start, end_tick=end,
                         reference_m=float(arc[-1]), travel_seconds=len(segment)*.01,
                         forward=path['forward'], stop_at_end=path['stop_at_end'], speed_limits=limits,
                         geometry_sha256=sha256(poses.tobytes()+arc.tobytes()).hexdigest(),
                         truncated=not finished, **metrics))
    return legs


def _pooled(items):
    out = {k: fsum(r[k] for r in items) for k in _TOTALS}
    out['rmse_m'] = sqrt(out['integral_m3']/out['weight_m']) if out['weight_m'] else None
    return out


def _summary(legs, complete):
    groups = {}
    for name in GROUPS:
        group = [r for r in legs if r['group'] == name]
        out = _pooled(group)
        out.update(legs=len(group), truncated_legs=sum(r['truncated'] for r in group),
                   observed=bool(out['weight_m']), moving_seconds=fsum(r['moving_seconds'] for r in group),
                   sampled_seconds=fsum(r['sampled_seconds'] for r in group),
                   stationary_intervals=sum(r['stationary_intervals'] for r in group))
        # Whole-route completeness is deliberately stricter than reaching a
        # single phase. A later unseen return can share an earlier direction.
        out['truncated'] = not (complete and out['observed'])
        groups[name] = out
    return groups


def _raw(prefix):
    folder, name = prefix.parent, prefix.name
    proc = json.loads(Path(str(prefix)+'.run.json').read_text())
    protocol = folder/'protocol.json'
    frozen = protocol.is_file()
    if frozen:
        cfg = json.loads(protocol.read_text())
        check(proc['name'] == name and digest(protocol) == proc['protocol_sha256'],
              'Distance assignment mismatch')
        spec = cfg['trials'][name]
        actor, scope, teacher = cfg['actor'], cfg['scope'], cfg['teacher']
        check(teacher == (actor is None) and cfg['rate_hz'] == 20 and cfg['max_ticks'] == 15500,
              'Unrecognized controller or timebase')
    else:
        # Legacy B0 pilot, never eligible for a frozen-policy comparison.
        check('protocol_sha256' not in proc, 'Missing frozen protocol')
        spec = trial(proc['program'], proc['medium'], proc['height'], proc['seed'])
        actor, scope, teacher = None, 'full', True
    expected = trial(spec['program'], spec['medium'], spec['height'], spec['seed'],
                     sample=spec['sample'], disable=spec['disable'], goal=spec['goal'], spawn=spec['spawn'])
    target = folder/f"plan_{spec['program']}.json"
    check(expected == spec and json.loads(target.read_text()) == plan(spec['program']), 'Changed plan or spec')
    step, rows, exe, truth, _, _ = _read(prefix, target)
    check(all(q['source'] == step['source'] and q['receiver'] == step['hopper']
              and q['sensor_seed'] == spec['seed'] and all(abs(q[key]-v) < 1.e-5 for key, v in
                  zip(('start_x', 'start_y', 'start_yaw'), spec['spawn'])) for q in truth),
          'Truth does not match the assigned template')
    source = 'common-admittance-v1' if teacher else 'isolated-cycle-v1'
    check(all(r['supervisor']['teacher'] == source for r in rows), 'Unexpected control source')
    n = len(exe)-1
    legs = _legs(rows[:n], truth)
    stages = tuple(s for s, _ in groupby(r['stage'] for r in legs))
    final = exe[-1]['stage']
    complete = (final == 'Complete' and proc['unity'] == 0 and scope in ('tail', 'full') and stages == TRANSIT
                and {r['group'] for r in legs} == set(GROUPS) and not any(r['truncated'] for r in legs))
    return dict(format=_FORMAT, name=name, spec=spec, actor=actor, frozen=frozen, scope=scope,
                role=cfg['role'] if frozen else 'legacy', final=final, unity=proc['unity'],
                seconds=n*.01, route_complete=complete,
                travel_seconds=fsum(r['travel_seconds'] for r in legs),
                groups=_summary(legs, complete), legs=legs)


def evaluate(prefix):
    """Read an episode prefix, raw or archived. Never use an arm's reported RMSE."""
    prefix = Path(prefix)
    if Path(str(prefix)+'.tar.xz').exists():
        with open_prefix(prefix.parent, prefix.name) as raw:
            return _raw(raw)
    return _raw(prefix)


def _arm(arm, seeds, names, clusters):
    specs, actors = {}, {}
    for seed in seeds:
        check(_keys(arm[seed], 'templates') == names, 'Incomplete template roster for '+seed)
        seen, physical = set(), {}
        for name in names:
            r = arm[seed][name]
            check(isinstance(r, dict) and isinstance(r.get('spec'), dict) and r['spec'],
                  'Missing assignment. Represent an unavailable trace with spec and missing=True.')
            spec = r['spec']
            check(_signature(spec) == _signature(specs.setdefault(name, spec)),
                  'Changed distance assignment between training seeds')
            key = _signature(spec)
            check(key not in seen, 'Duplicate distance template')
            seen.add(key)
            physical_key = _signature(spec, ('sample', 'goal', 'disable'))
            check(physical.setdefault(physical_key, clusters[name]) == clusters[name],
                  'Related replicas must share a template cluster')
            if r.get('missing') is True:
                check(set(r) == {'spec', 'missing'}, 'Cannot hide observed evidence as missing')
                continue
            check(r.get('format') == _FORMAT and type(r.get('route_complete')) is bool and
                  r['groups'] == _summary(r['legs'], r['route_complete']), 'Invalid distance ledger')
            if r['route_complete']:
                check(r['final'] == 'Complete' and r['scope'] in ('tail', 'full') and r['unity'] == 0
                      and tuple(k for k, _ in groupby(leg['stage'] for leg in r['legs'])) == TRANSIT
                      and not any(leg['truncated'] for leg in r['legs'])
                      and all(g['observed'] for g in r['groups'].values()), 'Truncated distance ledger')
            check(actors.setdefault(seed, r['actor']) == r['actor'], 'Changed actor within one seed')
    check(len(set(actors.values())) == len(actors), 'Repeated actor. Supply a frozen base only once.')
    return specs


def _interval95(x, replicated):
    out = _interval(x, replicated)
    out['upper95'] = out['ci90'][1] if out['ci90'] else None
    return out


def _estimate(a, b, mask, shape, indices, bootstrap, seed):
    """Recompute ratios of physical sums for every crossed bootstrap draw."""
    values = {'n': mask.reshape(shape)}
    for side, rows in (('a', a), ('b', b)):
        for k in ('weight_m', 'integral_m3', 'travel_seconds'):
            values[side+k] = np.array([r[k] if use else 0. for r, use in zip(rows, mask)]).reshape(shape)
    t = _resample(values, indices, bootstrap, seed)
    rows, cols = np.nonzero(mask.reshape(shape))
    replicated = len(set(rows)) > 1 or len({indices[i] for i in cols}) > 1
    ra, rb = (np.sqrt(_divide(t[s+'integral_m3'], t[s+'weight_m'])) for s in ('a', 'b'))
    ta, tb = t['atravel_seconds'], t['btravel_seconds']
    return dict(pairs=int(mask.sum()), base=_pooled([r for r, use in zip(a, mask) if use]),
                candidate=_pooled([r for r, use in zip(b, mask) if use]),
                rmse_diff_m=_interval95(rb-ra, replicated),
                seconds_diff=_interval95(_divide(tb-ta, t['n']), replicated),
                time_growth=_interval95(_divide(tb, ta)-1., replicated))


def _route(r, key, geometry):
    return [(leg['stage'], leg['geometry_sha256'] if geometry else (leg['stop_at_end'], leg['speed_limits']))
            for leg in r['legs'] if leg['group'] == key]


def _report(records, key):
    available = [r['groups'][key] for r in records if not r.get('missing')]
    return dict(_pooled(available), assigned=len(records), missing=len(records)-len(available),
                observed=sum(g['observed'] for g in available),
                truncated=sum(g['truncated'] for g in available))


def compare(base, candidate, *, bootstrap=10000, seed=4105, cluster=None):
    """Paired {training_seed: {template: evaluate(prefix)}} grids.

    A singleton base is fixed. Give the frozen cluster roster for replicas.
    Missing files require an explicit {'spec': assigned_spec, 'missing': True}.
    observed includes incomplete runs. complete is conditional on both missions
    ending normally with every directed section. matched further requires the
    exact same geometry, stop and speed constraints for the reported group.
    """
    check(type(seed) is int and seed >= 0 and type(bootstrap) is int and bootstrap > 0,
          'Invalid distance bootstrap settings')
    bs, cs = _keys(base, 'base seeds'), _keys(candidate, 'candidate seeds')
    check(len(bs) == 1 or bs == cs, 'Unpaired training seeds')
    names = _keys(candidate[cs[0]], 'templates')
    groups = {k: k for k in names} if cluster is None else cluster
    check(_keys(groups, 'cluster mapping') == names
          and all(isinstance(v, str) and v.strip() for v in groups.values()), 'Incomplete cluster roster')
    labels = {v: i for i, v in enumerate(dict.fromkeys(groups[k] for k in names))}
    indices = [labels[groups[k]] for k in names]
    sa, sb = _arm(base, bs, names, groups), _arm(candidate, cs, names, groups)
    check(_signature(sa) == _signature(sb), 'Changed distance assignment across arms')
    cells = [[s, k] for s in cs for k in names]
    left = [base[bs[0] if len(bs) == 1 else s][k] for s, k in cells]
    actual_base = [base[s][k] for s in bs for k in names]
    right = [candidate[s][k] for s, k in cells]
    shape = (len(cs), len(names))
    complete = np.array([x.get('route_complete', False) and y.get('route_complete', False)
                         for x, y in zip(left, right)])
    flags = {}
    for side, rows in (('base', left), ('candidate', right)):
        flags[side+'_missing'] = [cell for cell, r in zip(cells, rows) if r.get('missing')]
        flags[side+'_truncated'] = [cell for cell, r in zip(cells, rows) if r.get('route_complete') is False]
    full_match = complete.copy()
    reports = {}
    for key in GROUPS:
        x = [r.get('groups', {}).get(key) for r in left]
        y = [r.get('groups', {}).get(key) for r in right]
        seen = np.array([bool(p and q and p['observed'] and q['observed']) for p, q in zip(x, y)])
        geometry, permission = (np.array([use and _route(p, key, mode) != _route(q, key, mode)
                                          for p, q, use in zip(left, right, seen)])
                                for mode in (True, False))
        matched = complete & ~geometry & ~permission
        full_match &= matched
        out = dict(base=_report(actual_base, key), candidate=_report(right, key),
                   geometry_mismatch=[cell for cell, diff in zip(cells, geometry) if diff],
                   permission_mismatch=[cell for cell, diff in zip(cells, permission) if diff])
        cache = {}
        for label, mask in (('observed', seen), ('complete', complete), ('matched', matched)):
            fingerprint = mask.tobytes()
            if fingerprint not in cache:
                cache[fingerprint] = _estimate(x, y, mask, shape, indices, bootstrap, seed)
            out[label] = cache[fingerprint]
        reports[key] = out

    travel = {}
    x, y = ([_pooled(list(r.get('groups', {}).values())) for r in records]
            for records in (left, right))
    for key, mask in (('complete', complete), ('matched', full_match)):
        result = _estimate(x, y, mask, shape, indices, bootstrap, seed)
        travel[key] = {k: result[k] for k in ('pairs', 'seconds_diff', 'time_growth')}
    frozen = all(r.get('frozen') for r in left+right)
    roles = sorted({r['role'] for r in left+right if not r.get('missing')})
    scopes = sorted({r['scope'] for r in left+right if not r.get('missing')})
    test = roles == ['test'] and scopes == ['full'] and all(
        spec.get('sample') is None and not spec.get('disable') and spec.get('goal') is None
        for spec in sa.values())
    warnings = [
        'Observed prefixes include early exits. Missing directions have no imputed distance or error.',
        'Complete and matched estimates condition on both missions finishing. Selection can bias differences.',
        'Each vehicle follows its own directed polyline. Matching uses exact geometry and separate permissions.',
        'Travel occupancy includes holds. Spatial integrals omit zero displacements and revision boundaries.',
        '95% upper bounds are paired bootstrap percentiles. Undefined draws or no replication suppress CIs.',
        'No automatic noninferiority decision. Verify independent H1a acceptance, frozen test and multiplicity.',
    ]
    if not full_match.all() or not frozen:
        warnings.append('Incomplete, unmatched or unfrozen assignments preclude whole-route noninferiority.')
    if len(cs) < 5 or len(labels) < 150:
        warnings.append('Small sample relative to V3 planning. Exploratory only. Singleton axes are fixed.')
    if cluster is None:
        warnings.append('Check the roster. One independent cluster per supplied template was assumed.')
    if len(bs) == 1 and len(cs) > 1:
        warnings.append('Base arm totals count each run once. Paired totals reuse that run per candidate seed.')
    if not test:
        warnings.append('Development, legacy or exploratory actions cannot establish the held-out endpoint.')
    # Conditional subset estimates are useful for diagnosis, never a substitute
    # for bounds covering the complete, matched, preassigned test population.
    bounds = None
    if test and frozen and full_match.all():
        limits = {key: report['matched']['rmse_diff_m']['upper95'] for key, report in reports.items()}
        time = travel['matched']['time_growth']['upper95']
        if time is not None and all(x is not None for x in limits.values()):
            bounds = dict(rmse_diff_m=limits, time_growth=time)
    design = dict(base_seeds=bs, candidate_seeds=cs, clusters=dict(groups), n_clusters=len(labels),
                  paired_cells=len(cells), complete_pairs=int(complete.sum()), matched_pairs=int(full_match.sum()),
                  roles=roles, scopes=scopes, bootstrap=bootstrap, seed=seed, all_frozen=frozen,
                  all_routes_matched=bool(full_match.all()), **flags)
    return dict(design=design, groups=reports, travel=travel, warnings=warnings, full_test_upper95=bounds,
                proposed_upper_limits=dict(rmse_diff_m=.01, time_growth=.05))
