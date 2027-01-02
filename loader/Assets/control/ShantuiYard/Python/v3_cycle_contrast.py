"""V3 pp. 16 and 23. Paired, intention-to-treat statistics for audited cycles.

Input is the original assignment grid, including explicit failures for missing
runs. Use the frozen template-to-cluster mapping when available: without it no
statistic can discover a template deleted from BOTH arms. This module consumes
evaluate() reports, not logs. Verify the experiment protocols before calling.
"""
import json
import math
from collections.abc import Mapping
from numbers import Real

import numpy as np


_POSE = ('lift_mm', 'curl_mm', 'empty_lift_mm', 'empty_curl_mm')
_LEGS = ('ToBay', 'haul', 'ReturnPark')
_OBSERVED = ('received_kg', 'seconds', *_POSE, *('rmse_'+k+'_m' for k in _LEGS))
_RATES = {'intervention_rate': 'with_motor_outside', 'combined_rate': 'combined_outside'}
_INTERVENTIONS = ('goal', 'disable')
_FACTORS = (1, 1.5, 2)


def _check(condition, message):
    if not condition:
        raise ValueError(message)


def _finite(x):
    return isinstance(x, Real) and not isinstance(x, bool) and math.isfinite(x)


def _keys(data, label):
    _check(isinstance(data, Mapping) and data and
           all(isinstance(k, str) and k.strip() for k in data), 'Invalid '+label)
    return sorted(data)


def _signature(spec, skip=()):
    return json.dumps({k: v for k, v in spec.items() if k not in skip},
                      allow_nan=False, sort_keys=True, separators=(',', ':'))


def _read(r, limit):
    _check(isinstance(r, Mapping) and {'spec', 'kg', 'seconds', 'passed'} <= r.keys(),
           'Expected an assigned evaluation or an explicit missing failure')
    spec = r['spec']
    _keys(spec, 'spec')
    _check(isinstance(spec.get('medium'), str) and spec['medium'].strip() and
           type(spec.get('seed')) is int, 'Missing medium or scenario seed')
    _check(r.get('scope', 'full') in ('full', 'tail'), 'Cut courses have no cycle receipt')
    ok, kg, sec = r['passed'], r['kg'], r['seconds']
    # The reference controller may keep moving after timeout. Retain that
    # occupancy and any receipt, but only an on-time cycle may be credited.
    _check(type(ok) is bool and (kg is None or _finite(kg)) and
           (sec is None or _finite(sec) and 0 < sec), 'Invalid outcome or duration')
    _check(not ok or (kg is not None and kg > 0 and sec is not None and sec < limit),
           'Unweighed or late success')
    _check(sec is not None or kg is None, 'Receipt without measured occupancy')
    phys = r.get('physical') or {}
    drive = r.get('drive') or {}
    _check(isinstance(phys, Mapping) and isinstance(drive, Mapping), 'Invalid audit metrics')
    _check(phys.get('kg', kg) == kg and
           (not ok or (phys.get('pass', True) is True and r.get('exit_ok', True) is True)),
           'Inconsistent audit and scored outcome')
    ticks = r.get('ticks', phys.get('ticks'))
    if ticks is not None:
        _check(type(ticks) is int and sec is not None and phys.get('ticks', ticks) == ticks
               and math.isclose(ticks*.01, sec, rel_tol=0., abs_tol=1.e-9), 'Clock mismatch')
    steps = drive.get('steps', ticks)
    out = dict(passed=int(ok), qualified_kg=kg if ok else 0., success_seconds=sec if ok else 0.,
               received_kg=kg, seconds=sec, steps=steps)
    if steps is not None:
        _check(type(steps) is int and steps > 0 and sec is not None and
               math.isclose(steps*.01, sec, rel_tol=0., abs_tol=1.e-9), 'Invalid 100 Hz drive grid')
    for field in _RATES.values():
        value = drive.get(field)
        _check(value is None or type(value) is int and steps is not None and 0 <= value <= steps,
               'Invalid intervention count')
        out[field] = value
    if all(out[f] is not None for f in _RATES.values()):
        _check(out['combined_outside'] <= out['with_motor_outside'], 'Invalid correction union')
    rmse = phys.get('truth_lateral_rmse_m') or {}
    _check(isinstance(rmse, Mapping), 'Invalid truth RMSE')
    out.update({k: phys.get(k) for k in _POSE})
    out.update({'rmse_'+k+'_m': rmse.get(k) for k in _LEGS})
    for k in _OBSERVED[2:]:
        _check(out[k] is None or (sec is not None and _finite(out[k]) and out[k] >= 0.),
               'Invalid pose or truth RMSE')
    return out


def _grid(arm, seeds, names, groups, limit):
    """Check assignments before pooling, with no inner joins or skipped cells."""
    specs, actors, scopes, rows = {}, {}, set(), []
    for seed in seeds:
        batch = arm[seed]
        _check(_keys(batch, 'templates') == names, 'Incomplete assignment for seed '+seed)
        seen, physical = set(), {}
        for name in names:
            r = batch[name]
            rows.append(_read(r, limit))
            spec = r['spec']
            _check(_signature(spec) == _signature(specs.setdefault(name, spec)),
                   'Spec changes between training seeds for '+name)
            key = _signature(spec, _INTERVENTIONS)
            _check(key not in seen, 'Duplicate assignment under another template name')
            seen.add(key)
            key = _signature(spec, (*_INTERVENTIONS, 'sample'))
            _check(physical.setdefault(key, groups[name]) == groups[name],
                   'Replicas of one physical assignment must share a cluster')
            if 'scope' in r or r['seconds'] is not None:
                scopes.add(r.get('scope'))
            if 'actor' in r:
                actor = r['actor']
                _check(actor is None or isinstance(actor, str) and actor, 'Invalid actor identity')
                _check(actors.setdefault(seed, actor) == actor, 'Mixed actors within one training seed')
    _check(len(set(actors.values())) == len(actors),
           'Repeated actor cannot count as independent training seeds. Supply a frozen base once.')
    arrays = {k: np.array([row[k] for row in rows], dtype=float).reshape(len(seeds), len(names))
              for k in rows[0]}
    return arrays, specs, actors, scopes


def _summary(a, limit):
    n, passed = a['passed'].size, int(a['passed'].sum())
    kg = float(a['qualified_kg'].sum())
    charged = float(a['success_seconds'].sum()) + (n-passed)*limit
    result = dict(n=n, passed=passed, failed=n-passed, success=passed/n, qualified_kg=kg,
                  charged_seconds=charged, qeff_tph=3.6*kg/charged,
                  overrun_count=int((a['seconds'] > limit).sum()))
    for field in _OBSERVED:
        observed = a[field][np.isfinite(a[field])]
        count = len(observed)
        mean = float(observed.mean()) if count else None
        if field in ('received_kg', 'seconds'):
            known = float(observed.sum()) if count else None
            result['known_'+field] = known
            result['missing_'+field] = n-count
            result['missing_'+field+'_rate'] = (n-count)/n
            result['mean_observed_'+field] = mean
            result['actual_seconds' if field == 'seconds' else field] = known if count == n else None
        else:
            result[field] = dict(n=count, mean=mean, peak=float(observed.max()) if count else None)
    actual = result['actual_seconds']
    result['real_qualified_tph'] = 3.6*kg/actual if actual else None
    result['real_receipt_tph'] = (3.6*result['received_kg']/actual
                                  if actual and result['received_kg'] is not None else None)
    for key, field in _RATES.items():
        mask = np.isfinite(a[field])
        steps = int(a['steps'][mask].sum())
        count = int(a[field][mask].sum()) if steps else None
        result[key] = count/steps if steps else None
        result[field] = dict(n=int(mask.sum()), count=count, steps=steps)
    return result


def aggregate(records, *, max_seconds=155.):
    """Descriptive ledger for one assigned batch of named cycle evaluations."""
    _check(_finite(max_seconds) and max_seconds > 0, 'Invalid Tmax')
    names = _keys(records, 'templates')
    matrix, _, _, scopes = _grid({'batch': records}, ['batch'], names,
                                  dict.fromkeys(names, 'batch'), max_seconds)
    _check(len(scopes) <= 1, 'Cannot combine tail and full cycles')
    return _summary(matrix, max_seconds)


def _resample(columns, indices, count, seed):
    """Sum entire clusters. Draw rows and columns independently, identically in both arms."""
    grid = np.stack(list(columns.values()), axis=-1)
    ns, nt, nf = grid.shape
    nc = max(indices)+1
    if nc != nt:
        collapsed = np.zeros((nc, ns, nf))
        np.add.at(collapsed, indices, grid.swapaxes(0, 1))
        grid = collapsed.swapaxes(0, 1)
    totals = np.empty((count+1, nf))
    totals[0] = grid.sum(axis=(0, 1))
    rng = np.random.default_rng(seed)
    flat = grid.reshape(-1, nf)
    for start in range(1, count+1, 256):
        size = min(256, count+1-start)
        rows = rng.multinomial(ns, np.full(ns, 1./ns), size=size)
        cols = rng.multinomial(nc, np.full(nc, 1./nc), size=size)
        w = rows[:, :, None]*cols[:, None, :]
        totals[start:start+size] = w.reshape(size, -1) @ flat
    return dict(zip(columns, totals.T))


def _interval(x, replicated):
    """Never condition CIs on a positive baseline or a measured post-treatment subset."""
    draws = x[1:][np.isfinite(x[1:])]
    result = dict(point=float(x[0]) if np.isfinite(x[0]) else None, ci90=None, ci95=None,
                  valid_bootstrap=len(draws), undefined_bootstrap=len(x)-1-len(draws))
    if replicated and len(draws) == len(x)-1 and result['point'] is not None:
        lo, a, b, hi = np.quantile(draws, [.025, .05, .95, .975]).tolist()
        result.update(ci90=[a, b], ci95=[lo, hi])
    return result


def _divide(a, b):
    return np.divide(a, b, where=b > 0., out=np.full_like(a, np.nan))


def _paired(a, b, indices, limit, count, seed):
    # A frozen comparator shares the candidate's template draws, but not its
    # number of independent runs. Only ratios and mean differences are broadcast.
    shape = b['passed'].shape
    columns = {'n': np.ones(shape)}
    for side, arm in (('base', a), ('candidate', b)):
        for key in ('passed', 'qualified_kg', 'success_seconds'):
            columns[side+'_'+key] = np.broadcast_to(arm[key], shape)
    for key in _OBSERVED:
        delta = b[key]-a[key]
        valid = np.isfinite(delta)
        columns[key+'_n'] = valid
        columns[key] = np.where(valid, delta, 0.)
    for rate, field in _RATES.items():
        valid = np.isfinite(a[field]) & np.isfinite(b[field])
        columns[rate+'_n'] = valid
        for side, arm in (('base', a), ('candidate', b)):
            columns[side+rate] = np.where(valid, arm[field], 0.)
            columns[side+rate+'_steps'] = np.where(valid, arm['steps'], 0.)
    t = _resample(columns, indices, count, seed)
    replicated = shape[0] > 1 or len(set(indices)) > 1

    def estimate(value):
        return _interval(value, replicated)

    paired = dict(base_success=estimate(t['base_passed']/t['n']),
                  candidate_success=estimate(t['candidate_passed']/t['n']),
                  success_diff=estimate((t['candidate_passed']-t['base_passed'])/t['n']),
                  qualified_kg_diff=estimate((t['candidate_qualified_kg']-t['base_qualified_kg'])/t['n']))
    for key in _OBSERVED:
        paired[key+'_diff'] = dict(estimate(_divide(t[key], t[key+'_n'])), pairs=int(t[key+'_n'][0]))
    for rate in _RATES:
        u, v = (_divide(t[s+rate], t[s+rate+'_steps']) for s in ('base', 'candidate'))
        paired[rate+'_diff'] = dict(estimate(v-u), pairs=int(t[rate+'_n'][0]))
    sensitivity = {}
    for factor in _FACTORS:
        q = {}
        for side in ('base', 'candidate'):
            charged = t[side+'_success_seconds']+(t['n']-t[side+'_passed'])*limit*factor
            q[side] = 3.6*t[side+'_qualified_kg']/charged
        sensitivity[str(factor)] = dict(base_qeff_tph=estimate(q['base']),
                                        candidate_qeff_tph=estimate(q['candidate']),
                                        qeff_diff_tph=estimate(q['candidate']-q['base']),
                                        qeff_ratio=estimate(_divide(q['candidate'], q['base'])))
    paired.update(sensitivity['1'])
    return paired, sensitivity


def _subgroup(a, b, limit):
    x, y = _summary(a, limit), _summary(b, limit)
    p, q = a['passed'].astype(bool), b['passed'].astype(bool)
    table = dict(both_passed=int((p & q).sum()), base_only=int((p & ~q).sum()),
                 candidate_only=int((~p & q).sum()), both_failed=int((~p & ~q).sum()))
    return dict(base=x, candidate=y, cells=table, success_diff=y['success']-x['success'],
                qeff_diff_tph=y['qeff_tph']-x['qeff_tph'],
                qeff_ratio=y['qeff_tph']/x['qeff_tph'] if x['qeff_tph'] else None)


def contrast(base, candidate, *, bootstrap=10000, seed=4105, max_seconds=155., cluster=None,
             allow_intervention=False):
    """Compare {training_seed: {template: evaluate(...)}} grids, candidate minus base.

    A singleton base is a fixed comparator. Missing runs require the assigned
    spec, passed=False, seconds=None and kg=None. Supply cluster[template] for
    related replicas. An explicit intervention comparison may only change the
    top-level goal and disable fields between otherwise matched arms.
    """
    _check(_finite(max_seconds) and max_seconds > 0, 'Invalid Tmax')
    _check(type(seed) is int and seed >= 0 and type(bootstrap) is int and bootstrap > 0,
           'Invalid bootstrap settings')
    _check(type(allow_intervention) is bool, 'Expected boolean intervention flag')
    bs, cs = _keys(base, 'base seeds'), _keys(candidate, 'candidate seeds')
    fixed = len(bs) == 1
    _check(fixed or bs == cs, 'Training seed mismatch')
    names = _keys(candidate[cs[0]], 'templates')
    groups = {k: k for k in names} if cluster is None else cluster
    _check(_keys(groups, 'cluster mapping') == names and
           all(isinstance(v, str) and v.strip() for v in groups.values()), 'Cluster assignment mismatch')
    labels = list(dict.fromkeys(groups[k] for k in names))
    lookup = {key: i for i, key in enumerate(labels)}
    indices = [lookup[groups[k]] for k in names]
    a, left, ba, sa = _grid(base, bs, names, groups, max_seconds)
    b, right, ca, sb = _grid(candidate, cs, names, groups, max_seconds)
    _check(len(sa | sb) <= 1, 'Cannot compare tail and full cycles')
    differences = {}
    for k in names:
        if _signature(left[k]) != _signature(right[k]):
            _check(allow_intervention and
                   _signature(left[k], _INTERVENTIONS) == _signature(right[k], _INTERVENTIONS),
                   'Unmatched spec for '+k)
            differences[k] = {field: dict(base=left[k].get(field), candidate=right[k].get(field),
                                          base_present=field in left[k], candidate_present=field in right[k])
                              for field in _INTERVENTIONS
                              if _signature({field: left[k][field]} if field in left[k] else {}) !=
                              _signature({field: right[k][field]} if field in right[k] else {})}

    paired, sensitivity = _paired(a, b, indices, max_seconds, bootstrap, seed)
    overall = _subgroup(a, b, max_seconds)
    by_seed, by_medium = {}, {}
    for i, key in enumerate(cs):
        j = 0 if fixed else i
        by_seed[key] = _subgroup({k: x[j] for k, x in a.items()}, {k: x[i] for k, x in b.items()},
                                 max_seconds)
    media = np.array([left[k]['medium'] for k in names])
    for medium in sorted(set(media.tolist())):
        mask = media == medium
        by_medium[medium] = _subgroup({k: x[:, mask] for k, x in a.items()},
                                      {k: x[:, mask] for k, x in b.items()}, max_seconds)

    warnings = [
        'Empirical paired percentile intervals only. No rare-event safety or confirmatory decision.',
        'Diagnostics use jointly observed pairs. Missing measurements can depend on failure.',
        'Pose is the trial peak. RMSE is the mean of available per-trial truth RMSEs, not distance weighted.',
        'Intervention rate includes motor limits outside locks per 100 Hz step. Combined excludes motor limits.',
        'No CI when any resample has an undefined denominator or both dimensions are singletons.',
    ]
    if cluster is None:
        warnings.append('Assumes one independent cluster per supplied template. Check against the frozen roster.')
    if fixed:
        warnings.append('Singleton base stays fixed across training seeds. Never sum its repeated by_seed entries.')
    if len(cs) < 5 or len(labels) < 150:
        warnings.append('Small sample relative to V3 planning. Exploratory only. Singleton axes are fixed.')
    if len(ba) < len(bs) or len(ca) < len(cs):
        warnings.append('Some actor IDs unavailable. Independence of training seeds requires external verification.')
    if sa | sb != {'full'}:
        warnings.append('Full-cycle scope unconfirmed or partial. Do not infer full-cycle performance.')
    if differences:
        warnings.append('Explicit goal/disable intervention contrast. This cannot isolate a training update.')
    if any(r['missing_seconds'] for r in (overall['base'], overall['candidate'])):
        warnings.append('Missing runs retained as failures at full Tmax. Actual occupancy unknown.')
    if any(r['overrun_count'] for r in (overall['base'], overall['candidate'])):
        warnings.append('Overruns retain actual elapsed time. Failed trials still cost one Tmax in Qeff.')
    if any(r['missing_received_kg'] for r in (overall['base'], overall['candidate'])):
        warnings.append('Only measured receipts appear in known_received_kg. Unobserved mass is not zero.')
    if any(r['passed'] in (0, r['n']) for r in (overall['base'], overall['candidate'])):
        warnings.append('Boundary success rates can yield degenerate bootstrap intervals.')
    design = dict(base_seeds=bs, candidate_seeds=cs, base_actors=ba, candidate_actors=ca,
                  fixed_base=fixed, templates=names, clusters=dict(groups), n_clusters=len(labels),
                  paired_cells=len(cs)*len(names), scope=next(iter(sa | sb), None),
                  max_seconds=max_seconds, bootstrap=bootstrap, seed=seed,
                  allow_intervention=allow_intervention, interventions=differences,
                  resampling='Paired training seeds crossed with entire template clusters',
                  sensitivity='Scale failure time only. Success classifications unchanged.',
                  direction='candidate minus base. Ratios are candidate divided by base.')
    return dict(design=design, base=overall['base'], candidate=overall['candidate'],
                cells=overall['cells'], paired=paired, sensitivity=sensitivity,
                by_seed=by_seed, by_medium=by_medium, warnings=warnings)
