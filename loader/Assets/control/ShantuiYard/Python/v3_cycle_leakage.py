"""Offline, paired V3 material-blinding diagnostics. One template, two runs.

Use the same frozen program, site, actor, noise and assignment within a pair.
Call separately for each ordered pair of media and each controller. The caller
must still audit replay, ownership and task acceptance. Here the shadow tensors
are the recorded interface, the receipts are physical, and kg is a measurement.
"""
from collections.abc import Mapping
from hashlib import sha256
import json
from math import exp, lgamma, log, log1p
from pathlib import Path

import numpy as np

from v3_cycle_audit import _read
from v3_cycle_material import _COMMAND, _DETAIL, _file, _first, _rows, _snapshot, _trial, _window, verify
from v3_cycle_reference import TEACHER, _inventory
from v3_cycle_run import digest, plan, trial
from v3_trace import check
from v3_validate import paired_probe


_WINDOWS = (25, 50, 100)  # 100 Hz physics steps
_MIN_FOLDS = 4
_MIN_CI = 8


def _load(prefix):
    """Join native, actuator, dispatch and shadow clocks. No filtering on success."""
    prefix = Path(prefix)
    if Path(str(prefix)+'.tar.xz').exists():
        from v3_cycle_archive import open_prefix
        with open_prefix(prefix.parent, prefix.name) as raw:
            return _load(raw)
    t = _trial(prefix)
    teacher = t['action'] is None
    actor = None if teacher else t['identity'][1]
    sample = None if teacher or t['identity'][2] == -1 else t['identity'][2]
    meta = dict(teacher=teacher, nominal=t['identity'][0], actor=actor, code=None, scope='full')
    manifest = prefix.parent/'protocol.json'
    run = json.loads(_file(prefix, 'run.json').read_text())
    if manifest.exists():
        p = json.loads(manifest.read_text())
        spec = p['trials'][prefix.name]
        check(run['name'] == prefix.name and run['protocol_sha256'] == digest(manifest) and
              p['teacher'] is teacher and p['actor'] == actor and p['nominal'] == meta['nominal']
              and p['rate_hz'] == 20 and p['max_ticks'] == 15500 and p['scope'] in ('full', 'tail', 'cut'),
              'Wrong protocol, actor or clock')
        target = prefix.parent/f"plan_{spec['program']}.json"
        meta.update(code=sha256(json.dumps(p['code'], sort_keys=True).encode()).hexdigest(),
                    scope=p['scope'])
    else:
        # Early raw B0 pilots predate frozen batch manifests. Never infer the
        # medium from a route, file name, or the observations being tested.
        check(teacher and 'protocol_sha256' not in run and not run.get('disable') and
              run.get('goal') is None and run.get('sample') is None, 'Missing frozen protocol')
        spec = trial(run['program'], run['medium'], run['height'], run['seed'])
        target = _file(prefix, 'plan.json')
    meta.update(goal=spec['goal'], disable=spec['disable'])
    check(spec == trial(spec['program'], spec['medium'], spec['height'], spec['seed'],
                        sample=sample, spawn=spec['spawn'], disable=spec['disable'], goal=spec['goal'])
          and json.loads(target.read_text()) == plan(spec['program']), 'Changed assignment')
    if teacher:
        check(not meta['disable'] and meta['goal'] is None and meta['scope'] == 'full',
              'Unexpected reference intervention')
    else:
        with np.load(_file(prefix, 'shadow.npz'), allow_pickle=False) as z:
            check(np.array_equal(z['reset'], np.arange(len(t['obs'])) == 0),
                  'Expected one recurrent reset at episode start')
    step, rows, exe, truth, _, _ = _read(prefix, target)
    check(all(r['source'] == step['source'] and r['receiver'] == step['hopper'] and
              r['sensor_seed'] == spec['seed'] and
              all(abs(r[k]-v) < 1e-5 for k, v in zip(('start_x', 'start_y', 'start_yaw'), spec['spawn']))
              for r in truth), 'Changed physical site, seed or spawn')
    check(len(t['obs']) == (len(rows)+4)//5 and all(
        (r['supervisor']['teacher'] == TEACHER and 'travel' not in r) if teacher else
        (r['supervisor']['teacher'] == 'isolated-cycle-v1' and r['travel']['writer'] == 'cycle')
        for r in rows), 'Mixed control source or observation clock')
    v = verify(prefix, step['source'], spec['medium'], spec['height'])
    grid = _rows(prefix, 'medium.csv', _DETAIL)
    columns = ('height_m', 'x', 'z', 'compaction', 'occupancy')
    evidence = np.array([[float(r[k] or 0.) for k in columns] for r in grid]).reshape(-1, 20, len(columns))
    stages = {}
    for q in exe:
        stages.setdefault(q['stage'], int(q['tick']))
    inventory = _inventory(step, rows, truth)
    delivery = {key: inventory[key] for key in ('payload_kg', 'kg', 'receipt_gain_kg', 'particles_kg')}
    # Conservatively exclude even a sub-newton response, a loaded shovel, or
    # valid penetration with zero amplitude. Keep the original 1 N clock too.
    t.update(meta=meta, spec=spec, material=v, evidence=evidence, stages=stages,
             delivery=delivery, terminal=exe[-1]['stage'],
             marker=_first((t['force'][:, 4:] > 0.).any(axis=1)))
    return t


def _geometry(a, b):
    """Compare both heaps and both aprons. Settling is a physical covariate."""
    va, vb = a['material'], b['material']
    out = dict(approach_ticks=[va['approach_tick'], vb['approach_tick']],
               other_media=[va['other_medium'], vb['other_medium']],
               density_kg_m3=[va['density'], vb['density']], same_density=va['density'] == vb['density'])
    for i, name in enumerate(('initial', 'approach')):
        out[name] = None
        if min(len(t['evidence']) for t in (a, b)) > i:
            gap = np.abs(a['evidence'][i] - b['evidence'][i]).max(axis=0)
            fields = ('height_gap_m', 'x_gap_m', 'z_gap_m', 'compaction_gap', 'occupancy_gap')
            out[name] = dict(zip(fields, gap.tolist()))
    out['exact'] = bool(out['approach'] and va['approach_tick'] == vb['approach_tick'] and
                        not any(out['initial'].values()) and not any(out['approach'].values()))
    return out


def _difference(a, b):
    return {k: b[k]-v if v is not None and b[k] is not None else None for k, v in a.items()}


def _compare(a, b):
    return dict(a=a, b=b, b_minus_a=_difference(a, b))


def _clock(t):
    onset = t['onset']
    events = dict(native_tick=onset, cut_tick=t['cut'], active_tick=t['active'],
                  breakout_tick=t['stages'].get('Breakout'), verify_tick=t['stages'].get('Verify'))
    for name in ('cut', 'active', 'breakout'):
        tick = events[name+'_tick']
        events[name+'_after_native_s'] = None if None in (tick, onset) else (tick-onset)/100.
    return events


def _goals(t):
    # The head produces placeholders when x[120] is false. Never carry a
    # previous valid value across an inactive decision.
    out = {}
    for k in (0, *_WINDOWS):
        r = _snapshot(t, t['active'], k)
        for field in ('goal_m', 'prediction_m', 'observed_lip_now_m'):
            out[f'{k*10}ms_{field}'] = r[field] if r is not None else None
        if k:
            x, y = out['0ms_goal_m'], out[f'{k*10}ms_goal_m']
            out[f'{k*10}ms_goal_change_m'] = None if None in (x, y) else y-x
    return out


def _onset_forces(t):
    k = t['onset']
    r = t['force'][k] if k is not None else None
    return {name: float(r[j]) if r is not None and (j != 10 or r[9]) else None
            for j, name in ((4, 'contact_n'), (5, 'separation_n'), (6, 'deformation_n'),
                            (10, 'penetration_n'))}


def _features(t, i):
    """One 480-D example per run. Only actor inputs, no event or duration fields."""
    x = t['obs'][i:i+20].astype(float)
    return np.concatenate((x[-1], x.mean(axis=0), x.std(axis=0)))


def _response(t, width, start=None):
    if start is None:
        start = t['onset']
    result = _window(dict(t, onset=start), width)
    # Do not compare means taken over different subsets of a requested window.
    if result['penetration_samples'] != width:
        result['penetration_mean_n'] = None
    mean = t['cmd'][start:start+width].mean(axis=0)
    result.update(zip(('mean_'+k for k in _COMMAND), mean.tolist()))
    return result


def _pair(a, b):
    check(a['scene'] == b['scene'] and a['identity'] == b['identity'] and a['meta'] == b['meta']
          and a['spec']['medium'] != b['spec']['medium'] and
          _without_medium(a) == _without_medium(b), 'Not a matched material-only pair')
    geom = _geometry(a, b)
    n = min(len(t['cmd']) for t in (a, b))
    delta = np.abs(a['cmd'][:n] - b['cmd'][:n])
    first_cmd = _first((delta > 0.).any(axis=1))
    common = n if first_cmd is None else first_cmd
    markers = [a['marker'], b['marker']]
    pre = min(markers) if None not in markers else None
    d = None if pre is None else (pre+4)//5
    check(not d or d <= min(len(a['obs']), len(b['obs'])), 'Missing pre-contact decisions')
    size = min(len(a['obs']), len(b['obs']))
    diff = np.abs(a['obs'][:size].astype(float)-b['obs'][:size])
    first = _first((diff > 0.).any(axis=1))
    prefix = dict(first_native_markers=markers, prefix_ticks=pre, prefix_decisions=d,
                  first_input_difference=None if first is None else 5*first,
                  first_receipt_difference=first_cmd, identical_receipt_ticks=common,
                  input_max_abs=None, input_columns=None, receipt_max_abs=None,
                  identical_inputs=None, identical_actions=None, identical_receipts=None)
    if d:
        peak = diff[:d].max(axis=0)
        prefix.update(input_max_abs=float(peak.max()), input_columns=np.flatnonzero(peak).tolist(),
                      receipt_max_abs=delta[:pre].max(axis=0).tolist(),
                      identical_inputs=bool(not peak.any()), identical_receipts=common >= pre)
        if a['action'] is not None:
            prefix.update(identical_actions=np.array_equal(a['action'][:d], b['action'][:d]))
    onsets = [a['onset'], b['onset']]
    later = None if None in onsets else max(onsets)
    aligned = bool(geom['exact'] and pre and geom['approach_ticks'][0] < pre and
                   prefix['identical_inputs'] and prefix['identical_receipts'] and
                   prefix['identical_actions'] is not False and later is not None and common >= later)
    fixed = None if later is None else max(0, common-later)
    prefix.update(fixed_post_onset_s=None if fixed is None else fixed/100.,
                  matched_at_native_onset=aligned and onsets[0] == onsets[1])
    # Closed-loop windows align to each arm's own first 1 N response. Fixed
    # windows instead compare the same clock, after BOTH arms have responded.
    closed_ms, fixed_ms = {}, {}
    for width in _WINDOWS:
        key = str(width*10)
        closed_ms[key] = fixed_ms[key] = None
        if later is not None and all(t['onset']+width < len(t['force']) for t in (a, b)):
            closed_ms[key] = _compare(*(_response(t, width) for t in (a, b)))
        if aligned and width <= fixed:
            fixed_ms[key] = _compare(*(_response(t, width, later) for t in (a, b)))
    info = dict(assignment=_without_medium(a), geometry=geom, prefix=prefix,
                terminal=[a['terminal'], b['terminal']], timing=_compare(_clock(a), _clock(b)),
                onset_forces=_compare(_onset_forces(a), _onset_forces(b)),
                goals=_compare(_goals(a), _goals(b)), delivery=_compare(a['delivery'], b['delivery']),
                closed_loop_ms=closed_ms, fixed_command_ms=fixed_ms)
    # Use the same absolute ticks. Different transition times must not create
    # different features from two otherwise identical input histories.
    probes = [t['stages'].get('Probe') for t in (a, b)]
    prefix.update(probe_ticks=probes, feature_ticks=None)
    if pre and None not in probes:
        i = max(probes)//5 + 1  # Both receipts are now known.
        if (i+19)*5 < pre:
            prefix['feature_ticks'] = [5*i, 5*(i+19)]
            return info, [_features(t, i) for t in (a, b)]
    return info, None


def _without_medium(t):
    return {k: v for k, v in t['spec'].items() if k != 'medium'}


def _mismatch_upper(k, n):
    """One-sided 95% Clopper-Pearson bound on P(unequal prefix)."""
    if not n:
        return None
    if k == n:
        return 1.
    lo, hi = 0., 1.
    coeff = [lgamma(n+1)-lgamma(j+1)-lgamma(n-j+1) for j in range(k+1)]
    for _ in range(52):
        p = (lo+hi)/2
        cdf = sum(exp(c+j*log(p)+(n-j)*log1p(-p)) for j, c in enumerate(coeff))
        if cdf > .05:
            lo = p
        else:
            hi = p
    return hi


def _interval(values, bootstrap, rng):
    if len(values) < _MIN_CI or not bootstrap or np.ptp(values) == 0.:
        return None
    x = np.asarray(values)
    draws = rng.choice(x, (bootstrap, len(x))).mean(axis=1)
    return np.quantile(draws, [.025, .975]).tolist()


def _leakage(reports, features, bootstrap, rng):
    known = {k: v['prefix'] for k, v in reports.items() if v['prefix']['prefix_decisions']}
    n = len(known)
    different = sum(not p['identical_inputs'] for p in known.values())
    # A deterministic readout cannot classify both members of an identical
    # opposite-label pair correctly. This bound is simultaneous over readouts
    # and needs no independence of overlapping leave-one-template-out folds.
    upper = _mismatch_upper(different, n)
    ids = list(features)
    results = {}
    if len(ids) >= _MIN_FOLDS:
        results = paired_probe(list(features.values()), [[-1, 1]]*len(ids))
    probes = {}
    for method in ('linear', 'rbf'):
        r = results.get(method)
        probes[method] = dict(balanced_accuracy=r['balanced_accuracy'] if r else None,
                              by_template=dict(zip(ids, r['by_pair'])) if r else None,
                              descriptive_ci95=_interval(r['by_pair'], bootstrap, rng) if r else None)
    return dict(prefix_pairs=n, missing_prefix_pairs=len(reports)-n,
                decisions=sum(p['prefix_decisions'] for p in known.values()),
                identical_input_pairs=n-different,
                identical_receipt_pairs=sum(p['identical_receipts'] for p in known.values()),
                indistinguishable_on_observed_prefixes=(different == 0 if n else None),
                observed_ba_ceiling=.5+.5*different/n if n else None,
                iid_ba_upper95=None if upper is None else .5+.5*upper,
                probe_pairs=len(ids), omitted_templates=sorted(set(reports)-set(ids)),
                probes=probes)


def _summary(records, bootstrap, rng):
    valid = [r for r in records if r is not None]
    fields = {}
    if valid:
        for key in valid[0]['a']:
            z = [r for r in valid if r['b_minus_a'][key] is not None]
            values = [r['b_minus_a'][key] for r in z]
            fields[key] = dict(n=len(z), missing=len(records)-len(z),
                               mean_a=float(np.mean([r['a'][key] for r in z])) if z else None,
                               mean_b=float(np.mean([r['b'][key] for r in z])) if z else None,
                               mean_b_minus_a=float(np.mean(values)) if z else None,
                               ci95=_interval(values, bootstrap, rng))
    return dict(pairs=len(valid), missing=len(records)-len(valid), metrics=fields or None)


def analyze(pairs, *, bootstrap=5000, seed=4105):
    """Return a strict-JSON diagnostic for {template: (expanded_prefix_a, prefix_b)}.

    Differences are B minus A. Do not mix policies, interventions, ordered
    material contrasts or duplicate physical draws. Each verified archive is
    expanded separately. Small or truncated subsets stay explicit in the denominator.
    """
    check(isinstance(pairs, Mapping) and pairs and all(isinstance(k, str) and k.strip() for k in pairs)
          and type(bootstrap) is int and bootstrap >= 0 and type(seed) is int and seed >= 0,
          'Expected named pairs and nonnegative bootstrap and seed')
    reports, features, draws = {}, {}, set()
    controller = media = None
    for key in sorted(pairs):
        item = pairs[key]
        check(isinstance(item, (tuple, list)) and len(item) == 2, 'Expected two prefixes per template')
        a, b = map(_load, item)
        contrast = [a['material']['medium'], b['material']['medium']]
        if controller is None:
            controller, media = a['meta'], contrast
        check(controller == a['meta'] and media == contrast, 'Mixed controllers or material contrasts')
        draw = (a['scene'], tuple(a['evidence'][0, :, 0]))
        check(draw not in draws, 'Repeated physical template')
        draws.add(draw)
        reports[key], x = _pair(a, b)
        if x is not None:
            features[key] = x
    rng = np.random.default_rng(seed)
    leakage = _leakage(reports, features, bootstrap, rng)
    summary = {name: _summary([r[name] for r in reports.values()], bootstrap, rng)
               for name in ('timing', 'onset_forces', 'goals', 'delivery')}
    for name in ('closed_loop_ms', 'fixed_command_ms'):
        summary[name] = {str(k*10): _summary([r[name][str(k*10)] for r in reports.values()],
                                             bootstrap, rng) for k in _WINDOWS}
    return dict(format='v3-cycle-leakage-v1', controller=controller, media=media,
                templates=len(reports),
                geometry_exact_pairs=sum(r['geometry']['exact'] for r in reports.values()),
                seed=seed, bootstrap=bootstrap, leakage=leakage, summary=summary, pairs=reports,
                notes=[
                    'B minus A. Physics ticks are 10 ms. Inputs are recorded every fifth tick, 160 columns.',
                    'Prefixes end before either arm registers force, shovel mass or valid penetration.',
                    'A matched pair of identical input histories forces balanced accuracy 0.5 on that pair '
                    'for a common deterministic readout. This is a statement about observed prefixes only.',
                    'iid_ba_upper95 transforms a binomial upper bound on mismatch frequency. It assumes '
                    'independent representative eligible templates. A fixed pilot cannot establish that.',
                    'Probes use last, mean and standard deviation over 20 decisions after both Probe '
                    'receipts. No durations, labels, contact times or outcomes are features.',
                    f'At least {_MIN_FOLDS} whole templates for leave-one-pair-out linear and RBF ridge. '
                    'Train-only scaling, ridge 0.01. Both arms always stay in the same fold.',
                    f'Bootstrap resamples whole pairs. No intervals for fewer than {_MIN_CI} pairs '
                    'or constant data. Probe intervals describe fixed held-out scores only.',
                    'Initial and approach grids sample 20 points each. Unequal settling may be physical. '
                    'Neither equality nor a score proves absence of other cues or identifies a causal pathway.',
                    'Fixed windows share the same clock after the later 1 N onset and exact receipts from '
                    'reset. Missing windows provide no equal-command comparison. Closed-loop and onset '
                    'differences are descriptive. The first response characterizes one instant only.',
                    'Penetration means require every sample valid. Mean receipts are speed (m/s), hinge '
                    'rate (rad/s), lift and curl (m). They are separate from the actor output.',
                    'Goals use the first active x[120] decision as origin. kg measures stable net '
                    'receiver gain regardless of task acceptance. Missing data may depend on failure.',
                    'A null controller code indicates an early B0 pilot without a frozen protocol.',
                ])
