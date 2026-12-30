"""Analyze the temporal lift experiment without changing the frozen study.

Keep the historical challenge set, loaded transfer, empty/posture regressions
and fresh assignments separate. A repeated seed does not certify a matched
physical history. Inclination/ground motion remain unobserved by the actor.
"""
import argparse
import csv
from itertools import zip_longest
from pathlib import Path

import numpy as np

from v3_collect import write
from v3_dataset import ACTION_SCALE
from v3_trace import check
from v3_travel_capacity import LIFT_FORCE
from v3_travel_data import TravelActor
from v3_travel_followup import summarize
from v3_travel_lift import ARMS, METHODS, ledger, lock
from v3_travel_lift_fit import causal_design, equilibrium_offset, fit, read
from v3_travel_report import csv_rows, posture_trace
from v3_travel_run import digest


def sections(r):
    return r['sections'] if 'sections' in r else {'haul' if r['spec']['course'] == 'haul' else 'empty': r}


def active(r, n):
    mask = np.zeros(n, dtype=bool)
    for row in sections(r).values():
        start, end = row['t0'], row['t1']
        check(0 <= start <= end < 5*n and start % 5 == 0, 'Invalid decision window')
        mask[start//5:end//5+1] = True
    return mask


def first(mask):
    hits = np.flatnonzero(mask)
    return int(hits[0]) if len(hits) else None


def mismatch(a, b):
    """Length mismatches count as first differences at the shorter length."""
    n = min(len(a), len(b))
    k = first((a[:n] != b[:n]).reshape(n, -1).any(1)) if n else None
    return n if k is None and len(a) != len(b) else k


def decision(folder, key, row, parent, kernel, nominal):
    """Same-input replay. Only the active lift action may differ from the parent."""
    control = TravelActor(parent, digest(nominal), row['spec']['sample'])
    with np.load(folder/(key+'.shadow.npz'), allow_pickle=False) as a:
        x, u, mu = a['observation'], a['action'], a['mu']
    ref, mean = np.empty_like(u), np.empty_like(mu)
    for j, obs in enumerate(x):
        ref[j] = control.step(obs)
        mean[j] = control.mu
    other = [0, 1, 3]
    check(np.array_equal(u[:, other], ref[:, other]) and np.array_equal(mu[:, other], mean[:, other]),
          'Off-axis change on common observations')
    z = equilibrium_offset(causal_design(x), kernel)
    changed = u[:, 2] != ref[:, 2]
    check(not np.any((changed | (mu[:, 2] != mean[:, 2])) & (z == 0.)),
          'Action change with zero learned offset')
    enabled = active(row, len(x))
    decision_ticks = 5*np.arange(len(x))
    delta = (u[:, 2].astype(float)-ref[:, 2])*1000.*ACTION_SCALE[2]
    return x, u, z, delta, dict(decisions=int(enabled.sum()), lifted=int(sum(enabled & changed)),
                                peak_offset_mm=float(np.max(z[enabled])),
                                max_proposal_change_mm=float(abs(delta[enabled]).max()),
                                first_changed=first_tick(decision_ticks, enabled & changed))


def first_tick(ticks, mask):
    i = first(mask)
    return None if i is None else int(ticks[i])


def stroke(folder, key, row, offset, delta, label):
    """Use unmodified reference strokes and k-1 receipts for both variants."""
    ticks, error, target, tracking, force = posture_trace(folder, key, row)
    ii = ticks[ticks % 5 == 0]//5
    left, right = error.min(0), error.max(0)
    k = int(abs(error[:, 0]).argmax())
    touched = force[:, :2] >= LIFT_FORCE-1.
    both = touched.all(1)
    rise = offset[ii]
    adjustments = delta[ii]
    # A descriptive quiescent subset: no changed lift output during the
    # preceding 0.8 s. Do not use this post-treatment subset for ranking.
    muted = np.convolve((delta != 0).astype(int), np.ones(17, int))[:len(delta)] == 0
    quiet = muted[(ticks-1)//5]
    rec = row['recovery'] or {}
    return dict(window=label, start=int(ticks[0]), end=int(ticks[-1]), frames=len(ticks),
                decisions=len(ii), lifted=int(np.count_nonzero(adjustments)),
                peak_offset_mm=float(rise.max()), max_proposal_change_mm=float(abs(adjustments).max()),
                first_changed=first_tick(5*ii, adjustments != 0), activated=int((rise > 0.).sum()),
                over_2mm=int((abs(error[:, 0]) > 2.).sum()), peak_tick=int(ticks[k]),
                onset=first_tick(ticks, abs(error[:, 0]) > 2.), signed_peak_mm=float(error[k, 0]),
                target_at_peak_mm=float(target[k, 0]), tracking_at_peak_mm=float(tracking[k, 0]),
                target_peak_mm=float(abs(target[:, 0]).max()), tracking_peak_mm=float(abs(tracking[:, 0]).max()),
                min_mm=float(left[0]), max_mm=float(right[0]), lift_mm=row['carry_peak_mm'][0],
                tilt_mm=row['carry_peak_mm'][1], rms_mm=row['carry_rms_mm'][0],
                lift_end_mm=row['carry_end_mm'][0], tilt_end_mm=row['carry_end_mm'][1],
                lift_tail_rms=row['final_third_rms_mm'][0], quiet_frames=int(quiet.sum()),
                quiet_rms_mm=float(np.mean(error[quiet, 0]**2)**.5) if quiet.any() else None,
                both=int(both.sum()), touched=int(touched.any(1).sum()), first_both=first_tick(ticks, both),
                peak_force_n=float(force[:, :2].max()), recovery_s=rec.get('stable_2mm_s'),
                recovery_ok=rec.get('met_probe'), rear_mm=row['spatial_rmse'][0]*1000.,
                truth_stops_ok=row['truth_stops_ok'], pass_window=row['passed'],
                outside=row['drive']['with_motor_outside'])


def file_difference(a, b, *, skip=0):
    with a.open('rb') as f, b.open('rb') as g:
        for n, (u, v) in enumerate(zip_longest(f, g)):
            if u != v:
                check(n >= skip, 'Header mismatch')
                return n-skip
    return None


def compare(a, b, key, base, treated):
    """Match through the earliest active action divergence, retaining every pair.

    The 100 Hz pre-control stream may differ on the divergence row because
    it also includes the accepted action. All earlier rows must be identical,
    and the 160-vector at the decision must still be identical.
    """
    check(base['spec'] == treated['spec'], 'Unpaired treatments')
    with np.load(a/(key+'.shadow.npz')) as left, np.load(b/(key+'.shadow.npz')) as right:
        x0, x1, u0, u1 = (left['observation'], right['observation'], left['action'], right['action'])
    q0, q1 = active(base, len(x0)), active(treated, len(x1))
    n = min(len(x0), len(x1))
    obs = mismatch(x0, x1)
    ownership = mismatch(q0, q1)
    diff = (u0[:n] != u1[:n]) & (q0[:n] & q1[:n])[:, None]
    ix = first(diff.any(1))
    axes = ''.join(str(k) for k in np.flatnonzero(diff[ix])) if ix is not None else ''
    signals = {}
    for ext, skip in (('obs.jsonl', 0), ('exec.csv', 1), ('drive.csv', 1)):
        filename = key+'.'+ext
        signals[ext] = file_difference(a/filename, b/filename, skip=skip)
    truth = None
    with (a/(key+'.csv')).open() as f, (b/(key+'.csv')).open() as g:
        for v, w in zip_longest(csv.DictReader(f), csv.DictReader(g)):
            if v != w:
                truth = min(int(item['tick']) for item in (v, w) if item)
                break
    same = all(x is None for x in [*signals.values(), obs, ownership, ix, truth])
    matched = bool(ix is not None and axes == '2' and (obs is None or obs > ix)
                   and (ownership is None or ownership > ix)
                   and all(k is None or k >= 5*ix for k in [*signals.values(), truth]))
    return dict(first_input=None if obs is None else 5*obs, first_action=None if ix is None else 5*ix,
                first_ownership=None if ownership is None else 5*ownership, axes=axes,
                first_raw=signals['obs.jsonl'], first_execution=signals['exec.csv'],
                first_drive=signals['drive.csv'], first_truth=truth, matched_change=matched, same=same)


def metadata(folder, key, entry, row):
    _, group, arm, *rest = folder.split('/')
    if group == 'regression':
        arm, rest = 'trained', [arm]
    return dict(group=group, arm=arm, method=entry['method'], scope=rest[0], key=key, path=folder,
                parent=entry['parent'], source=entry['source'], spec=row['spec']['course'],
                sensor=row['spec']['seed'], action_seed=row['spec']['sample'],
                height=row['spec']['height'] if row['spec']['fixture'] != 'empty' else None,
                program=row['spec']['program'], material=row['material'])


def outcome(row):
    hauling = sections(row).get('haul')
    payload = ((row['dispatch'] or {}).get('cycles') or [{}])[0]
    return dict(passed=row['passed'], physical=row['physical_passed'], exit=row['unity_exit'],
                final=row['final'], reason=row['reason'], steps=row['steps'],
                command_replay_error=row['command_replay_error'],
                combined=row['drive']['combined'], outside=row['drive']['combined_outside'],
                guard=row['drive']['drive_guard'], limited=row['drive']['motor_limit_any'],
                motor_outside=row['drive']['with_motor_outside'],
                kg=payload.get('carried_kg'), received_kg=payload.get('scale_gain_kg'),
                lift_mm=hauling['carry_peak_mm'][0] if hauling else None,
                tilt_mm=hauling['carry_peak_mm'][1] if hauling else None)


def comparison(root, meta, row, anchor):
    """Report the zero-pair and all changes, irrespective of first divergence."""
    key = meta['key']
    origin = read(root/anchor/'evaluation.json')[key]
    a = outcome(origin)
    b = outcome(row)
    hist = compare(root/anchor, root/meta['path'], key, origin, row)
    fields = ('passed', 'physical', 'exit', 'outside', 'guard', 'limited', 'motor_outside',
              'kg', 'received_kg', 'lift_mm', 'tilt_mm')
    return dict(**meta, anchor=anchor, **hist, **{'base_'+k:a[k] for k in fields},
                **{'new_'+k:b[k] for k in fields})


def aggregate(missions, windows, pairs):
    ordinary = [x for x in missions if not x['spec'].startswith('pose')]
    haul = [x for x in windows if x['window'] == 'haul']
    judged = [x for x in pairs if not x['spec'].startswith('pose')]
    def total(data, k):
        return sum(r[k] for r in data)
    def largest(k):
        return max((r[k] for r in haul), default=None)
    return dict(n=len(missions), ordinary=len(ordinary), passed=total(ordinary, 'passed'),
                physical=total(ordinary, 'physical'), steps=total(ordinary, 'steps'),
                outside=total(ordinary, 'outside'), motor_outside=total(ordinary, 'motor_outside'),
                guard=total(ordinary, 'guard'), limited=total(ordinary, 'limited'),
                activations=sum(x['lifted'] > 0 for x in ordinary), modified=total(ordinary, 'lifted'),
                poses=sum(bool(r['recovery_ok']) for r in windows), hauled=len(haul),
                over=sum(r['lift_mm'] > 2. for r in haul), over_frames=total(haul, 'over_2mm'),
                both=total(haul, 'both'), touched=total(haul, 'touched'),
                worst=largest('lift_mm'), min_mm=min((r['min_mm'] for r in haul), default=None),
                max_mm=largest('max_mm'), target=largest('target_peak_mm'), tilt=largest('tilt_mm'),
                rms=float(np.mean([r['rms_mm'] for r in haul])) if haul else None,
                paired=len(judged), identical=total(judged, 'same'), matched=total(judged, 'matched_change'),
                recovered=sum(r['new_physical'] and not r['base_physical'] for r in judged),
                lost=sum(r['base_physical'] and not r['new_physical'] for r in judged))


def report(root, nominal, output):
    entries = lock(root, nominal, measure=True)
    check(fit(root) == read(root/'lift/fit.json'), 'Different temporal calibration')
    episodes, windows, pairs, controls = [], [], [], []
    scores = {}
    for name, entry in entries.items():
        folder = root/name
        parent = root/entry['parent']/'actor.npz'
        with np.load(root/entry['model']/'actor.npz', allow_pickle=False) as weights:
            kernel = weights['lift_kernel']
        rows = ledger(root, name, entry)
        for key, row in rows.items():
            meta = metadata(name, key, entry, row)
            _, _, offset, delta, frame = decision(folder, key, row, parent, kernel, nominal)
            episodes.append(dict(**meta, **outcome(row), **frame))
            for label, target in sections(row).items():
                windows.append(dict(**meta, **stroke(folder, key, target, offset, delta, label)))
            if meta['arm'] != 'zero':
                anchor = (entry['source'] if meta['group'] == 'regression' else
                          'lift/'+meta['group']+'/zero/'+meta['scope'])
                pairs.append(comparison(root, meta, row, anchor))
            elif entry['source']:
                controls.append(comparison(root, meta, row, entry['source']))
        if name.startswith(('lift/test/', 'lift/regression/')):
            scores[name] = summarize(rows, entry['role'] == 'circuit')
    summary = {}
    for study, methods in [('development', METHODS), ('known', ARMS), ('regression', ('trained',)),
                           ('test', ARMS)]:
        for arm in methods:
            def select(data):
                return [r for r in data if r['group'] == study and r['arm'] == arm]
            summary[study+'/'+arm] = aggregate(select(episodes), select(windows), select(pairs))
    check(len(episodes) == 256 and len(pairs) == 160 and len(controls) == 24, 'Incomplete study')
    output.mkdir(exist_ok=False)
    write(output/'summary.json', dict(totals=summary, scores=scores))
    for k, data in [('missions', episodes), ('windows', windows), ('pairs', pairs), ('controls', controls)]:
        csv_rows(output/(k+'.csv'), data)


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('root', type=Path)
    cli.add_argument('nominal', type=Path)
    cli.add_argument('output', type=Path)
    args = cli.parse_args()
    report(args.root, args.nominal, args.output)
