"""Offline, paired audit of the six *known* V3 loaded-curve regressions.

Run after v3_curve_study.py --check. The historical selection order below was
specified before opening candidate outputs. No new case can enter the ranking.
The 100 Hz state precedes its receipt. Shaft torque proximity is diagnostic,
not a recorded intervention or evidence about the unbounded actuator.
"""
import argparse
import csv
from dataclasses import replace
from itertools import zip_longest
import json
from pathlib import Path

import numpy as np

import v3_drive_audit as drive
from v3_collect import write
from v3_curve_study import ARMS, CURVE, HISTORY
from v3_trace import ACT, check, fingerprint
from v3_travel_capacity import LIFT_FORCE, force_mask, runs
from v3_travel_data import (SECTIONS, TravelActor, interventions, load, metrics, replay, windows)
from v3_travel_report import csv_rows

ORDER = ('early', 'half', 'slow', 'late', 'mix')
RULE = ('posture_failures', 'haul_failures', 'strict_failures', 'corrected_missions',
        'outside_steps', 'haul_steps_if_all_reached', 'arm_index')
# Raw Unity state columns. Exclude its contemporaneous command and next stage.
STATE = ('speed', 'wheel_speed', 'lift', 'curl', 'gamma', 'split', 'left_n', 'right_n',
         'curl_n', 'lip_x', 'lip_y', 'lip_z')
INPUT = ('obs', 'sensor_ticks', 'stage_pre', 'cycle_pre', 'path_pre', 'supervisor')


def read(path):
    return json.loads(path.read_text(encoding='utf-8'))


def first(ticks, mask):
    pos = np.flatnonzero(mask)
    return int(ticks[pos[0]]) if len(pos) else None


def difference(a, b, step=1):
    """Clock of the first unequal row, treating unequal lengths as divergence."""
    n = min(len(a), len(b))
    check(a.shape[1:] == b.shape[1:], 'Unmatched field dimensions')
    if n:
        bad = np.flatnonzero((a[:n] != b[:n]).reshape(n, -1).any(1))
        if len(bad):
            return int(bad[0])*step
    return n*step if len(a) != len(b) else None


def compare(a, b):
    """Compare independent paths. Equality through the issued-action frame
    includes the pre-action state, never its *new* receipt or drive target.
    """
    def axis(x, y, k):
        if k is None or k >= min(len(x), len(y)):
            return ''
        return ','.join(name for name, u, v in zip(ACT, x[k], y[k]) if u != v)

    k = difference(a.sent, b.sent)
    loc = difference(a.shadow['observation'], b.shadow['observation'], 5)
    owner = difference(a.ticks, b.ticks)
    if owner is not None:
        owner = min(int(v[owner]) for v in (a.ticks, b.ticks) if owner < len(v))
    shared = np.intersect1d(a.ticks[a.ticks % 5 == 0], b.ticks[b.ticks % 5 == 0])
    ua, ub = a.shadow['action'], b.shadow['action']
    changed = first(shared, (ua[shared//5] != ub[shared//5]).any(1))
    newer = axis(ua, ub, None if changed is None else changed//5)
    actual = axis(a.sent, b.sent, k)
    pre = next((j for j, (u, v) in enumerate(zip(a.rows, b.rows))
                if any(u[field] != v[field] for field in INPUT)), None)
    if pre is None and len(a.rows) != len(b.rows):
        pre = min(len(a.rows), len(b.rows))
    physical = difference(a.physics, b.physics)
    motor = difference(a.electric, b.electric)
    # The decimated recorder also captures the rear pose, which is absent
    # from .exec.csv. Its post-action stage must never enter this comparison.
    pose = next((int(min(s['tick'] for s in (u, v) if s is not None))
                 for u, v in zip_longest(a.truth, b.truth)
                 if u is None or v is None or any(u[f] != v[f] for f in ('tick', 'x', 'y', 'yaw'))), None)
    same = all(t is None for t in (k, changed, loc, physical, pre, motor, owner, pose))
    # A different bit of physics in the prefix disqualifies a matched change
    # even if sampled policy states on the 20 Hz grid happened to coincide.
    matched = bool(k is not None and changed is not None and changed <= k
                   and newer == actual == 'speed' and k in a.ticks and k in b.ticks
                   and (motor is None or motor >= k)
                   and all(i is None or i > k for i in (loc, physical, pre, owner, pose)))
    both = k is not None and k < min(len(a.sent), len(b.sent))
    return dict(first_action=changed, first_action_axes=newer, first_receipt=k,
                first_receipt_axes=actual, first_input_160=loc, first_sensing=pre,
                first_physics=physical, first_drive=motor, first_ownership=owner, first_rear_pose=pose,
                parent_receipt_mps=float(a.sent[k, 0]) if both else None,
                candidate_receipt_mps=float(b.sent[k, 0]) if both else None,
                matched_speed=matched, identical=same)


def paired(a, b, old, new):
    """Keep even unmatched pairs. Do not assign an event lead to mismatches."""
    check(old['name'] == new['name'] and a.spec == b.spec, 'Unpaired historical trial')
    rec = compare(a, b)
    onset = old.get('first_exceeded')
    lead = onset-rec['first_receipt'] if rec['matched_speed'] and onset is not None else None
    rec.update(name=new['name'], arm=new['arm'], parent_onset=onset,
               lead_to_parent_excess_steps=lead,
               parent_pass=old['strict'], candidate_pass=new['strict'])
    for k in ('lift_mm', 'curl_mm', 'both_steps', 'outside', 'bend_median_mps', 'received_kg'):
        rec['delta_'+k] = (new[k]-old[k] if new.get(k) is not None and old.get(k) is not None else None)
    rec['delta_haul_seconds'] = (.01*(new['haul_steps']-old['haul_steps'])
                                 if new['reached'] and old['reached'] else None)
    return rec


def raw_streams(folder, key, e):
    """Load raw physical states and the complete electrical rows for matching."""
    def table(suffix, columns):
        with (folder/(key+suffix)).open(newline='') as f:
            reader = csv.reader(f)
            header = next(reader)
            idx = [header.index(k) for k in columns]
            x = np.asarray([[float(row[i]) for i in idx] for row in reader])
        check(np.isfinite(x).all() and np.array_equal(x[:, 0], np.arange(len(x))),
              'Out of sequence or nonfinite '+suffix)
        return x[:, 1:]

    e.physics = table('.exec.csv', ('tick', *STATE))
    e.electric = table('.drive.csv', drive.FIELDS)
    n = len(e.sent)
    check(len(e.physics) == n+1 and len(e.electric) == n and
          np.array_equal(e.physics[:, :2], e.physical_speed), 'Changed physical clock')


def transfer(e, row, part):
    """An uncompleted leg cannot earn a shorter time or a clean posture."""
    t = e.ticks
    incoming = e.indices == 1
    remaining = 30.*e.shadow['observation'][t//5, 68]
    carry = ~incoming | (remaining >= 5.)
    check(carry[0] and not (np.diff(carry.astype(int)) > 0).any(), 'Disjoint carry interval')
    frames = t[carry]
    strokes = np.asarray([[e.rows[k]['obs'][f] for f in ('lift', 'curl')] for k in frames])
    z = (strokes-[.070, .112])*1000.
    peak = np.abs(z).max(0)
    check(np.allclose(peak, row['carry_peak_mm'], atol=1.e-8, rtol=0.)
          and np.max(np.abs(e.physics[frames, 2:4]-strokes)) < 1.e-6, 'Carry evidence mismatch')
    valid = bool(incoming.any() and (incoming & carry).any() and (~carry).any())
    posture = bool(valid and max(peak) <= 2.)
    legs = row['legs']
    reached = bool(len(legs) == 2 and all(e.rows[l['tick']]['travel'].get('arrived') for l in legs))
    stops = sum(l['passed'] and l['truth_stable'] for l in legs)
    rmse = row['spatial_rmse'][0]
    part.update(haul_steps=len(t), haul_seconds=.01*len(t), reached=reached, haul_stops=stops,
                rear_rmse_mm=1000.*rmse,
                posture_pass=posture, haul_pass=bool(posture and reached and stops == 2 and rmse <= .15),
                haul_outside=row['drive']['with_motor_outside'], haul_start=int(t[0]),
                haul_end=int(t[-1]), carry_steps=len(frames), carry_complete=valid,
                lift_mm=float(peak[0]), curl_mm=float(peak[1]),
                exceedance_steps=int((abs(z).max(1) > 2.).sum()),
                first_exceeded=first(frames, abs(z).max(1) > 2.))
    return impacts(e, frames, z[:, 0], part)


def impacts(e, ticks, lift, part):
    """Retain every bilateral torque ceiling run, including non-failing ones."""
    p = e.physics
    forces = force_mask(p[ticks, 6:9])
    both = forces[:, :2].all(1)
    measured = p[ticks, 2]
    target = 1000.*(e.sent[ticks-1, 2]-.070)
    j = int(abs(lift).argmax())
    k = int(ticks[j])
    incoming = e.indices[:len(ticks)] == 1
    forward = ticks[incoming]
    bend = forward[abs(.415*e.shadow['observation'][forward//5, 4]) >= .33]
    def maximum(x):
        return float(x.max(initial=0.)) if len(x) else None
    # Travel impact statistics are based on the true vehicle and bucket, not
    # the controller's estimated speed. Keep both distinct in the output.
    part.update(peak_tick=k, signed_peak_mm=float(lift[j]), min_mm=float(lift.min()),
                max_mm=float(lift.max()), target_at_peak_mm=float(target[j]),
                best_fixed_shift_error_mm=.5*float(np.ptp(lift)),
                tracking_at_peak_mm=float(lift[j]-target[j]), peak_both=bool(both[j]),
                tracking_peak_mm=float(abs(lift-target).max()),
                both_steps=int(both.sum()), both_start=first(ticks, both),
                any_lift_limit_steps=int(forces[:, :2].any(1).sum()),
                lift_abs_max_n=float(abs(p[ticks, 6:8]).max()),
                peak_physical_mps=float(p[k, 0]), peak_estimated_mps=e.rows[k]['obs']['speed'],
                max_loss_10ms_mps=maximum(-np.diff(p[forward, 0])),
                max_lip_rise_150ms_mm=maximum(1000.*(p[forward[15:], 10]-p[forward[:-15], 10])),
                max_lip_drop_150ms_mm=maximum(1000.*(p[forward[:-15], 10]-p[forward[15:], 10])),
                bend_steps=len(bend),
                bend_median_mps=float(np.median(p[bend, 0])) if len(bend) else None)
    events = []
    for start, end in runs(both):
        first_tick, last = int(ticks[start]), int(ticks[end-1])
        base = first_tick-1
        i = int(start+np.argmin(measured[start:end]))
        descent = float((p[base, 2]-measured[i])*1000.)
        span = float(np.ptp(p[base:last+1, 2])*1000.)
        events.append(dict(start=first_tick, end=last, steps=int(end-start),
                           stage=e.rows[first_tick]['stage_pre'], contains_peak=bool(start <= j < end),
                           trough=int(ticks[i]), min_mm=float(lift[i]), drop_mm=descent,
                           best_fixed_shift_error_mm=.5*span,
                           before_mps=float(p[base, 0]),
                           lip_mps_50ms=float((p[base, 10]-p[base-5, 10])/.05) if base >= 5 else None))
    part['both_events'] = len(events)
    part['max_event_drop_mm'] = max((d['drop_mm'] for d in events), default=None)
    return events


def withdrawal(rows):
    """A successful reverse requires BackClear and LowerClear before Verify."""
    route = ('Tip', 'RollBack', 'BackClear', 'LowerClear', 'Verify')
    when = {name: next((j for j, r in enumerate(rows) if r['stage_pre'] == name), None)
            for name in route}
    seen = [k for k in when.values() if k is not None]
    check(seen == sorted(seen) and list(when.values())[:len(seen)] == seen,
          'Out of order unloading stages')
    back = [r for r in rows if r['stage_pre'] in ('BackClear', 'LowerClear')]
    def largest(fn):
        return max((abs(fn(r)) for r in back), default=None)
    y = largest(lambda r: (r['obs']['y']-r['supervisor']['dock_y'])*1000.)
    yaw = largest(lambda r: r['obs']['yaw'])
    hinge = largest(lambda r: r['obs']['gamma'])
    check(when['Verify'] is None or (y <= 180. and yaw <= .09 and hinge <= .07),
          'Completed withdrawal outside the unchanged corridor')
    return dict(tip_tick=when['Tip'], reverse_tick=when['BackClear'], lower_tick=when['LowerClear'],
                verify_tick=when['Verify'], withdrawal_pass=when['Verify'] is not None,
                retreat_peak_lateral_mm=y, retreat_peak_yaw_rad=yaw, retreat_peak_hinge_rad=hinge,
                delivered=rows[-1]['cmd']['delivered'] == 1)


def action_proof(e, reference, nominal, arm):
    """Replay the unmodified parent on each treatment's OWN observation history.

    Off-axis differences across physical runs after divergence are expected.
    On the exact same input trajectory, only the speed output may change.
    """
    ctrl = TravelActor(reference, fingerprint(nominal))
    s = e.shadow
    base, mean = np.empty_like(s['action']), np.empty_like(s['mu'])
    for i, x in enumerate(s['observation']):
        base[i] = ctrl.step(x)
        mean[i] = ctrl.mu
    diff = (base != s['action']) | (mean != s['mu'])
    check(not diff[:, 1:].any() and (arm != 'parent' or not diff.any()),
          'Treatment changed an unassigned output on the same observations')
    ts = e.ticks[e.ticks % 5 == 0]
    changed = diff[ts//5, 0]
    delta = 2.*(base[ts//5, 0].astype(float)-s['action'][ts//5, 0])
    return dict(active_decisions=len(ts), speed_decisions_changed=int(changed.sum()),
                first_speed_change=first(ts, changed), off_axis_changes=0,
                largest_speed_decrement_mps=float(delta.max(initial=0.)))


def inspect(folder, name, actor, reference, nominal, arm, record, deep):
    # A freshly evaluated dispatch contains pose tuples. Apply the same JSON
    # normalization as the persisted report before comparing all fields.
    record = json.loads(json.dumps(record, allow_nan=False))
    e = load(folder, name, actor, nominal)
    raw_streams(folder, name, e)
    check(record['actor_sha256'] == fingerprint(actor) and record['spec'] == e.spec and
          record['name'] == name and record['physical_steps'] == len(e.sent) and
          record['steps'] == len(e.ticks) and record['final'] == e.terminal and
          record['unity_exit'] == e.unity_exit and 0. <= record['command_replay_error'] <= 2.e-6,
          'Inconsistent verified evaluation')
    if deep:
        check(replay(e, actor, nominal) == record['command_replay_error'], 'Command replay changed')
    lock = np.array([e.rows[t]['travel']['lock'] for t in e.ticks], dtype=bool)
    # Count the union once per physical tick. Do not merge servo torque
    # exposure into these electrical and command corrections.
    guards = drive.summarize(e.drive, e.ticks, e.delta, lock)
    check(guards == record['drive'] and record['corrections'] == interventions(e),
          'Different correction ledger')
    measured = dict(arm=arm, name=name, course=e.spec['course'], sensor=e.spec['seed'],
                    height=e.spec['height'], material=e.material, final=e.terminal,
                    exit=e.unity_exit, strict=record['passed'], physical=record['physical_passed'],
                    reason=record['reason'], physical_steps=len(e.sent), obs_frames=len(e.rows),
                    physical_seconds=.01*len(e.sent), policy_seconds=.01*len(e.ticks),
                    policy_steps=len(e.ticks), decisions=len(e.shadow['tick']),
                    locks=int(lock.sum()), outside=guards['with_motor_outside'],
                    upper_outside=record['corrections']['outside_lock_over_1pct'],
                    drive=guards['drive_guard'], motor_limit=guards['motor_limit_any'],
                    **withdrawal(e.rows), **action_proof(e, reference, nominal, arm))
    payload = ((record['dispatch'] or {}).get('cycles') or [{}])[0]
    measured.update(carried_kg=payload.get('carried_kg'), received_kg=payload.get('scale_gain_kg'))
    sections = record.get('sections', {'haul': record})
    actual = {}
    events = []
    for key, t, j in windows(e.rows, e.spec, rejected=bool(e.rejected_reason)):
        sub = replace(e, section=key, ticks=t, indices=j, delta=e.delta[np.searchsorted(e.ticks, t)])
        sub.physics = e.physics
        # The dispatcher stores pose tuples as JSON arrays in evaluation.json.
        data = json.loads(json.dumps(metrics(folder, name, sub, record['command_replay_error']),
                                     allow_nan=False))
        actual[key or 'haul'] = data
        if key in ('', 'haul'):
            events = transfer(sub, data, measured)
    check(actual == sections, 'Changed section metrics')
    expected = set(SECTIONS) if e.spec['course'] == 'circuit' else {'haul'}
    physical = set(actual) == expected and all(s['physical_passed'] for s in actual.values())
    check(record['physical_passed'] == physical and record['passed'] == (physical and e.unity_exit == 0)
          and record['material'] == e.material and record['dispatch'] == actual.get('haul', {}).get('dispatch'),
          'Contradictory mission verdict')
    if 'haul' not in actual:
        measured.update(haul_steps=0, reached=False, haul_stops=0, posture_pass=False,
                        haul_pass=False, lift_mm=None, curl_mm=None, both_steps=0)
    return measured, events, e


def selection(rows):
    """Lexicographic selection on a complete, historical-only matrix."""
    check(set(ARMS) == {'parent', *ORDER} and len(rows) == len(HISTORY)*len(ARMS)
          and {(r['arm'], r['name']) for r in rows} ==
          {(a, k) for a in ARMS for k in HISTORY}, 'Incomplete or mixed history')
    stats = {}
    for arm in ARMS:
        q = [r for r in rows if r['arm'] == arm]
        def missed(f):
            return sum(not r[f] for r in q)
        history_ok = not any(missed(k) for k in ('posture_pass', 'haul_pass', 'strict'))
        stats[arm] = dict(posture_failures=missed('posture_pass'), haul_failures=missed('haul_pass'),
                          strict_failures=missed('strict'), corrected_missions=sum(r['outside'] > 0 for r in q),
                          outside_steps=sum(r['outside'] for r in q),
                          haul_steps_if_all_reached=sum(r['haul_steps'] for r in q) if
                          not missed('reached') else None, arm_index=-1 if arm == 'parent' else ORDER.index(arm),
                          withdrawal_failures=missed('withdrawal_pass'), physical_failures=missed('physical'),
                          peak_mm=max((r['lift_mm'] for r in q if r['lift_mm'] is not None), default=None),
                          both_steps=sum(r['both_steps'] for r in q), qualified=history_ok)

    def rank(a):
        return tuple(stats[a][k] if stats[a][k] is not None else float('inf') for k in RULE)

    ordered = sorted(ORDER, key=rank)
    return dict(rule=list(RULE), candidates=ordered, winner=ordered[0],
                qualified=stats[ordered[0]]['qualified'], arms=stats)


def validate_model(parent, trial, arm):
    with np.load(parent, allow_pickle=False) as a, np.load(trial, allow_pickle=False) as b:
        check(str(b['format']) == CURVE and set(b.files) == set(a.files) | {'slowdown'}
              and b['slowdown'].dtype == np.float32
              and np.array_equal(b['slowdown'], np.asarray(ARMS[arm], dtype=np.float32))
              and all(a[k].dtype == b[k].dtype and np.array_equal(a[k], b[k])
                      for k in a.files if k != 'format'), 'Changed curve parameters')


def report(source, root, dest, *, deep=False):
    parent = source/'selected/actor.npz'
    nominal = source/'selected/nominal.json'
    manifest = read(root/'experiment.json')
    check(manifest == dict(parent=fingerprint(parent), coefficients={k: list(v) for k, v in ARMS.items()},
                           references={k: list(v) for k, v in HISTORY.items()},
                           protocols={a: fingerprint(root/a/'protocol.json') for a in ARMS}),
          'Changed regression manifest')
    evidence = {'experiment.json': fingerprint(root/'experiment.json')}
    ledgers = {}
    for arm in ARMS:
        folder = root/arm
        actor = root/(arm+'.npz')
        validate_model(parent, actor, arm)
        protocol = read(folder/'protocol.json')
        check(protocol['trials'] == {k: v[1] for k, v in HISTORY.items()} and
              protocol['runtime'] == CURVE and protocol['role'] == 'test' and
              protocol['actor_sha256'] == fingerprint(actor) and
              protocol['nominal_sha256'] == fingerprint(nominal), 'Altered assignment')
        ledgers[arm] = read(folder/'evaluation.json')
        check(set(ledgers[arm]) == set(HISTORY), 'Unverified mission')
        for file in (actor, folder/'protocol.json', folder/'evaluation.json'):
            evidence[file.relative_to(root).as_posix()] = fingerprint(file)

    rows, pairs, events = [], [], []
    for name in HISTORY:
        for arm in ('parent', *ORDER):
            folder = root/arm
            row, incidents, current = inspect(folder, name, root/(arm+'.npz'), parent, nominal, arm,
                                               ledgers[arm][name], deep)
            rows.append(row)
            events.extend(dict(name=name, arm=arm, **item) for item in incidents)
            if arm == 'parent':
                baseline, original = current, row
            else:
                pairs.append(paired(baseline, current, original, row))
            for extension in ('csv', 'exec.csv', 'obs.jsonl', 'drive.csv', 'shadow.npz',
                              'fixture.csv', 'run.json', 'plan.json'):
                file = folder/f'{name}.{extension}'
                evidence[file.relative_to(root).as_posix()] = fingerprint(file)
            print(arm, name, row['lift_mm'], row['strict'], row['outside'], flush=True)
            del current
        del baseline
    result = dict(selection(rows), scope='known_regressions_only', lift_ceiling_n=float(LIFT_FORCE),
                  force_tolerance_n=1., nominal=fingerprint(nominal), parent=fingerprint(parent),
                  physics_hz=100, actor_hz=20, carry_limit_mm=2., reserve_final_m=5.,
                  paired_trials=len(pairs),
                  matched_speed=sum(x['matched_speed'] for x in pairs),
                  trials=rows, pairs=pairs, saturation=events, evidence=evidence)
    dest.mkdir(parents=True, exist_ok=False)
    for name, data in [('trials', rows), ('pairs', pairs), ('saturation', events)]:
        if data:
            fields = dict.fromkeys(k for r in data for k in r)
            csv_rows(dest/(name+'.csv'), [dict(fields, **r) for r in data])
    write(dest/'summary.json', result)
    return result


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    for field in ('phase3', 'curve', 'output'):
        cli.add_argument(field, type=Path)
    cli.add_argument('--replay', action='store_true', help='Also rerun raw encoders and policy execution.')
    args = cli.parse_args()
    stats = report(args.phase3, args.curve, args.output, deep=args.replay)
    print(stats['winner'], 'qualified', stats['qualified'], 'matched', stats['matched_speed'])
