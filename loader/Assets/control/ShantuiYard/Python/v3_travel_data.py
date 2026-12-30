"""Strict V3 episode join, guard accounting and independent travel validation."""
import argparse
import csv
from dataclasses import dataclass, replace
from hashlib import sha256
import json
from math import hypot, remainder, tau
from pathlib import Path
import sys

import numpy as np

import v3_drive_audit as electric

from check_dispatch import audit, read_trace
from v3_dataset import (ACTION_SCALE, Encoder, Nominal, check, fingerprint, pre_control,
                        read_pairs, verify_fixture, write_json)
from v3_trace import ACT, DELTA
from v3_travel_run import COURSES, YARD, plan

sys.path.insert(0, str(YARD/'ROS2/src/shantui_yard'))
from shantui_yard.v3_travel import TravelRamp
from shantui_yard.v3_rl_actor import TravelActor
sys.path.pop(0)


@dataclass
class Episode:
    spec: dict
    rows: list
    sent: np.ndarray
    shadow: dict
    truth: list
    ticks: np.ndarray
    delta: np.ndarray
    indices: np.ndarray
    terminal: str
    material: str
    physical_speed: np.ndarray
    drive: dict = None
    section: str = ''
    unity_exit: int | None = 0
    rejected_reason: str = ''
    runtime: str | None = None

    @property
    def loaded(self):
        return self.spec['course'] == 'haul' or self.section == 'haul'

    @property
    def finished(self):
        return self.terminal == ('Complete' if self.loaded or self.section else 'EmptyComplete')


SECTIONS = {'ToBay': ('ToBay',), 'haul': ('ExitBay', 'EnterDock'), 'ReturnPark': ('ReturnPark',)}


def check_editor_exit(code, role, final, steps, log, *, supervisor_exit=None):
    """An editor abort can never be a passing run.

    For evaluation only, preserve a completed physical interval for diagnosis
    after a documented allocator failure on shutdown. Lost process status in
    a test requires a separate supervisor record and terminal markers. A partial
    trace or missing terminal evidence is a hard error. Never train on either.
    """
    if code in (0, 1):
        check((final == 'Fault') == (code == 1), 'Terminal mismatch')
        return
    missed = code is None and (role == 'stress' or
                               (role in ('test', 'extended', 'circuit', 'lpv') and supervisor_exit == 143))
    # A documented supervisor interruption can coincide with a complete
    # fault record. Preserve the actual fault; it cannot count as a pass.
    recorded_fault = missed and supervisor_exit == 143 and final == 'Fault'
    check(recorded_fault or
          ((missed or (code == -6 and role in ('test', 'lpv', 'extended', 'circuit', 'negative', 'stress'))) and
           final in ('EmptyComplete', 'Complete')), 'Unfinished editor trial')
    # A local evidence archive may retain just the non-sensitive log excerpt.
    path = log if log.is_file() else log.with_suffix('.shutdown.txt')
    text = path.read_text(errors='replace')
    markers = (f'Haul {steps/100.:.2f}s #1 {final} ', 'Application is shutting down...',
               'Cleanup mono', '##utp:{"type":"MemoryLeaks"' if missed else 'corrupted double-linked list')
    for marker in markers:
        _, found, text = text.partition(marker)
        check(bool(found), 'Unverified shutdown failure')


def windows(rows, spec, *, rejected=False):
    """Prove continuous ownership of each physical interval before scoring.

    In the circuit only stationary grid alignment can precede the writer.
    The teacher may run between intervals, never during an active transfer.
    """
    mode = spec['mode']
    circuit = spec['course'] == 'circuit'
    names = tuple(SECTIONS) if circuit else ('haul' if spec['course'] == 'haul' else 'ToBay',)
    accepted = rows if rejected else rows[:-1]
    occupied = [i for i, r in enumerate(accepted) if r['travel']['writer'] == mode]
    check(occupied, 'Missing control window')
    result = []
    for key in names:
        stages = SECTIONS[key]
        extent = [i for i, r in enumerate(accepted) if r['stage_pre'] in stages]
        ticks = np.array([i for i in extent if rows[i]['travel']['writer'] == mode], dtype=int)
        if not len(ticks) and (rejected or rows[-1]['cmd']['stage'] == 'Fault'):
            break
        check(len(ticks) and ticks[0] > 0 and not ticks[0] % 5 and np.all(np.diff(ticks) == 1)
              and extent[-1] == ticks[-1] and len(extent) == extent[-1]-extent[0]+1,
              'No contiguous travel segment')
        setup = rows[extent[0]:ticks[0]]
        warm = 35 if any(COURSES[spec['course']].offset_mm) else 0
        check(warm <= len(setup) < warm+5 and
              all(r['travel']['writer'] == 'setup' and abs(r['obs']['speed']) < .025 for r in setup)
              and all(not rows[i]['cmd']['waiting'] and not rows[i]['cmd']['detour'] for i in ticks),
              'Unexpected takeover, fallback or unlogged travel')
        idx = np.array([rows[k]['travel']['leg'] for k in ticks])
        check(idx[0] == 0 and np.isin(np.diff(idx), (0, 1)).all(), 'Leg index discontinuity')
        if key == 'haul':
            check(all(j == int(rows[k]['stage_pre'] == 'EnterDock') for k, j in zip(ticks, idx)),
                  'Unmatched loaded leg')
        result.append((key if circuit else '', ticks, idx))
    check(result and np.array_equal(np.concatenate([t for _, t, _ in result]), occupied),
          'Extra or reordered control window')
    return result


def check_solve_window(truth, part):
    """Include the preceding Unity sample to detect a solve at takeover.

    For a stop-to-stop handoff the first policy step is always on the
    20 Hz telemetry grid. Only checking that the count is constant within
    the window would miss a counter change at its first step.
    """
    before = next((row for row in reversed(truth) if row['tick'] < part[0]), None)
    active = [row for row in truth if part[0] <= row['tick'] <= part[-1]]
    check(before is not None and active and active[0]['tick'] == part[0]
          and 0 < part[0]-before['tick'] <= 5, 'Missing teacher counter at takeover')
    check(all(row['solves'] == before['solves'] for row in active),
          'Teacher solve during policy control')


def rejected_dock_fault(base, name, truth, last, receipt):
    """Require independent evidence of a rejected first dock observation.

    The bridge can report this failure without ever publishing a sensor
    state or asking the network for an action. There is no terminal target.
    Do not generalize this exception to arbitrary incomplete rollouts.
    """
    previous, end = truth[-2:]
    tick = int(receipt['tick'])
    check(tick == end['tick'] == end['image_tick'] and
          end['receiver'] == previous['receiver'] and not end['delivered'] and
          int(receipt['cycle']) == end['cycle'] == 1 and previous['tick'] == last['tick'] == tick-1 and
          end['stage'] == 'Fault' and last['stage_pre'] == 'EnterDock' and
          previous['stage'] == last['cmd']['stage'] == 'Raise' and
          last['travel']['writer'] == 'policy' and last['travel']['arrived'] and
          all(abs(float(receipt[k])-end[k]) < 6.e-6 for k in ('speed', 'lift', 'curl', 'gamma')),
          'Missing handover or dock sensor failure evidence')
    if end['receiver'] == 'H03' and end['marker'] == -1:
        reason = 'RuntimeError: H03: invalid or ambiguous tag -1'
    else:
        # fusion.process checks the marker before running hopper(points).
        # Preserve this exact failure only. No command exists at the fault tick.
        check(end['receiver'] == 'H04' and end['marker'] == 14 and
              previous.get('source') == end.get('source') == 'S01' and
              end.get('cloud_tick') == tick and end.get('face_m') == end.get('center_m') == 0. and
              last.get('supervisor', {}).get('hopper_verified') is False,
              'Missing H04 point cloud rejection evidence')
        reason = 'RuntimeError: Hopper span, height or visibility mismatch'
    path = base/f'{name}.log'
    if not path.is_file():
        path = base/f'{name}.fault.txt'
    faults = [s for s in path.read_text(errors='replace').splitlines()
              if s.startswith('Haul ') and ' #1 Fault ' in s]
    check(len(faults) == 1 and faults[0].startswith(f'Haul {tick/100.:.2f}s #1 Fault ') and
          (end['receiver'] != 'H04' or ' H04=' in faults[0]) and
          faults[0].endswith(' '+reason), 'Unconfirmed dock fusion exception')
    return reason


def load(folder, name, actor, nominal):
    protocol = json.loads((folder/'protocol.json').read_text())
    if 'runtime' in protocol or 'reference_code' in protocol:
        from v3_travel_backend import identity
        check(protocol.get('runtime') and all(protocol.get(k) == v for k, v in
              identity(protocol['runtime']).items()), 'Unexpected replay runtime')
    spec = protocol['trials'][name]
    run = json.loads((folder/f'{name}.run.json').read_text())
    check(run['protocol_sha256'] == fingerprint(folder/'protocol.json'), 'Altered batch protocol')
    check(run['name'] == name, 'Mismatched editor trial')
    if run['unity'] is None:
        check(run.get('capture') == 'supervisor_terminated' and run.get('runtime_s') is None
              and run.get('supervisor_exit') == 143,
              'Unknown process state requires a documented interruption')
    for p in (folder/f"plan_{spec['program']}.json", folder/f'{name}.plan.json'):
        check(json.loads(p.read_text()) == plan(spec['program']), 'Changed dispatch')
    rejected = []
    allow_fault = (run['unity'] == 1 and spec['course'] in ('haul', 'circuit') and
                   spec['mode'] == 'policy' and protocol['role'] in ('test', 'stress', 'circuit'))
    with (folder/f'{name}.obs.jsonl').open() as obs, (folder/f'{name}.exec.csv').open() as f:
        _, sent, _, _, _, _ = read_pairs(obs, csv.DictReader(f), travel=True,
                                         rejected_fault=rejected.append if allow_fault else None)
        f.seek(0)
        physical = np.array([[float(r['speed']), float(r['wheel_speed'])] for r in csv.DictReader(f)])
        obs.seek(0)
        rows = [json.loads(s) for s in obs]
    final = 'Fault' if rejected else rows[-1]['cmd']['stage']
    check_editor_exit(run['unity'], protocol['role'], final, len(sent), folder/f'{name}.log',
                      supervisor_exit=run.get('supervisor_exit'))
    truth = read_trace(folder/f'{name}.csv')
    check(truth[-1]['tick'] == len(sent) and truth[-1]['stage'] == final, 'Missing truth frame')
    fault = rejected_dock_fault(folder, name, truth, rows[-1], rejected[0]) if rejected else ''
    check(all(r['sensor_seed'] == spec['seed'] and r['moving'] == 0 for r in truth)
          and np.allclose([truth[0][k] for k in ('start_x', 'start_y', 'start_yaw')],
                          [-10., -12.8, 0.], rtol=0., atol=2.e-5), 'Wrong seed, traffic or start')
    for r in truth[:-1]:
        k = int(r['tick'])
        check(max(abs(r['cmd']-sent[k, 0]), abs(r['rate']-sent[k, 1])) <= 5.1e-5,
              'Unity truth/receipt disagreement')
    with np.load(folder/f'{name}.shadow.npz', allow_pickle=False) as archive:
        shadow = {k: archive[k] for k in archive.files}
    check(str(shadow['actor_sha256']) == fingerprint(actor) == protocol['actor_sha256'] and
          str(shadow['nominal_sha256']) == fingerprint(nominal) == protocol['nominal_sha256'] and
          int(shadow['sample']) == (spec['sample'] or -1), 'Wrong actor, nominal or sample seed')
    t = np.arange(0, len(rows), 5)
    if rejected:
        check(len(shadow['elapsed_ms']) == len(rows) == len(sent), 'Unexpected call after rejection')
    check(np.array_equal(shadow['tick'], t) and np.array_equal(shadow['reset'], t == 0),
          'Unexpected actor cadence or hidden state reset')
    for field, width in [('observation', 160), ('action', 4), ('mu', 4), ('z', 4), ('logp', None)]:
        a = shadow[field]
        check(a.shape == ((len(t), width) if width else (len(t),)) and np.isfinite(a).all(),
              'Malformed policy rollout '+field)
    check(np.allclose(np.tanh(shadow['z']), shadow['action'], rtol=0., atol=1.e-7), 'Tanh mismatch')
    mode = spec['mode']
    check(all(r['travel']['mode'] == mode and r['travel']['course'] == spec['course'] and
              r['supervisor']['teacher'] == 'isolated-travel-v1' for r in rows), 'Mixed course or writer')
    groups = windows(rows, spec, rejected=bool(fault))
    ticks = np.concatenate([part for _, part, _ in groups])
    idx = np.concatenate([j for _, _, j in groups])
    check(all(r['travel']['writer'] in ('prefix', 'setup') for r in rows[:ticks[0]]),
          'Unexpected teacher handover')
    if mode == 'lpv':
        delta = None
    else:
        anchor = ticks-ticks % 5
        prev = sent[anchor-1]
        raw = shadow['action'][anchor//5].astype(float)*ACTION_SCALE
        if mode == 'all_off':
            raw[:] = 0.
        elif mode != 'policy':
            raw[:, ('no_drive', 'no_rate', 'no_lift', 'no_curl').index(mode)] = 0.
        raw[:, 2:] += prev[:, 2:]
        raw = prev+(raw-prev)*((ticks % 5+1)/5.)[:, None]
        check(abs(raw-np.array([rows[k]['travel']['raw'] for k in ticks])).max() <= 2.e-6,
              'Receipt-anchored proposal disagreement')
        delta = abs(raw-sent[ticks])/(5*DELTA)
        check((abs(sent[ticks]-sent[ticks-1]) <= DELTA+2.e-6).all(), 'Physical slew violation')
        for _, part, _ in groups:
            check_solve_window(truth, part)
        for k in ticks:
            p, m = rows[k]['path_pre'], rows[k]['obs']
            q = 1. if p['forward'] else -1.
            check(-1.e-6 <= q*sent[k, 0] <= p['speed_limit']+1.e-6 and
                  abs(sent[k, 1]) <= .280001 and abs(sent[k, 2]-m['lift']) <= .009001 and
                  abs(sent[k, 3]-m['curl']) <= .014001, 'Illegal travel command')
    material = 'empty'
    if spec['course'] in ('haul', 'circuit'):
        fixture = verify_fixture(folder, name, spec)
        material = fixture[plan(spec['program'])['steps'][0]['source']]
    drive = electric.read(folder, name, sent, rows) if electric.DRIVE in protocol['code'] else None
    return Episode(spec, rows, sent, shadow, truth, ticks, delta, idx, final, material, physical, drive,
                   unity_exit=run['unity'], rejected_reason=fault, runtime=protocol.get('runtime'))


def replay(e, actor, nominal):
    """Reconstruct every 100 Hz input, 20 Hz proposal, and accepted policy command."""
    from v3_travel_backend import actor_class
    control = actor_class(e.runtime)(actor, fingerprint(nominal), e.spec['sample'])
    encoder = Encoder(Nominal.load(nominal), travel=True)
    s = e.shadow
    mode = e.spec['mode']
    ramp = TravelRamp(mode) if mode != 'lpv' else None
    corrected = False
    max_error = 0.
    for k, row in enumerate(e.rows):
        prev = e.sent[k-1] if k else None
        obs = encoder.step(pre_control(row), prev, corrected)
        a = None
        if k % 5 == 0:
            i = k//5
            a = control.step(obs.actor)
            check(np.array_equal(obs.actor, s['observation'][i]) and
                  np.array_equal(a, s['action'][i]) and
                  np.array_equal(control.mu, s['mu'][i]) and
                  np.array_equal(control.z, s['z'][i]) and
                  abs(control.logp-s['logp'][i]) < 1.e-6, f'Shadow mismatch at tick {k}')
        if k == len(e.sent):
            break
        cmd = row['cmd']
        trace = row['travel']
        corrected = bool(cmd['waiting'] or cmd['reason'] or trace['changed'])
        if ramp is None or trace['writer'] != mode:
            continue
        if ramp.tick is not None and k != ramp.tick+1:
            check(e.spec['course'] == 'circuit' and trace['start'] == k, 'Unexpected ramp reset')
            ramp = TravelRamp(mode)
        x = obs.si
        check(x[75] and x[71] and all(x[j] == 1 for j in (150, 152, 154)),
              'Sensor or permission fault during control')
        out, detail = ramp.step(k, prev, a, int(x[69]), row['path_pre']['speed_limit'],
                                (row['obs']['lift'], row['obs']['curl']))
        for key, value in detail.items():
            if isinstance(value, list):
                check(np.max(abs(np.asarray(value)-trace[key])) <= 2.e-6, 'Guard trace mismatch')
            else:
                check(value == trace[key], 'Wrong guard classification')
        max_error = max(max_error, float(abs(out-e.sent[k]).max()))
    check(max_error <= 2.e-6, 'Deployment replay error')
    return max_error


def spatial_errors(e, *, with_progress=False):
    """Independent nearest projection from Unity truth, not the policy cursor.

    Compare rear, front and cutting-edge points at the same physical reach;
    the latter two include heading/articulation errors. No tip truth in policy.
    """
    geometry = {r['path_pre']['revision']: (np.asarray(r['path_pre']['geometry']['poses']),
                                           np.asarray(r['path_pre']['geometry']['arc']))
                for r in e.rows if r['path_pre'] and r['path_pre'].get('geometry')}
    data = []
    progress = []
    for r in e.truth:
        k = int(r['tick'])
        if not e.ticks[0] <= k <= e.ticks[-1]:
            continue
        row = e.rows[k]
        path, arc = geometry[row['path_pre']['revision']]
        xy = np.array([r['x'], r['y']])
        i = np.argmin(((path[:, :2]-xy)**2).sum(1))
        progress.append(arc[i])
        target = path[i]
        ref = target[:2]
        def unit(angle):
            return np.array([np.cos(angle), np.sin(angle)])
        direction = unit(target[2])
        normal = np.array([-direction[1], direction[0]])
        hinge = xy+1.48*unit(r['yaw'])
        expected = ref+1.48*direction
        front = hinge+1.17*unit(r['yaw']+r['gamma'])
        wanted = expected+1.17*unit(target[2]+target[3])
        lip = np.array([r['lip_x'], r['lip_z']])
        arm = lip-hinge
        delta = target[2]+target[3]-r['yaw']-r['gamma']
        rotation = np.array([[np.cos(delta), -np.sin(delta)], [np.sin(delta), np.cos(delta)]])
        goal = expected+rotation@arm
        data.append([(xy-ref)@normal, (front-wanted)@normal, (lip-goal)@normal,
                     remainder(r['yaw']-target[2], tau), r['gamma']-target[3]])
    return (np.array(data), np.array(progress)) if with_progress else np.array(data)


def end_of_leg(e, j, end):
    row = e.rows[end]
    m, goal = row['obs'], row['path_pre']['goal']
    window = e.rows[max(0, end-25):end+1]
    pose = np.array([[v['obs'][k] for k in ('x', 'y', 'yaw')] for v in window])
    pose[:, 2] = np.unwrap(pose[:, 2])
    span = np.ptp(pose, axis=0)
    stable = bool(len(window) == 26 and np.hypot(*span[:2]) < .005 and span[2] < .002
                  and all(abs(v['obs']['speed']) < .025 for v in window))
    lateral = m['y']-goal[1]
    distance = hypot(m['x']-goal[0], lateral)
    yaw = abs(remainder(m['yaw']-goal[2], tau))
    inside = bool(distance <= .14 and yaw <= .06 and abs(m['gamma']) <= .009 and
                  abs(m['wheel_speed']) < .035 and stable)
    gate = None
    if e.loaded and j == 1:
        gate = dict(lateral_m=lateral, predicted_m=lateral+(8.70-m['x'])*np.sin(m['yaw']),
                    height_m=min(m['lip_height'], m['heel_height']),
                    lift_mm=1000*m['lift'], curl_mm=1000*m['curl'])
        inside &= bool(abs(m['x']-7.) <= .08 and abs(lateral) <= .09 and
                       abs(gate['predicted_m']) <= .065 and abs(m['yaw']) <= .03 and
                       abs(m['gamma']) <= .01 and gate['height_m'] >= 1.85 and
                       m['lift'] >= .255 and abs(m['curl']-.095) < .004)
    physical = np.max(abs(e.physical_speed[max(0, end-25):end+1]), axis=0)
    verified = bool(end >= 25 and physical[0] < .025 and physical[1] < .035)
    return dict(index=int(j), tick=int(end), distance_m=distance, yaw_rad=yaw,
                hinge_rad=abs(m['gamma']), stable=stable, passed=inside, gate=gate,
                truth_stable=verified, max_speed_26_mps=physical.tolist())


def interventions(e):
    if e.delta is None:
        return None
    lock = np.array([e.rows[k]['travel']['lock'] for k in e.ticks])
    frac = e.delta.max(1)
    corrected = np.array([e.rows[k]['travel']['changed'] for k in e.ticks])
    return dict(steps=len(e.ticks), any_over_1pct=int((frac > .01).sum()),
                any_over_10pct=int((frac > .10).sum()), outside_lock_over_1pct=int(((frac > .01) & ~lock).sum()),
                changed_outside_lock=int((corrected & ~lock).sum()),
                mean_fraction_by_axis=e.delta.mean(0).tolist(),
                p99_fraction_by_axis=np.percentile(e.delta, 99, axis=0).tolist(),
                largest_outside_lock=e.delta[~lock].max(0, initial=0.).tolist(),
                intent_lock=int(lock.sum()), max_fraction=float(frac.max()),
                per_channel_over_1pct=dict(zip(ACT, (e.delta > .01).sum(0).tolist())),
                flags={key: sum(e.rows[k]['travel'][key] for k in e.ticks)
                       for key in ('changed', 'slew', 'opposite')})


def evaluate(folder, name, actor, nominal, *, full=True):
    e = load(folder, name, actor, nominal)
    err = replay(e, actor, nominal) if full else None
    if e.spec['course'] != 'circuit':
        return metrics(folder, name, e, err)
    # Reconstruct the actor exactly once, including every teacher interval.
    # Only the scoring views are split at physical handovers.
    check(full and e.spec['mode'] == 'policy', 'Circuit requires a verified policy')
    sections = {}
    for key, ticks, idx in windows(e.rows, e.spec, rejected=bool(e.rejected_reason)):
        part = replace(e, section=key, ticks=ticks, indices=idx,
                       delta=e.delta[np.searchsorted(e.ticks, ticks)])
        sections[key] = metrics(folder, name, part, err)
    haul = sections.get('haul', {})
    passed = tuple(sections) == tuple(SECTIONS) and all(r['passed'] for r in sections.values())
    lock = np.array([bool(e.rows[k]['travel'].get('lock')) for k in e.ticks])
    return dict(name=name, spec=e.spec, material=e.material, final=e.terminal, passed=passed,
                unity_exit=e.unity_exit,
                physical_passed=tuple(sections) == tuple(SECTIONS) and
                all(r['physical_passed'] for r in sections.values()),
                drive=electric.summarize(e.drive, e.ticks, e.delta, lock),
                reason=e.rejected_reason or e.rows[-1]['cmd']['reason'], physical_steps=len(e.sent), steps=len(e.ticks),
                duration_s=len(e.ticks)*.01, spatial_rmse=haul.get('spatial_rmse', [0.]),
                corrections=interventions(e), sections=sections, command_replay_error=err,
                actor_sha256=str(e.shadow['actor_sha256']), dispatch=haul.get('dispatch'))


def confirmed_direction(e, start, end):
    """Audit the two 20 Hz requests inspected by TravelRamp before interpolation.

    The first 100 Hz point is 80% old receipt. After a reversal that point
    can still have the old sign even when the new target is correct.
    """
    if (start % 5 or start + 5 > end or e.spec['mode'] in ('no_drive', 'all_off')):
        return False
    q = 1 if e.rows[start]['path_pre']['forward'] else -1
    return bool(all(q*float(e.shadow['action'][k//5, 0])*ACTION_SCALE[0] > .001
                    for k in (start, start+5)) and
                all(e.rows[k]['travel'].get('lock') for k in range(start, start+5)) and
                not e.rows[start+5]['travel'].get('lock') and
                np.max(abs(e.sent[start:start+5, 0])) <= 1.e-6)


def first_crossings(progress):
    """First physical samples at the specified 20 cm distance thresholds.

    Preserve the frozen grid for all already reachable samples. At an exact
    endpoint (e.g. 3.4 m), 17 * .20 rounds one ulp above 17 / 5. Retry only
    an otherwise unreachable last threshold as the exact rational in metres.
    Never extend a short leg to fill a bin or substitute its final frame.
    """
    reached = np.maximum.accumulate(np.asarray(progress, dtype=float))
    check(reached.ndim == 1 and reached.size and np.isfinite(reached).all(), 'Invalid progress')
    bins = np.arange(1, int(reached[-1]/.20)+1)*.20
    if len(bins) and bins[-1] > reached[-1]:
        bins[-1] = len(bins)/5.
    return np.searchsorted(reached, bins[bins <= reached[-1]])


def metrics(folder, name, e, err):
    full = err is not None
    mode = e.spec['mode']
    is_policy = mode != 'lpv'
    spatial, progress = spatial_errors(e, with_progress=True)
    rmse = np.sqrt(np.mean(spatial**2, axis=0))
    upper = np.max(abs(spatial), axis=0)
    t = e.ticks
    prefix = sha256(e.sent[:t[0]].astype('<f8').tobytes()).hexdigest()
    handover = e.rows[t[0]]['obs']
    state = [handover[k] for k in ('x', 'y', 'yaw', 'gamma', 'speed', 'lift', 'curl')]
    # Match the physical trace to the leg of the pre-action observation.
    sample_ticks = np.array([int(r['tick']) for r in e.truth if t[0] <= r['tick'] <= t[-1]])
    check(len(sample_ticks) == len(spatial), 'Missing spatial measurements')
    boundaries = np.array([k for k in t if k % 5 == 0])
    # A recorded ground-truth trace is never used here as an input to
    # the controller. It only supplies independent post-run diagnostics.
    timing = (e.shadow['elapsed_ms']+0.)[t]
    lock = np.array([bool(e.rows[k]['travel'].get('lock')) for k in t])
    intervention = abs(e.sent[t]-e.sent[t-1]) / DELTA
    # The terminal hold has no executed action. Include its pre-stop pose.
    legs = []
    for j in np.unique(e.indices):
        start, end = t[e.indices == j][[0, -1]]
        if not e.loaded and not e.section and end == t[-1]:
            end += 1
        stat = end_of_leg(e, j, end)
        part = (sample_ticks >= start) & (sample_ticks <= end)
        if np.any(part):
            stat['spatial_rmse'] = np.sqrt(np.mean(spatial[part]**2, axis=0)).tolist()
            stat['peak_lateral_m'] = float(abs(spatial[part, 0]).max())
            stat['lateral_every_20cm_m'] = spatial[part, 0][first_crossings(progress[part])].tolist()
        stat['forward'] = e.rows[start]['path_pre']['forward']
        stat['length_m'] = e.rows[start]['path_pre']['length']
        stat['steps'] = int((e.indices == j).sum())
        stat['start_tick'] = int(start)
        if e.delta is not None:
            stat['corrections'] = int((e.delta[e.indices == j].max(1) > .01).sum())
            stat['intent_lock'] = int(lock[e.indices == j].sum())
        if is_policy:
            stat['passed'] &= bool(e.rows[end]['travel'].get('arrived', False))
            if j:
                stat['two_intents'] = confirmed_direction(e, start, end)
                stat['passed'] &= stat['two_intents']
        legs.append(stat)
    if e.section and not e.loaded:
        # Number of externally planned legs varies by approach pose.
        expected = len({e.rows[k]['path_pre']['revision'] for k in t})
    else:
        expected = 2 if e.loaded else len(COURSES[e.spec['course']].legs)
    # Sealed posture is required both on withdrawal and during the long
    # inbound run. Reserve only the last five metres for pre-lift.
    remaining = 30.*e.shadow['observation'][t//5, 68]
    cruise = (e.indices == 1) & (remaining >= 5.) & e.loaded
    carry = t[(e.indices == 0) | cruise] if e.loaded else t
    deviation = 1000.*(np.array([[e.rows[k]['obs'][key] for key in ('lift', 'curl')] for k in carry])
                       - np.array([.070, .112 if e.loaded else .095]))
    for leg in legs:
        in_leg = (carry >= leg['start_tick']) & (carry <= leg['tick'])
        if np.any(in_leg):
            leg['carry_peak_mm'] = abs(deviation[in_leg]).max(0).tolist()
            leg['carry_end_mm'] = deviation[in_leg][-1].tolist()
    worst = abs(deviation).max(0)
    cruise_worst = None
    if np.any(cruise):
        inbound = np.array([[e.rows[k]['obs'][key] for key in ('lift', 'curl')] for k in t[cruise]])
        cruise_worst = (1000.*abs(inbound-[.070, .112]).max(0)).tolist()
    outside = np.flatnonzero(abs(deviation).max(1) > .70)
    settled = 0. if not len(outside) else .01*(outside[-1]+1)
    if settled >= .01*len(deviation):
        settled = None
    recovery = None
    if e.spec['course'].startswith('pose'):
        # Failed the normal start condition by design. Never put an
        # off-pose probe in the numerator for the ordinary carry criterion.
        first = np.flatnonzero(abs(deviation).max(1) > 2.)
        recovered = .01*(first[-1]+1) if len(first) else 0.
        recovery = dict(stable_2mm_s=recovered, initial_mm=deviation[0].tolist(),
                        after_050s_mm=abs(deviation[50:]).max(0).tolist() if len(deviation) > 50 else None,
                        met_probe=bool(e.finished and len(first) and recovered <= .50 and
                                       all(r['passed'] and r['truth_stable'] for r in legs)))
    dispatch = None
    if e.loaded and e.finished:
        def proof(stage, leg):
            # A stage marker can change on the last command of the preceding
            # leg. Verify ownership by the pre-action stage of physical frames.
            if err is None or err > 2.e-6:
                return False
            frames = [int(r['tick']) for r in leg if e.rows[int(r['tick'])]['stage_pre'] == stage]
            return bool(frames and all(e.rows[k]['travel']['writer'] in ('setup', mode)
                                       for k in frames) and
                        any(e.rows[k]['travel']['writer'] == mode for k in frames))
        dispatch = audit(folder/f'{name}.csv', folder/f"plan_{e.spec['program']}.json",
                         policy_evidence=proof if is_policy else None,
                         transit_evidence=proof if e.section else None)
    complete = bool(e.finished and len(legs) == expected and (not e.loaded or dispatch['task_completed']))
    # LPV normally rolls through the pre-lift gate. Keep its ordinary
    # dispatch criterion separate from the actor's stricter full stop.
    stop_ok = all(leg['passed'] for leg in legs) if is_policy or not e.loaded else True
    speed_ok = all(leg['truth_stable'] for leg in legs)
    passed = bool(complete and stop_ok and rmse[0] <= .15 and max(worst) <= 2. and
                  full and (not is_policy or speed_ok))
    reason = e.rows[-1]['cmd']['reason'] if e.unity_exit in (0, 1) else 'Editor aborted during shutdown'
    if e.rejected_reason:
        reason = e.rejected_reason
    if e.unity_exit is None:
        reason = (e.rows[-1]['cmd']['reason'] if e.terminal == 'Fault' else
                  'Editor exit unknown after supervisor interruption')
    return dict(name=name, spec=e.spec, material=e.material, final=e.terminal,
                reason=reason, physical_steps=len(e.sent), steps=len(t), unity_exit=e.unity_exit,
                t0=int(t[0]), t1=int(t[-1]), complete=complete, passed=passed and e.unity_exit == 0,
                physical_passed=passed, stops_ok=stop_ok,
                truth_stops_ok=speed_ok,
                duration_s=round(.01*len(t), 3), legs=legs, corrections=interventions(e),
                drive=electric.summarize(e.drive, t, e.delta, lock),
                prefix_sha256=prefix, handover_state=state, active_decisions=int(len(boundaries)),
                intent_lock_s=float(lock.sum()*.01),
                slew_utilization_p99=np.percentile(intervention, 99, axis=0).tolist(),
                physical_slew_saturation_per_axis=(intervention >= .99).sum(0).tolist(),
                pipeline_p99_ms=float(np.percentile(timing, 99)),
                max_abs_hinge_rad=float(max(abs(e.rows[k]['obs']['gamma']) for k in t)),
                carry_peak_mm=worst.tolist(), carry_begin_mm=deviation[0].tolist(),
                carry_end_mm=deviation[-1].tolist(), carry_rms_mm=np.sqrt((deviation**2).mean(0)).tolist(),
                prelift_peak_mm=cruise_worst, settled_070mm_s=settled, recovery=recovery,
                final_third_rms_mm=np.sqrt((deviation[len(deviation)*2//3:]**2).mean(0)).tolist(),
                spatial_rmse=rmse.tolist(), spatial_peak=upper.tolist(), command_replay_error=err,
                final_third_spatial_rmse=np.sqrt((spatial[len(spatial)*2//3:]**2).mean(0)).tolist(),
                first_third_spatial_rmse=np.sqrt((spatial[:max(1, len(spatial)//3)]**2).mean(0)).tolist(),
                inference_p99_ms=float(np.percentile(e.shadow['inference_ms'], 99)),
                actor_sha256=str(e.shadow['actor_sha256']), dispatch=dispatch)


def validate(folder, actor, nominal):
    protocol = json.loads((folder/'protocol.json').read_text())
    results = {}
    for name in protocol['trials']:
        r = evaluate(folder, name, actor, nominal)
        print(folder.name, name, r['passed'], r['duration_s'], round(r['spatial_rmse'][0], 4),
              r['reason'], (r['dispatch'] or {}).get('errors', ''), flush=True)
        results[name] = r
    write_json(folder/'evaluation.json', results)
    return results


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ('folder', 'actor', 'nominal'):
        parser.add_argument(key, type=Path)
    args = parser.parse_args()
    validate(args.folder, args.actor, args.nominal)
