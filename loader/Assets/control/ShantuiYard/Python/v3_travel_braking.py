"""E4 interface stress, offline on the original 48 stops and 20 direction changes.

Run the unmodified 100 Hz observation and interlock code. The injected signals
are input probes on recorded states, never a simulation of future motion.
"""
import argparse
from copy import deepcopy
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from v3_collect import write
from v3_travel_data import check, load, TravelRamp
from v3_travel_report import csv_rows
from v3_travel_suite import verify
from shantui_yard.v3_shadow import Shadow
from shantui_yard.v3_short import BUDGET
from shantui_yard.v3_travel import stop_candidate

# A single pulse five frames before the decision, in signed SI units.
# Pose jumps are added. Kinematic inputs are replaced with test values.
PULSES = {'remaining': (0, .026), 'hinge': (1, -.010), 'overspeed': (2, .016),
          'wheel_bias': (3, -.016), 'moving_receipt': (4, .016),
          'position_jump': (5, .011), 'yaw_jump': (7, .0045)}


def ready(window, reference=None):
    """Last 36 100 Hz inputs. Check pose stability independently of the LPV solver."""
    check(window.shape == (36, 8) and np.isfinite(window).all(), 'Missing stop history')
    flags = [stop_candidate(*row[:5]) for row in window]
    widths = np.ptp(window[:, 5:7], axis=0)
    result = bool(all(flags) and np.hypot(*widths) < .005 and
                  np.ptp(np.unwrap(window[:, 7])) < .002)
    if reference is not None:
        gate = reference(36)
        for row, valid in zip(window, flags):
            if valid:
                answer = gate.update(row[5:8], row[2])
            else:
                gate.reset()
                answer = False
        check(result == answer, 'Stop-window replay diverged from Standstill')
    return result


def stress_stop(window, reference=None):
    check(ready(window, reference), 'Original arrival not reproduced')
    blocked = {}
    for label, (axis, value) in PULSES.items():
        test = window.copy()
        test[-6, axis] = value+(test[-6, axis] if axis >= 5 else 0.)
        blocked[label] = not ready(test, reference)
    check(all(blocked.values()), 'Arrival granted on an invalid sample')
    return blocked


def reversal(ramp, data, start):
    """Replay 200 ms conditional on the same non-speed commands and measurements."""
    gear = -ramp.gear
    check(start % 5 == 0 and ramp.tick == start-1, 'Off-grid reversal')
    step = data.rows[start]
    speed_cap = step['path_pre']['speed_limit']
    motion = data.shadow['action'][start//5].copy()
    received = data.sent[start-1].copy()
    test = deepcopy(ramp)
    # A consistent but still moving actuator, not a forged mismatch.
    received[0] = ramp.gear*(float(BUDGET[0])+.001)
    test.last = received.copy()
    try:
        test.step(start, received, motion, gear, speed_cap, [step['obs'][z] for z in ('lift', 'curl')])
    except RuntimeError as err:
        check('Reversing under traction' in str(err), 'Unexpected interlock error')
    else:
        raise ValueError('Accepted reversal under traction')

    def rollout(flip):
        copy = deepcopy(ramp)
        prev = data.sent[start-1]
        for i in range(20):
            k = start+i
            row = data.rows[k]
            check(gear == (1 if row['path_pre']['forward'] else -1), 'Unexpected direction')
            command = None if k % 5 else data.shadow['action'][k//5].copy()
            if flip and i == 5:
                command[0] = -gear*.03  # 0.06 m/s against the new leg
            prev, status = copy.step(k, prev, command, gear, row['path_pre']['speed_limit'],
                                     [row['obs'][z] for z in ('lift', 'curl')])
            if not flip:
                check(np.max(abs(prev-data.sent[k])) < 2.e-6, 'Unperturbed reversal changed')
            if not status['lock']:
                check(prev[0]*gear > 0., 'Released without traction')
                return i
            check(abs(prev[0]) <= 1.e-6, 'Traction during confirmation')
        raise ValueError('No release during reversal probe')

    a, b = rollout(False), rollout(True)
    check(a == 5 and b == 15, 'Unexpected confirmation delays')
    return dict(start=start, normal_frames=a, flipped_frames=b, moving_target_rejected=True)


def replay(data, actor, nominal, reference=None):
    pending, turns = [], []
    ramp = TravelRamp('policy')
    with TemporaryDirectory() as work:
        recorder = Shadow(str(Path(work)/'unused'), nominal, travel=actor)
        history = []
        # EmptyComplete reports the arrival decision on the terminal input.
        # Unity no longer accepts an action on that tick. A loaded Raise
        # handover still includes the last transmitted policy command.
        last = int(data.ticks[-1]) if data.loaded else len(data.sent)
        for k in range(last+1):
            row = data.rows[k]
            m = row['obs']
            prev = data.sent[k-1] if k else None
            arrival = row['travel'].get('arrived', False)
            if arrival:
                for miss in (None, (k-2, *prev)):
                    try:
                        recorder.capture(row, miss)
                    except ValueError as exc:
                        check('Missing or stale Unity receipt' in str(exc), 'Wrong stale-ack rejection')
                    else:
                        raise ValueError('Accepted missing or delayed receipt')
            obs, cmd = recorder.capture(row, (k-1, *prev) if k else None)
            recorder.corrected = bool(row['cmd']['waiting'] or row['cmd']['reason'] or row['travel']['changed'])
            if k < data.ticks[0]:
                continue
            gear = int(obs[69])
            if ramp.gear is not None and gear != ramp.gear:
                turns.append(reversal(ramp, data, k))
            actual, _ = ramp.step(k, prev, cmd, gear, row['path_pre']['speed_limit'], (m['lift'], m['curl']))
            if k < len(data.sent):
                check(np.max(abs(actual-data.sent[k])) < 2.e-6, 'Action replay failed')
            else:
                check(arrival and row['travel']['writer'] == 'stop' and row['cmd']['done'],
                      'Unexpected unacknowledged terminal input')
            history.append((obs[68], m['gamma'], m['speed'], m['wheel_speed'], prev[0],
                            m['x'], m['y'], m['yaw']))
            if arrival:
                w = np.asarray(history[-36:], dtype=float)
                check(k % 5 == 4 and np.all(np.abs(actual[:2]) <= BUDGET[:2]), 'Invalid stop tick')
                pending.append(dict(tick=k, peak_speed=float(np.max(abs(w[:, 2]))),
                                    peak_wheel=float(np.max(abs(w[:, 3]))),
                                    planar_span_m=float(np.hypot(*np.ptp(w[:, 5:7], axis=0))),
                                    heading_span_rad=float(np.ptp(np.unwrap(w[:, 7]))),
                                    rejects_missing=True, rejects_delayed=True, **stress_stop(w, reference)))
                history.clear()
    return pending, turns


def report(root, nominal, out, *, reference=None):
    verify(root)
    actor = root/'selected/actor.npz'
    folder = root/'validation/policy'
    checked = json.loads((folder/'evaluation.json').read_text())
    stops, reversals = [], []
    for key, previous in checked.items():
        check(previous['passed'], 'Primary validation required')
        e = load(folder, key, actor, nominal)
        rows, turns = replay(e, actor, nominal, reference)
        check([s['tick'] for s in rows] == [r['tick'] for r in previous['legs']],
              'Arrival count or time changed')
        stops.extend(dict(trial=key, **s) for s in rows)
        reversals.extend(dict(trial=key, **s) for s in turns)
    check(len(stops) == 48 and len(reversals) == 20, 'Different test population')
    out.mkdir(parents=True, exist_ok=False)
    csv_rows(out/'stops.csv', stops)
    csv_rows(out/'reversals.csv', reversals)
    write(out/'summary.json', dict(stops=len(stops), reversals=len(reversals), rejected_pulses={
        k: sum(s[k] for s in stops) for k in PULSES}, invalid_receipts=2*len(stops),
        interlock_rejections=sum(r['moving_target_rejected'] for r in reversals),
        extra_wait_s=.01*min(r['flipped_frames']-r['normal_frames'] for r in reversals)))


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    for name in ('root', 'nominal', 'out'):
        p.add_argument(name, type=Path)
    p.add_argument('--lpv', action='store_true', help='Also check the installed ROS Standstill')
    args = p.parse_args()
    reference = None
    if args.lpv:
        from shantui_lpv import Standstill as reference
    report(args.root, args.nominal, args.out, reference=reference)
