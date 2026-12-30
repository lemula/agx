"""Independent audit of the boundary below the four Unity setpoints.

Drive readings are stored in a separate file. Never return any of these
motor or limiter values to the observation encoder.
"""
import csv

import numpy as np

from v3_trace import check


DRIVE = '../LPV_MPC/Shantui/ShantuiElectricDrive.cs'
FIELDS = ('tick', 'velocity', 'rate', 'previous', 'desired', 'target',
          'steer_limits', 'left_limits', 'right_limits', 'curl_limits')


def reconstruct(data, sent, gamma):
    n = len(sent)
    check(data.shape == (n, len(FIELDS)) and np.isfinite(data).all()
          and np.array_equal(data[:, 0], np.arange(n)), 'Incomplete electric drive trace')
    flags = data[:, 6:].astype(int)
    check(((data[:, 6:] == flags) & (flags >= 0) & (flags <= 7)).all(), 'Bad servo limit mask')
    speed, rate, prev, desired, target = data[:, 1:6].T.astype(np.float32)
    v, w = sent[:, :2].T.astype(np.float32)
    g = np.asarray(gamma, dtype=np.float32)
    # Same signed steering logic as ShantuiElectricDrive.Drive. Verify
    # continuity first, then check each bounded quantity independently.
    requested = np.clip(w, -.30, .30)
    blocked = (requested*g > 0.) & (abs(g) >= np.float32(.401))
    requested[blocked] = 0.
    old = np.r_[np.float32(0.), speed[:-1]]
    integral = desired+np.float32(.01)*rate
    expected = np.column_stack((old+np.clip(v-old, -.04, .04), requested,
                                np.r_[g[0], target[:-1]], np.clip(prev, g-.03, g+.03),
                                np.clip(integral, -.4, .4)))
    check(np.max(abs(expected-data[:, 1:6])) < 2.e-6, 'Electric drive replay disagrees with receipts')
    # Small position errors in trajectory control are unrelated to a
    # command change. Separate motor-speed saturation from joint guards.
    return dict(hinge_block=blocked, target_clamp=abs(integral-target) > 1.e-6,
                windup_clamp=abs(prev-desired) > 1.e-6, rate_delta=abs(w-rate),
                velocity_delta=abs(v-speed), range_stop=(flags & 5) != 0,
                motor_limit=(flags & 2) != 0)


def read(folder, name, sent, rows):
    with (folder/(name+'.drive.csv')).open() as stream:
        lines = csv.reader(stream)
        check(tuple(next(lines)) == FIELDS, 'Wrong electric drive schema')
        data = np.array(list(lines), dtype=np.float64)
    return reconstruct(data, sent, [r['obs']['gamma'] for r in rows[:len(sent)]])


def intervention(d):
    changed = d['hinge_block'] | d['target_clamp'] | d['windup_clamp'] | d['range_stop'].any(1)
    return changed | (d['velocity_delta'] > 1.e-6) | (d['rate_delta'] > 1.e-6)


def summarize(drive, ticks, delta, locks):
    if drive is None:
        return None
    d = {key: value[ticks] for key, value in drive.items()}
    changed = intervention(d)
    motor = d['motor_limit'].any(1)
    result = dict(steps=len(ticks), **{k: int(d[k].sum()) for k in
                  ('hinge_block', 'target_clamp', 'windup_clamp')},
                  range_stop_axis=d['range_stop'].sum(0).tolist(),
                  motor_limit_axis=d['motor_limit'].sum(0).tolist(),
                  motor_limit_any=int(motor.sum()), drive_guard=int(changed.sum()),
                  speed_limited=int((d['velocity_delta'] > 1.e-6).sum()),
                  rate_limited=int((d['rate_delta'] > 1.e-6).sum()))
    if delta is not None:
        upper = delta.max(1) > .01
        combined = upper | changed
        result.update(combined=int(combined.sum()), combined_outside=int((combined & ~locks).sum()),
                      with_motor=int((combined | motor).sum()),
                      with_motor_outside=int(((combined | motor) & ~locks).sum()))
    return result
