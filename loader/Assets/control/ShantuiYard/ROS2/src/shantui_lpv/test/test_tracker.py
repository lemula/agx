from math import cos, sin, pi

import numpy as np
import pytest

from shantui_lpv import Standstill, Tracker
from shantui_planning import plan


@pytest.mark.parametrize("offset", [0., -.08, .08])
def test_cycle(offset):
    # Independent 100 Hz kinematics with finite wheel acceleration.
    tracker = Tracker()
    x, z, yaw, g = .05+offset, -4.1, pi/2, 0.
    v = 0.
    errors = []
    for leg in plan()+plan(False):
        tracker.start(leg)
        for _ in range(2200):
            speed, w, done = tracker.step((x,z,yaw,g),v)
            assert abs(w) <= .28
            assert 0 <= (speed if leg.forward else -speed) <= 1.46
            errors.append(tracker.error)
            if done:
                assert abs(v)<.025
                break
            v += max(-.036, min(.036, speed-v))
            x += .01*v*cos(yaw)
            z += .01*v*sin(yaw)
            yaw += .01*(v*sin(g)-1.17*w)/(1.17+1.48*cos(g))
            g += .01*w
        assert done
        assert np.linalg.norm(leg.states[-1][:2]-[x,z]) < .04
    assert np.sqrt(np.mean(np.square(errors))) < .025
    assert tracker.solves >= 120


def test_failure_and_switch():
    tracker = Tracker()
    tracker.start(plan()[0])
    with pytest.raises(RuntimeError):
        tracker.step((5., -4., pi/2, 0.), 0.)
    for i in range(20):
        v, w = tracker.straight(.6, .42, 1., .15, 0., 0., 0., i==0)
        assert 0 < v <= .42 and abs(w)<.08
    assert tracker.solves == 1
    v, _ = tracker.straight(-.6, .42, 1., .15, 0., 0., 0., True)
    assert -.42 <= v < 0.


def test_mpc_output_is_slew_limited_between_solver_updates():
    tracker = Tracker()
    values = []
    for i in range(80):
        speed, rate = tracker.straight(4., .49, 1.6, .105, 0., 0., 0., i == 0,
                                       precision=True)
        values.append((speed, rate))
    delta_v = np.diff(np.asarray(values)[:, 0])
    delta_rate = np.diff(np.asarray(values)[:, 1])
    assert np.max(np.abs(delta_v)) <= tracker.max_accel*.01 + 1e-9
    assert np.max(np.abs(delta_rate)) <= tracker.max_rate_accel*.01 + 1e-9
    switched, _ = tracker.straight(-1., .49, 1.6, .105, 0., 0., 0., True,
                                   precision=True)
    assert switched < 0.


def test_hold_decays_internal_command_before_resume():
    tracker = Tracker()
    for i in range(20):
        tracker.straight(4., .49, 1.6, .105, 0., 0., 0., i == 0,
                         precision=True)
    before = abs(tracker.applied_v)
    for _ in range(10):
        speed, rate = tracker.hold()
        assert abs(speed) < before and abs(rate) <= tracker.max_rate_accel*.01
        before = abs(speed)
    tracker.reset_command()
    assert tracker.applied_v == tracker.applied_rate == 0.


@pytest.mark.parametrize('axis,delta', [(0, -.006), (1, .012), (2, -.006)])
def test_no_lift_with_stopped_wheels_and_body_drift(axis, delta):
    # Like the old H03 failure, both wheel speed and hinge feedback look settled.
    leg = plan()[1]
    tracker = Tracker()
    from shantui_planning.local import tail
    tracker.start(tail(leg, len(leg.s)-40))
    pose = leg.states[-1].copy()
    for i in range(28):
        pose[axis] += delta/28
        v, _, done = tracker.step(pose, 0.)
        assert v == 0. and not done
    for _ in range(26):
        _, _, done = tracker.step(pose, 0.)
    assert done


def test_rollback_resets_dwell_and_recovers_at_creep_speed():
    from shantui_planning.local import tail
    leg = plan()[1]
    tracker = Tracker()
    tracker.start(tail(leg, len(leg.s)-40))
    pose = leg.states[-1].copy()
    for _ in range(20):
        assert not tracker.step(pose, 0.)[2]
    pose[0] -= .055
    cmds = [tracker.step(pose, 0.) for _ in range(6)]
    assert not any(c[2] for c in cmds)
    assert 0. < cmds[-1][0] <= .11
    assert tracker.solves == 6


def test_precision_mode_uses_fast_feedback_and_separate_heading_cost():
    tracker = Tracker()
    for i in range(20):
        v, w = tracker.straight(1., .49, 1.6, .105, .025, -.012, 0., i == 0, precision=True)
        assert 0 < v <= .49 and abs(w) <= .08
    assert tracker.solves == 4
    assert tracker.docking.q[2,2] > tracker.line.q[2,2]
    assert tracker.approach.qf[2,2] > tracker.turn.qf[2,2]


def test_one_grid_step_does_not_restart_after_braking():
    from shantui_planning.local import tail
    leg = plan()[1]
    tracker = Tracker()
    tracker.start(tail(leg, len(leg.s)-40))
    for j in range(35):
        x = leg.states[-3-j%2]
        speed, _, done = tracker.step(x, 0.)
        assert speed == 0. and not done


def test_slide_recorded_at_h03_rejects_zero_wheel_speed():
    # Logged estimator snapshots at 35.60 .. 35.78 s of avoidance_guard.csv.
    # Hold XY between wall scans and interpolate the gyro heading. Even if
    # the wheel stays locked for another 70 ms this is not a settled body.
    stop = Standstill()
    for i in range(26):
        xy = (6.98744, -7.77705) if i < 10 else (6.98326, -7.77059)
        yaw = np.interp(i, [0, 5, 10, 15, 18], [-.010293, -.012328, -.013981, -.015253, -.015936])
        assert not stop.update((*xy, yaw), 0.)
    for _ in range(26):
        ready = stop.update((*xy, yaw), 0.)
    assert ready
