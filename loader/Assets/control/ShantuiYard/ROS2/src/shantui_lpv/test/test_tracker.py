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


def test_forward_gate_keeps_speed_when_switching_to_precision_lane():
    from shantui_planning.local import tail
    tracker = Tracker()
    reverse, forward = plan()
    tracker.start(reverse)
    with pytest.raises(ValueError):
        tracker.step(reverse.states[0], 0., through=.45)

    # Include the end of the prediction horizon beyond the staging line.
    leg = tail(forward, len(forward.s)-75)
    tracker.start(leg)
    pose, v = leg.states[0].copy(), 0.
    for _ in range(300):
        v, _, done = tracker.step(pose, v, through=.45)
        if done:
            break
        pose[0] += .01*v
    assert done and abs(pose[0]-7.) < .04
    assert v == pytest.approx(.45, abs=.03)
    next_v, _ = tracker.straight(8.70-pose[0], .49, 1.6, .105, 0., 0., 0., precision=True)
    assert abs(next_v-v) <= .01*tracker.max_accel + 1e-9


def test_hinge_unwinds_before_h03_after_lateral_slip():
    from shantui_planning.local import tail
    tracker = Tracker()
    leg = plan(True, -4.28, -1.70)[1]
    tracker.start(tail(leg, len(leg.s)-56))
    # Second load in the dry sand demo, 0.495 m before the H03 gate.
    x, y, yaw, gamma = 6.50507, -7.81769, .04015, -.04307
    v = tracker.applied_v = .4485
    for _ in range(150):
        v, rate, done = tracker.step((x, y, yaw, gamma), v, through=.45)
        assert v > .3
        if done:
            break
        x += .01*v*cos(yaw)
        y += .01*v*sin(yaw)
        yaw += .01*(v*sin(gamma)-1.17*rate)/(1.17+1.48*cos(gamma))
        gamma += .01*rate
    assert done and abs(gamma) < .01 and abs(yaw) < .03


def test_reverse_recovers_heading_before_the_next_forward_leg():
    from shantui_planning.local import nearest, tail
    leg = plan(False, -5.58, 2.55)[0]
    # Empty return after the second delivery, with lateral slip and full lock.
    x, y, yaw, gamma, speed = .73719, -10.11346, .85033, -.39013, -1.2941
    tracker = Tracker()
    tracker.start(tail(leg, nearest(leg, (x, y))))
    tracker.applied_v, tracker.applied_rate = -1.3269, .0029
    for _ in range(500):
        cmd, rate, done = tracker.step((x, y, yaw, gamma), speed)
        if done:
            break
        speed += max(-.036, min(.036, cmd-speed))
        x += .01*speed*cos(yaw)
        y += .01*speed*sin(yaw)
        yaw += .01*(speed*sin(gamma)-1.17*rate)/(1.17+1.48*cos(gamma))
        gamma += .01*rate
    assert done and abs(speed) < .025 and abs(gamma) < .009
    assert abs(yaw-leg.states[-1, 2]) < .04


def test_return_bend_keeps_progress_after_a_displaced_cusp():
    # Recorded start of the third approach to S02, after lateral slip in reverse.
    tracker = Tracker()
    tracker.start(plan(False, -5.58, 2.55)[1])
    x, y, yaw, gamma, speed = -.70813, -12.04601, .92081, .00138, .0002
    for i in range(1200):
        cmd, rate, done = tracker.step((x, y, yaw, gamma), speed, through=.45)
        if i >= 65:
            assert cmd > .20
        if done:
            break
        speed += max(-.036, min(.036, cmd-speed))
        x += .01*speed*cos(yaw)
        y += .01*speed*sin(yaw)
        yaw += .01*(speed*sin(gamma)-1.17*rate)/(1.17+1.48*cos(gamma))
        gamma += .01*rate
    assert done and abs(x-2.55) < .05 and abs(yaw-pi/2) < .02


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


def test_standstill_across_minus_pi():
    stop = Standstill(4)
    for i in range(4):
        ready = stop.update((3., -12., (-1)**i * (pi-.0001)), 0.)
    assert ready
    assert not stop.update((3., -12., -pi+.007), 0.)


@pytest.mark.parametrize('forward', [False, True])
def test_low_speed_leg_keeps_limit_after_local_rejoin(forward):
    from dataclasses import replace
    from shantui_planning.local import arrival, tail
    leg = tail(replace(plan()[int(forward)], speed_limit=.65), 40)
    assert leg.speed_limit == .65
    assert arrival(leg.s, leg.s[-1], 0., forward, speed_limit=leg.speed_limit)[-1] > leg.s[-1]/.65
    tracker = Tracker()
    tracker.start(leg)
    assert np.max(abs(tracker._window(0., 0.)[1][:,0])) <= .650001
    tracker.applied_v = .65 if forward else -.65
    # Even a large tracking correction at the first sample must respect the cap.
    for i in range(8):
        v, _, _ = tracker.step(leg.states[i], tracker.applied_v)
        assert abs(v) <= .65
    for bad in (0., -1., np.nan, 2.):
        with pytest.raises(ValueError):
            replace(leg, speed_limit=bad)
