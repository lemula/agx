"""Sequencer regression with a synthetic 100 Hz actuator, independent of Unity."""
from types import SimpleNamespace

import pytest
from shantui_scoop import Scoop, CARRY, admittance


def measurement():
    return SimpleNamespace(speed=0., wheel_speed=0., gamma=0., lift=0., curl=0.,
                           split=0., left_n=23390., right_n=23390., curl_n=0.,
                           lip_height=.05, heel_height=.05, reach=5., x=.05,
                           y=-5.58, yaw=1.57, scan=[2.9] * 5)


def test_bite_and_retreat():
    legs = []

    def travel(m, remaining, limit, taper, minimum, new_leg):
        direction = 1 if remaining > 0. else -1
        if new_leg:
            legs.append(direction)
        return direction * min(limit, max(minimum, abs(remaining) * taper)), 0.

    scoop, m = Scoop(travel), measurement()
    stages = set()
    overlap = 0
    for _ in range(3000):
        stages.add(scoop.stage)
        if scoop.position >= 2.9:
            m.left_n = m.right_n = (46780. + 900. * 66.8) / 2.
        old = m.lift
        m.speed, _, m.lift, m.curl = scoop.step(m)
        m.heel_height = .05+6.7*(m.lift+.048)
        m.lip_height = m.heel_height+2.5*(m.curl+.035)
        if m.speed < -.08 and m.lift-old > .0001:
            overlap += 1
        m.wheel_speed = m.speed
        if scoop.done:
            break
    assert scoop.done and scoop.samples == 100 and scoop.estimate == pytest.approx(900.)
    assert stages == {'Lower', 'Scan', 'Approach', 'Probe', 'Cut',
                      'Fill', 'Breakout', 'Reverse', 'Weigh'}
    assert legs == [1, -1]
    assert overlap >= 80
    assert scoop.contact_rear - scoop.position >= 1.75
    assert scoop.step(m) == (0., 0., *CARRY)


def test_slip_reduces_feed_and_lifts():
    _, feed, lift, _ = admittance(.3, .35, .02, False, False)
    engaged, feed2, lift2, _ = admittance(.3, .35, .4, False, False)
    assert engaged and feed2 < feed and lift2 > lift


def test_bite_limit_leaves_transfer_freeboard_without_changing_force_law():
    m = measurement()
    for limit, expected in ((1.31, 'Breakout'), (1.39, 'Fill')):
        s = Scoop(None, max_advance=limit)
        s.stage = 'Fill'
        s.progress_time = s.progress_at = 0.
        s.lip, s.contact_lip, s.contact_rear = 1.32, 0., 0.
        s._fill(m)
        assert s.stage == expected
    with pytest.raises(ValueError):
        Scoop(None, max_advance=1.5)


def test_overload_and_wrong_direction():
    scoop, m = Scoop(lambda *_: (-.3, 0.)), measurement()
    with pytest.raises(RuntimeError, match='Unsafe travel command'):
        scoop._track(m, 1., .83, .7, .41)
    m.left_n = 106000.
    for _ in range(25):
        scoop.step(m)
    with pytest.raises(RuntimeError, match='overload'):
        scoop.step(m)


def test_unstable_weighing_cannot_complete():
    scoop, m = Scoop(None, *CARRY), measurement()
    m.lift, m.curl = CARRY
    scoop.stage = 'Weigh'
    for _ in range(147):
        scoop.step(m)
    assert scoop.samples == 99
    m.speed = .03
    scoop.step(m)
    assert not scoop.done and scoop.samples == 0
    m.speed = 0.
    with pytest.raises(RuntimeError, match="Insufficient load"):
        for _ in range(148):
            scoop.step(m)


def test_spill_before_lidar_toe_does_not_initiate_curl():
    s = Scoop(None)
    s.stage = 'Probe'
    s.toe, s.tare = 5.6, 46780.
    m = measurement()
    m.left_n = m.right_n = 29000.
    for _ in range(40):
        s.step(m)
    assert s.force > s.tare + 4400 and s.stage == 'Probe'
    s.position = .55
    for _ in range(8):
        s.step(m)
    assert s.stage == 'Cut'


def test_strong_early_resistance_stops_probe():
    s = Scoop(None)
    s.stage = 'Probe'
    s.toe, s.tare = 5.6, 46780.
    m = measurement()
    m.left_n = m.right_n = 78000.
    with pytest.raises(RuntimeError, match="resistance"):
        for _ in range(30):
            s.step(m)


def test_grade_following_clears_debris_then_returns_to_cut():
    m = measurement()
    s = Scoop(None, lift=-.048, curl=-.035)
    # Approximate local vertical linkage gain around the low cutting pose.
    for gap, aim in [(1.5, .15), (.1, .047)]:
        for _ in range(100):
            m.lip_height = m.heel_height = .047 + 6.*(s.lift+.048)
            previous = s.lift
            s._clearance(m, gap)
            assert abs(s.lift-previous) <= .00086
        assert m.lip_height == pytest.approx(aim, abs=.002)
    s.elapsed = 101
    m.lip_height = .003
    with pytest.raises(RuntimeError,match='Ground clearance'):
        s.step(m)
