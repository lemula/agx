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
    for _ in range(3000):
        stages.add(scoop.stage)
        if scoop.position >= 2.9:
            m.left_n = m.right_n = (46780. + 900. * 66.8) / 2.
        m.speed, _, m.lift, m.curl = scoop.step(m)
        m.wheel_speed = m.speed
        if scoop.done:
            break
    assert scoop.done and scoop.samples == 100 and scoop.estimate == pytest.approx(900.)
    assert stages == {'Lower', 'Scan', 'Approach', 'Probe', 'Cut',
                      'Fill', 'Breakout', 'Reverse', 'Weigh'}
    assert legs == [1, -1]
    assert scoop.contact_rear - scoop.position >= 1.75
    assert scoop.step(m) == (0., 0., *CARRY)


def test_slip_reduces_feed_and_lifts():
    _, feed, lift, _ = admittance(.3, .35, .02, False, False)
    engaged, feed2, lift2, _ = admittance(.3, .35, .4, False, False)
    assert engaged and feed2 < feed and lift2 > lift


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
