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
        if scoop.stage == 'Scan':
            # The toe is fixed in the world, the blade has already moved.
            assert m.speed > .3 and scoop.position > .2
            m.scan = [2.9-scoop.position]*5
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
    scoop = Scoop(lambda *_: (0., 0.))
    m.left_n = 106000.
    for _ in range(25):
        scoop.step(m)
    with pytest.raises(RuntimeError, match='overload'):
        scoop.step(m)


def test_late_blade_stops_in_setup_lane_and_invalid_scan_never_enters_pile():
    m = measurement()
    scoop = Scoop(lambda m, remaining, limit, *_: (limit, 0.))
    for _ in range(420):
        m.speed, _, _, _ = scoop.step(m)  # both cylinders stuck
        m.wheel_speed = m.speed
    assert scoop.stage == 'Lower' and m.speed == 0.
    assert .70 < scoop.position < .80
    m.lift, m.curl = -.048, -.035
    for _ in range(55):
        scoop.step(m)
    assert scoop.stage == 'Scan'
    m.scan = [-1.]*5
    with pytest.raises(RuntimeError, match='sand face'):
        scoop.step(m)


@pytest.mark.parametrize("disturbed,expected", [(25, 'Scan'), (26, 'Lower')])
def test_rolling_tare_requires_thirty_valid_samples_in_the_last_fifty_five(disturbed, expected):
    m = measurement()
    m.lift, m.curl = -.048, -.035
    scoop = Scoop(lambda *_: (.45, 0.), m.lift, m.curl)
    scoop.speed = .45
    for i in range(55):
        m.speed = m.wheel_speed = .31 if i < disturbed else .45
        v, _, _, _ = scoop.step(m)
        assert v > .4
    assert scoop.stage == expected
    if expected == 'Scan':
        assert scoop.tare == pytest.approx(46780., rel=.015)


@pytest.mark.parametrize("advance,resistance,lift,curl,release", [
    (.71, .35, -.048, -.035, True),
    (.70, .50, -.048, -.035, False),
    (.76, .34, -.048, -.035, False),
    (.76, .50, -.039, -.035, False),
    (.76, .50, -.048, -.021, False),
])
def test_flat_cut_limit_reserves_space_only_for_a_loaded_level_blade(
        advance, resistance, lift, curl, release):
    m = measurement()
    m.lift, m.curl = lift, curl
    s = Scoop(None, lift, curl)
    s.stage, s.resistance = 'Fill', resistance
    s.progress_time = s.progress_at = s.contact_lip = s.contact_rear = 0.
    s.lip = advance
    feed = s._fill(m)
    assert (s.stage == 'Breakout') == release
    assert (feed == 0.) == release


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


def test_lidar_entry_rolls_bucket_and_rejects_early_slip():
    m = measurement()
    scoop = Scoop(lambda *args: (.4, 0.), -.048, -.035)
    scoop.stage = 'Scan'
    scoop.tare = 46780.
    scoop.set_entry(-.032)
    scoop.step(m)
    for _ in range(15):
        m.speed, _, m.lift, m.curl = scoop.step(m)
    assert m.curl == pytest.approx(-.032)
    scoop.stage = 'Probe'
    scoop.position = scoop.toe - m.reach - .09
    m.wheel_speed = .41
    m.speed = .08
    for _ in range(30):
        scoop.step(m)
    assert scoop.stage == 'Probe' and scoop.lip < scoop.toe
    scoop.position = scoop.toe - m.reach
    for _ in range(8):
        scoop.step(m)
    assert scoop.stage == 'Cut'


@pytest.mark.parametrize('stroke', [float('nan'), -.037, -.01])
def test_invalid_entry_tilt_does_not_actuate(stroke):
    scoop = Scoop(None)
    scoop.stage = 'Scan'
    with pytest.raises(RuntimeError, match='tilt stroke'):
        scoop.set_entry(stroke)


def test_steep_face_relief_precedes_slip_and_preserves_the_stall_stop():
    scoop = Scoop(None, lift=-.048, curl=-.033)
    scoop.stage = 'Scan'
    scoop.set_entry(-.033, .82)
    m = measurement()
    m.lift, m.curl = scoop.lift, scoop.curl
    scoop.stage = 'Cut'
    scoop.lip = .14
    scoop.progress_at = scoop.progress_time = scoop.contact_lip = scoop.contact_rear = 0.
    speed = scoop._fill(m)
    assert scoop.stage == 'Fill' and .45 < speed <= .62
    assert scoop.lift > -.048 and scoop.curl > -.033
    scoop.slip = .56
    assert scoop._fill(m) < .2
    scoop.stall = 126
    with pytest.raises(RuntimeError, match='Stalled'):
        scoop._fill(m)
