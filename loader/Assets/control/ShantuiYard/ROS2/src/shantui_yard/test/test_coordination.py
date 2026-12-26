"""100 Hz interlocks for concurrent traction, lift and curl, without Unity."""
from types import SimpleNamespace

import pytest

from shantui_scoop import CARRY, Coordination, Scoop
from shantui_yard.mission import Mission


def rig(stage, x=7., lift=.40, curl=.095):
    job = Mission()
    job.fill = SimpleNamespace(estimate=900., slip=0., advance=1.)
    job.stage, job.lift, job.curl = stage, lift, curl
    m = SimpleNamespace(x=x, y=-7.8, yaw=0., gamma=0., speed=0., wheel_speed=0.,
                        lift=lift, curl=curl, split=0., left_n=23390., right_n=23390.,
                        curl_n=0., reach=5., lip_height=2.8, heel_height=2.6,
                        hopper_id='H03', hopper_kg=900., free_height=1.2,
                        stop=False, valid=True, enabled=True, clear=True)
    return job, m, SimpleNamespace()


@pytest.mark.parametrize('field,unsafe', [
    ('speed', -.035), ('wheel_speed', .045), ('lift', .0279),
    ('curl', .0819), ('lip_height', .819), ('heel_height', .529),
])
def test_breakout_requires_four_consecutive_safe_samples(field, unsafe):
    _, m, _ = rig('Scoop', lift=.028, curl=.082)
    m.lip_height, m.heel_height = .82, .53
    scoop = Scoop(lambda *args: (-.6, 0.), m.lift, m.curl)
    scoop.stage, scoop.contact_lip, scoop.contact_rear = 'Breakout', m.reach, 0.
    good = getattr(m, field)
    for value in [good]*3 + [unsafe] + [good]*3:
        setattr(m, field, value)
        assert scoop.step(m)[0] == 0. and scoop.stage == 'Breakout'
    _, _, last_lift, last_curl = scoop.step(m)
    assert scoop.stage == 'Reverse'
    speed, _, lift, curl = scoop.step(m)
    assert speed < 0. and last_lift < lift < CARRY[0] and curl > last_curl


def test_pullout_lift_follows_distance_and_speed_cap_follows_feedback():
    policy = Coordination()
    _, m, _ = rig('Scoop', lift=.040)
    start, slow = policy.extraction(m, 0., m.lift)
    m.lift = .053
    mid, faster = policy.extraction(m, .70, start)
    m.lift = CARRY[0]
    same_mid, fast = policy.extraction(m, .70, start)
    end, _ = policy.extraction(m, 2., start)
    assert start < mid == same_mid < end and end == pytest.approx(CARRY[0])
    assert 0. < slow < faster < fast <= .68


@pytest.mark.parametrize('field,value,error', [
    ('lift', .036, 'Lift lag'), ('curl', .087, 'Lift lag'),
    ('lip_height', .719, 'clearance'), ('heel_height', .459, 'clearance'),
    ('curl', .073, 'clearance'),
])
def test_pullout_aborts_on_lag_or_lost_clearance(field, value, error):
    _, m, _ = rig('Scoop', lift=CARRY[0])
    setattr(m, field, value)
    with pytest.raises(RuntimeError, match=error):
        Coordination().extraction(m, 1., .036)


@pytest.mark.parametrize('field,unsafe', [
    ('lift', .2549), ('curl', .0909), ('heel_height', 1.849),
    ('lip_height', 1.849), ('speed', .025),
])
def test_approach_waits_for_measured_clearance_then_continues_lifting(field, unsafe):
    job, m, c = rig('Raise', lift=.255)
    good = getattr(m, field)
    setattr(m, field, unsafe)
    job.update(m, c)
    assert c.stage == 'Raise' and c.speed == 0.
    setattr(m, field, good)
    job.update(m, c)
    assert c.stage == 'Dock'
    # A small dip below entry clearance is tolerated once moving.
    m.lip_height = 1.80
    job.update(m, c)
    assert c.speed > 0. and m.lift < c.lift < .40


@pytest.mark.parametrize('stage', ['Dock', 'Tip', 'RollBack', 'BackClear'])
@pytest.mark.parametrize('field,value', [('lip_height', 1.749), ('heel_height', 1.749), ('lift', .239)])
def test_rim_protection_is_continuous(stage, field, value):
    job, m, c = rig(stage, x=8.7)
    job.withdraw_x = m.x
    setattr(m, field, value)
    with pytest.raises(RuntimeError, match='rim clearance'):
        job.update(m, c)
    assert job.stage == stage and job.delivered == 0


def test_dock_rejects_lift_lag_before_discharge():
    job, m, c = rig('Dock', x=8.26, lift=.374)
    with pytest.raises(RuntimeError, match='Lift lag'):
        job.update(m, c)


@pytest.mark.parametrize('lift,curl', [(.398, .095), (.40, .092)])
def test_stopped_loader_cannot_tip_until_final_posture(lift, curl):
    job, m, c = rig('Dock', x=8.69, lift=lift, curl=curl)
    for _ in range(29):
        job.update(m, c)
        assert c.stage == 'Dock' and c.speed == 0.
    with pytest.raises(RuntimeError, match='discharge posture'):
        job.update(m, c)


@pytest.mark.parametrize('field,unsafe', [('curl', -.056), ('lip_height', 2.40), ('speed', -.025)])
def test_rollback_overlaps_reverse_but_lowering_needs_actual_retreat(field, unsafe):
    job, m, c = rig('RollBack', x=8.68, curl=-.055)
    good = getattr(m, field)
    setattr(m, field, unsafe)
    job.update(m, c)
    assert c.stage == 'RollBack' and c.speed == 0.
    setattr(m, field, good)
    job.update(m, c)
    assert c.stage == 'BackClear' and job.withdraw_x == m.x
    for _ in range(20):
        job.update(m, c)
        assert c.speed < 0. and c.curl > m.curl and c.lift == .40
    m.x -= .10
    job.update(m, c)
    assert c.speed < 0. and c.lift < .40 and c.curl > m.curl
    m.x = job.withdraw_x - .71
    m.curl = .044
    with pytest.raises(RuntimeError, match='Rollback lag'):
        job.update(m, c)


def test_lowering_floor_held_until_clear_and_rechecked_while_rolling():
    job, m, c = rig('BackClear', x=7.13, lift=.255)
    job.withdraw_x = 8.68
    m.speed = -.23
    job.update(m, c)
    assert c.stage == 'BackClear' and c.lift >= .255
    m.x = 7.10
    job.update(m, c)
    assert c.stage == 'LowerClear' and c.speed < 0. and c.lift == pytest.approx(.255)
    job.update(m, c)
    assert c.speed < 0. and c.lift < .255
    m.x = 7.13
    with pytest.raises(RuntimeError, match='not clear'):
        job.update(m, c)


def test_lowering_reaches_carry_before_the_weighing_stop():
    job, m, c = rig('RollBack', x=8.68, curl=-.055)
    overlap = 0
    for _ in range(950):
        job.update(m, c)
        if m.lift > .072 and c.stage == 'LowerClear':
            assert m.speed < -.08 and c.speed < -.08
            if c.lift < m.lift:
                overlap += 1
        if c.stage == 'Verify':
            break
        m.lift, m.curl, m.speed = c.lift, c.curl, c.speed
        m.x += .01*m.speed
    assert overlap > 200 and c.stage == 'Verify'
    assert m.x == pytest.approx(6.45, abs=.03) and abs(m.speed) < .025
    assert (m.lift, m.curl) == pytest.approx(CARRY)


@pytest.mark.parametrize('speed', [-.15, .65])
def test_previous_forward_command_does_not_authorize_rollback_or_overspeed(speed):
    job, m, c = rig('Raise', lift=.28)
    job.v, m.speed = .45, speed
    job.update(m, c)
    assert c.stage == 'Raise' and c.speed == 0.


@pytest.mark.parametrize('stage', ['EnterBay', 'Lower'])
def test_moving_blade_has_no_initial_grace_period_for_ground_clearance(stage):
    job, m, c = rig(stage, lift=-.048, curl=-.035)
    m.speed, m.heel_height = .42, .003
    with pytest.raises(RuntimeError, match='Ground clearance'):
        if stage == 'EnterBay':
            job.update(m, c)
        else:
            Scoop(None, m.lift, m.curl).step(m)


@pytest.mark.parametrize('reach,yaw,gamma,curl', [
    (5.50, 0., 0., .095), (5., .055, .04, .095),
    (5., -.055, -.04, .095), (5., 0., 0., .089),
])
def test_stop_alone_does_not_clear_teeth_or_outside_corner(reach, yaw, gamma, curl):
    job, m, c = rig('BackClear', x=7.02, lift=.255, curl=curl)
    job.withdraw_x = 8.68
    m.reach, m.yaw, m.gamma = reach, yaw, gamma
    for _ in range(29):
        job.update(m, c)
    with pytest.raises(RuntimeError, match='not clear'):
        job.update(m, c)
    assert job.stage == 'BackClear' and job.lift == .255
