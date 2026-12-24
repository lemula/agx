"""Check mission interlocks with the actual planner and idealized sensor feedback."""
from math import copysign, pi
from types import SimpleNamespace

import pytest

from shantui_scoop import CARRY
from shantui_yard.mission import Mission


class MeasuredBite:
    """The scoop controller has its own tests. Inject a stable 900 kg payload here."""
    stage, done, estimate, advance, slip = 'Weigh', True, 900., 1., 0.

    def __init__(self, *args, **kwargs):
        pass

    def step(self, m):
        return 0., 0., *CARRY


class IdealTracker:
    solves, error, reference = 0, 0., (0., 0.)

    def start(self, leg):
        self.reference = leg.states[-1]

    def step(self, pose, speed):
        return 0., 0., True

    def straight(self, remaining, limit, *args, precision=False):
        return copysign(limit, remaining), 0.


def rig(initial=0.):
    mission = Mission(tracker=IdealTracker(), scoop=MeasuredBite)
    state = SimpleNamespace(x=.05, y=-5.58, yaw=pi/2, gamma=0., speed=0., wheel_speed=0.,
                            lift=0., curl=0., split=0., left_n=23390., right_n=23390.,
                            curl_n=0., reach=5., lip_height=.1, heel_height=.1,
                            hopper_id='H03', hopper_kg=initial, free_height=1.8,
                            stop=False, valid=True, enabled=True, clear=True)
    return mission, state, SimpleNamespace()


def run_cycle(mission, m, cmd, gain=900., residual=0.):
    phases = []
    for _ in range(15000):
        stage = mission.stage
        m.heel_height = .42+6.*m.lift
        m.lip_height = m.heel_height+2.*m.curl
        if not phases or phases[-1] != stage:
            phases.append(stage)
        if stage in ('ExitBay', 'EnterDock', 'ExitDock', 'EnterBay'):
            m.x, m.y, m.yaw, m.gamma = mission.tracker.reference
        mission.update(m, cmd)
        if stage == 'Tip':
            assert abs(m.speed) < .04 and m.lift > .3
        if stage == 'Tip' and mission.stage == 'RollBack':
            assert m.curl < 0.
            m.hopper_kg += gain
            m.left_n = m.right_n = (46780. + 66.8 * residual) / 2.
        m.lift, m.curl, m.speed = cmd.lift, cmd.curl, cmd.speed
        m.x += m.speed * .01
        if cmd.done:
            return phases
    pytest.fail("Mission did not stop")


def test_three_verified_loads_and_stop():
    mission, m, cmd = rig()
    phases = run_cycle(mission, m, cmd)
    assert cmd.hold and cmd.success and cmd.speed == 0.
    assert cmd.delivered == 3 and cmd.cycle == 3 and m.hopper_kg == 2700.
    assert phases.count('EnterBay') == 2
    discharge = ['Raise', 'Dock', 'Tip', 'RollBack', 'BackClear', 'LowerClear', 'Verify']
    assert [p for p in phases if p in discharge] == discharge * 3
    assert (m.lift, m.curl) == pytest.approx(CARRY, abs=.002)


def test_capacity_rechecked_before_returning():
    mission, m, cmd = rig(initial=2400.)
    phases = run_cycle(mission, m, cmd)
    assert cmd.stage == 'Full' and cmd.delivered == 1 and cmd.hold and not cmd.success
    assert 'ExitDock' not in phases


@pytest.mark.parametrize('field, value', [
    ('stop', True), ('hopper_id', 'H04'), ('enabled', False), ('valid', False),
    ('clear', False), ('free_height', .02), ('hopper_kg', 4500.), ('hopper_kg', float('nan')),
])
def test_reject_unsafe_start(field, value):
    mission, m, cmd = rig()
    setattr(m, field, value)
    with pytest.raises(RuntimeError):
        mission.update(m, cmd)
    assert mission.delivered == 0 and mission.fill is None


@pytest.mark.parametrize('gain,residual', [(650., 0.), (900., 150.)])
def test_small_gain_or_large_residual_never_counts(gain, residual):
    mission, m, cmd = rig()
    with pytest.raises(RuntimeError, match='Unload'):
        run_cycle(mission, m, cmd, gain=gain, residual=residual)
    assert mission.delivered == 0


def test_emergency_stop_preempts_discharge():
    mission, m, cmd = rig()
    mission.update(m, cmd)
    mission.stage, m.stop = 'Tip', True
    with pytest.raises(RuntimeError):
        mission.update(m, cmd)
    assert mission.delivered == 0 and mission.curl == CARRY[1]


def test_weighing_restarts_after_motion_and_rejects_unstable_platform():
    mission, m, cmd = rig()
    mission.update(m, cmd)
    mission.stage = 'Verify'
    m.lift, m.curl = CARRY
    m.hopper_kg = 900.
    for _ in range(99):
        mission.update(m, cmd)
    m.speed = .1
    mission.update(m, cmd)
    m.speed = 0.
    for _ in range(99):
        mission.update(m, cmd)
    assert cmd.delivered == 0
    for i in range(120):
        m.hopper_kg = 850. if i % 2 else 950.
        mission.update(m, cmd)
    assert cmd.delivered == 0 and cmd.stage == 'Verify'


def test_indoor_hopper_id_is_mandatory_before_lift():
    mission, m, cmd = rig()
    mission.indoor = True
    m.hopper_id = ''
    mission.update(m, cmd)
    mission.stage = 'Raise'
    with pytest.raises(RuntimeError, match='hopper ID'):
        mission.update(m, cmd)
    assert mission.lift == CARRY[0]


@pytest.mark.parametrize('field,value', [('y', -7.72), ('yaw', .031), ('gamma', -.011)])
def test_staging_interlock_before_lifting(field, value):
    job, m, command = rig()
    job.lift, job.curl = CARRY
    job.stage = 'EnterDock'
    m.x, m.y, m.yaw = 7., -7.8, 0.
    setattr(m,field,value)
    with pytest.raises(RuntimeError, match='pre-lift'):
        job.update(m, command)
    assert job.stage == 'EnterDock' and job.lift == CARRY[0]


def test_original_h03_yaw_guard_still_blocks_discharge():
    job, m, command = rig()
    job.stage = 'Dock'
    m.x, m.y, m.yaw = 7.05173, -7.67860, -.090863
    with pytest.raises(RuntimeError, match='H03 corridor'):
        job.update(m, command)
    assert job.stage == 'Dock' and job.delivered == 0


def test_pre_lift_projection_distinguishes_convergence_from_divergence():
    job, m, _ = rig()
    m.x, m.y, m.yaw, m.gamma = 6.97925, -7.72258, -.02496, -.00381
    assert job._aligned(m)
    m.yaw = .02496
    assert not job._aligned(m)


def test_tip_requires_pose_stability_even_when_wheels_stop():
    job, m, c = rig()
    job.fill = MeasuredBite()
    job.stage = 'Dock'
    job.lift = m.lift = .40
    job.curl = m.curl = .095
    m.lip_height = m.heel_height = 2.85
    m.x, m.y, m.yaw = 8.685, -7.8, 0.
    for _ in range(40):
        m.yaw += .00015
        job.update(m, c)
        assert job.stage == 'Dock'
    for _ in range(30):
        job.update(m, c)
    assert job.stage == 'Tip'


def test_raise_rechecks_alignment_before_advancing_lift():
    job, m, c = rig()
    job.stage, job.lift = 'Raise', .08
    m.x, m.y, m.yaw, m.lift = 7., -7.8, .035, .08
    with pytest.raises(RuntimeError, match='alignment lost'):
        job.update(m, c)
    assert job.lift == .08 and job.delivered == 0


def test_lpv_mid_reverse_replan_and_rejoin():
    """Run the real mission and LPV solver on an independent kinematic plant."""
    from math import cos, sin, hypot
    from shantui_interfaces.msg import ObstacleTrack, YardCommand, YardState
    from rclpy.serialization import deserialize_message, serialize_message

    job = Mission(indoor=True)
    m = YardState(x=.05, y=-4.37, yaw=pi/2, lift=.07, curl=.112, clear=True,
                  valid=True, enabled=True, free_height=1.21)
    job.lift, job.curl = m.lift, m.curl
    job.fill = MeasuredBite()
    job._navigate(m, True)
    detouring = merged = False
    for tick in range(2300):
        m.tick = tick
        if tick % 10 == 0:
            m.obstacle_tick = tick
            vx = 0. if tick < 55 else -.46
            obj = ObstacleTrack(x=1.65+vx*(tick-55)*.01, y=-15.27, vx=vx, radius=.87)
            m.obstacles = [obj]
            m = deserialize_message(serialize_message(m), YardState)
        cmd = YardCommand()
        job.update(m,cmd)
        assert not cmd.waiting and not cmd.hold and abs(cmd.rate) <= .28
        if cmd.detour and not detouring:
            assert m.speed < -.15 and cmd.replans > 0
            detouring = True
        if detouring and not cmd.detour and not merged:
            assert cmd.stage == 'EnterDock' and m.x < 6.7 and abs(m.y+7.8) < .10
            merged = True
        if cmd.stage == 'Raise':
            break
        m.speed += max(-.036, min(.036, cmd.speed-m.speed))
        m.x += .01*m.speed*cos(m.yaw)
        m.y += .01*m.speed*sin(m.yaw)
        m.yaw += .01*(m.speed*sin(m.gamma)-1.17*cmd.rate)/(1.17+1.48*cos(m.gamma))
        m.gamma += .01*cmd.rate
    assert detouring and merged and cmd.stage == 'Raise' and cmd.solves > 70
    assert hypot(m.x-7.,m.y+7.8) < .05 and abs(m.speed) < .025


def test_indoor_yield_resumes_without_counting_a_load_and_clearance_preempts():
    from shantui_interfaces.msg import ObstacleTrack, YardCommand, YardState
    job = Mission(indoor=True)
    m = YardState(x=.05, y=-4.37, yaw=pi/2, lift=.07, curl=.112, clear=True,
                  valid=True, enabled=True, free_height=1.21)
    job.lift, job.curl, job.fill = m.lift, m.curl, MeasuredBite()
    job._navigate(m, True)
    m.obstacles = [ObstacleTrack(x=0.,y=-9.,radius=1.5)]
    for tick in range(41):
        cmd = YardCommand()
        m.tick = tick
        m.obstacle_tick = 10*(tick//10)
        if tick == 20:
            m.obstacles = []
        job.update(m, cmd)
        assert not cmd.done and not cmd.hold and cmd.delivered == 0
        assert (cmd.lift,cmd.curl) == pytest.approx((.07,.112))
        if tick < 40:
            assert cmd.waiting and cmd.speed == cmd.rate == 0.
        else:
            assert not cmd.waiting and cmd.speed < 0.
    m.clear = False
    with pytest.raises(RuntimeError, match='permission'):
        job.update(m, YardCommand())
