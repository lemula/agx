"""Check mission interlocks with the actual planner and idealized sensor feedback."""
from math import copysign, cos, hypot, pi, sin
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

    def step(self, pose, speed, *, through=0.):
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


def advance_chassis(m, cmd):
    """Independent 100 Hz articulated kinematics with finite acceleration."""
    m.speed += max(-.036, min(.036, cmd.speed-m.speed))
    m.x += .01*m.speed*cos(m.yaw)
    m.y += .01*m.speed*sin(m.yaw)
    m.yaw += .01*(m.speed*sin(m.gamma)-1.17*cmd.rate)/(1.17+1.48*cos(m.gamma))
    m.gamma += .01*cmd.rate


def dispatch_job(stone_first=True, east=False, lpv=False):
    """Use only the approved station coordinates from the agent contract."""
    from shantui_agent.contract import compile_choices

    rock = [('S01', 'H04', -12.25), ('S01', 'H04', -9.75 if east else -14.85)]
    sand = [('S02', 'H03', .05), ('S02', 'H03', 2.55 if east else -2.55)]
    order = rock + sand if stone_first else sand + rock
    steps = compile_choices('碎石和干砂各装两斗到对应料斗', {
        'steps': [dict(source=s, hopper=h, lane_x=x) for s, h, x in order]
    })['steps']
    return Mission(indoor=True, steps=steps, scoop=MeasuredBite,
                   tracker=None if lpv else IdealTracker())


def run_dispatch(job, scales, *, wrong_at=None, gains=(900.,)*6, start=None):
    """Simulate independent receiver scales. Keep the old ID until the bay handoff."""
    _, m, cmd = rig()
    from shantui_planning.transit import PARK
    m.x, m.y, m.yaw = start if start is not None else PARK
    m.obstacles = []
    receipts = []
    ideal = isinstance(job.tracker, IdealTracker)
    for tick in range(50000):
        i, stage = job.cycle - 1, job.stage
        step = job.steps[i]
        receiver = step['hopper']
        m.tick, m.obstacle_tick = tick, tick - tick % 10
        m.heel_height = .047 + 6.7*(m.lift+.048)
        m.lip_height = m.heel_height + 2.5*(m.curl+.035)
        if ideal and stage in ('ToBay', 'ReturnPark', 'ExitBay', 'EnterDock', 'ExitDock', 'EnterBay'):
            m.x, m.y, m.yaw, m.gamma = job.tracker.reference
        if stage == 'Start':
            assert i == len(receipts) == job.delivered
            assert (m.x, m.y, m.yaw) == pytest.approx((job.lanes[i], -5.58, pi/2), abs=.05)
        if stage == 'Seal':
            center = -12.3 if step['source'] == 'S01' else 0.
            m.face_tick, m.face_source = tick, step['source']
            m.profile = [SimpleNamespace(x=center+j/5., slope=.66, height=1.5,
                                         toe_y=2.65 if abs(center+j/5.-m.x) < 1.2 else 2.2)
                         for j in range(-19, 20)]
        m.hopper_kg = scales[receiver]
        m.hopper_id = '' if stage in ('Start', 'Scoop', 'Seal', 'ExitBay') else receiver
        if wrong_at == (i+1, stage):
            m.hopper_id = 'H03' if receiver == 'H04' else 'H04'
        job.update(m, cmd)
        if stage == 'Verify' and cmd.stage == 'ExitDock':
            # Returning from the second load must start at the old receiver,
            # then align to the first cut of the other material.
            reverse, approach = job.legs
            assert reverse.states[0] == pytest.approx((7., step['dock_y'], 0., 0.))
            assert approach.states[-1] == pytest.approx((job.lanes[i+1], -5.58, pi/2, 0.))
        if stage == 'Tip' and cmd.stage == 'RollBack':
            assert m.hopper_id == receiver and abs(m.speed) < .04
            assert m.y == pytest.approx(step['dock_y'], abs=.05)
            if not ideal:  # Only the LPV tracker tapers longitudinal approach speed.
                assert m.x == pytest.approx(8.70, abs=.05)
            assert job.base == scales[receiver]
            scales[receiver] += gains[i]
            receipts.append(receiver)
        if cmd.done:
            if cmd.success or cmd.capacity_stop:
                assert stage == 'Parking' and job.ticks == 0
                assert (m.x, m.y, m.yaw) == pytest.approx(PARK, abs=.08)
                assert abs(m.speed) < .025
            return cmd, receipts
        if ideal:
            m.speed = cmd.speed
            m.x += m.speed * .01
        else:
            advance_chassis(m, cmd)
        m.wheel_speed, m.lift, m.curl = m.speed, cmd.lift, cmd.curl
    pytest.fail(f'Dispatch did not terminate in {job.stage} on load {job.cycle}')


@pytest.mark.parametrize('stone_first', [True, False])
@pytest.mark.parametrize('east', [False, True])
def test_four_load_dispatch_with_lpv_and_independent_scales(stone_first, east):
    job = dispatch_job(stone_first, east, lpv=True)
    scales = {'H03': 70., 'H04': 420.}
    cmd, receipts = run_dispatch(job, scales)
    assert receipts == (['H04']*2 + ['H03']*2 if stone_first else ['H03']*2 + ['H04']*2)
    assert scales == {'H03': 1870., 'H04': 2220.}
    assert cmd.success and cmd.hold and cmd.stage == 'Complete'
    assert cmd.cycle == cmd.delivered == 4 and cmd.solves > 0


def test_dispatch_cannot_fall_back_to_three_load_demo():
    steps = dispatch_job().steps
    with pytest.raises(ValueError, match='validated indoor steps'):
        Mission(indoor=True, steps=[])
    with pytest.raises(ValueError, match='validated indoor steps'):
        Mission(indoor=False, steps=steps)


@pytest.mark.parametrize('stone_first', [True, False])
@pytest.mark.parametrize('stage', ['Raise', 'Tip', 'Verify'])
def test_dispatch_rejects_previous_receiver_after_switch(stone_first, stage):
    job = dispatch_job(stone_first)
    with pytest.raises(RuntimeError, match='hopper ID'):
        run_dispatch(job, {'H03': 0., 'H04': 0.}, wrong_at=(3, stage))
    assert job.stage == stage and job.delivered == 2


@pytest.mark.parametrize('short_load', [1, 2, 3, 4])
def test_dispatch_insufficient_gain_stops_before_counting(short_load):
    job = dispatch_job()
    gains = [900.]*4
    gains[short_load-1] = 809.  # Below 90% of the measured 900 kg payload.
    with pytest.raises(RuntimeError, match='Unload check'):
        run_dispatch(job, {'H03': 880., 'H04': 200.}, gains=gains)
    assert job.stage == 'Verify' and job.delivered == short_load-1


@pytest.mark.parametrize('stone,sand,receipts', [
    (2400., 0., ['H04']), (1500., 0., ['H04', 'H04']),
    (0., 3300., ['H04', 'H04']), (3300., 0., []),
])
def test_dispatch_parks_when_receiver_cannot_take_next_load(stone, sand, receipts):
    job = dispatch_job()
    cmd, actual = run_dispatch(job, {'H04': stone, 'H03': sand})
    assert actual == receipts and cmd.delivered == len(receipts)
    assert cmd.stage == 'Full' and cmd.capacity_stop and not cmd.success and cmd.hold


def test_long_dispatch_parks_only_after_fourth_receipt():
    from shantui_agent.contract import POINTS
    job = Mission(indoor=True, steps=[POINTS[3]]*300, scoop=MeasuredBite, tracker=IdealTracker())
    cmd, receipts = run_dispatch(job, {'H03': 0.})
    assert cmd.stage == 'Full' and cmd.delivered == 4 and receipts == ['H03']*4


@pytest.mark.parametrize('outbound', [True, False], ids=['H03', 'S02'])
def test_lpv_overlaps_bucket_motion_and_station_approach(outbound):
    # Start at the reversing cusp on the lane with the shortest final straight.
    _, m, cmd = rig()
    job = Mission()
    job.cycle = 3 if outbound else 2
    job.fill = MeasuredBite()
    job.lift = m.lift = CARRY[0]
    job.curl = m.curl = .112 if outbound else CARRY[1]
    m.scan = [2.9]*5
    job._navigate(m, outbound)
    leg = job.legs[1]
    job.tracker.start(leg)
    job._change('EnterDock' if outbound else 'EnterBay')
    m.x, m.y, m.yaw, m.gamma = leg.states[0]
    stages, overlap = set(), 0
    for _ in range(2200):
        m.heel_height = .047+6.7*(m.lift+.048)
        m.lip_height = m.heel_height+2.5*(m.curl+.035)
        job.update(m, cmd)
        stages.add(cmd.stage)
        if (7.-m.x if outbound else -5.58-m.y) < 1.:
            assert min(m.speed, cmd.speed) > .12, cmd.stage
        if m.speed > .12:
            if cmd.stage == 'EnterDock' and cmd.lift > m.lift:
                overlap += 1
            if cmd.stage == 'EnterBay' and cmd.lift < m.lift and cmd.curl < m.curl:
                overlap += 1
        if (outbound and m.x > 8.20) or cmd.stage == 'Probe':
            break
        advance_chassis(m, cmd)
        m.wheel_speed = m.speed
        m.lift, m.curl = cmd.lift, cmd.curl
    assert overlap >= 40
    if outbound:
        assert {'EnterDock', 'Raise', 'Dock'} <= stages
        assert m.x > 8.20 and m.lift >= .375
    else:
        assert {'EnterBay', 'Start', 'Lower', 'Scan', 'Approach', 'Probe'} <= stages


def test_lpv_mid_reverse_replan_and_rejoin():
    """Run the real mission and LPV solver on an independent kinematic plant."""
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
        advance_chassis(m, cmd)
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


@pytest.mark.parametrize('order,initial', [
    ([3], (1., -17.5, pi/2)),
    ([0, 3, 1], (4., -15.5, .45)),
    ([3, 0, 4, 1, 5, 2], (2., -17., pi)),
    ([0], (-12.25, -5.58, pi/2)),
])
def test_variable_dispatch_with_transfers(order, initial):
    from shantui_agent.contract import POINTS
    steps = [POINTS[k] for k in order]
    job = Mission(indoor=True, steps=steps, scoop=MeasuredBite)
    cmd, receipts = run_dispatch(job, {'H03': 0., 'H04': 0.}, start=initial)
    assert receipts == [step['hopper'] for step in steps]
    assert cmd.success and cmd.delivered == len(order)


def test_parking_is_mandatory_after_receipt():
    job = dispatch_job()
    _, m, cmd = rig()
    m.hopper_id, m.hopper_kg = 'H04', 900.
    job.stage, job.delivered = 'Parking', len(job.steps)
    with pytest.raises(RuntimeError, match='Parking pose'):
        job.update(m, cmd)
    assert job.stage != 'Complete'


def test_depth_alone_stops_dispatch_and_requires_parking():
    from shantui_planning.transit import PARK
    job = dispatch_job()
    _, m, cmd = rig(initial=0.)
    m.x, m.y, m.yaw = PARK
    m.hopper_id, m.free_height = '', .25
    m.tick = m.obstacle_tick = 0
    for _ in range(250):
        job.update(m, cmd)
        m.lift, m.curl = cmd.lift, cmd.curl
        m.tick += 1
        assert cmd.stage in ('Prepare', 'Parking', 'Full')
        if cmd.done:
            break
    assert cmd.capacity_stop and cmd.stage == 'Full'
    assert not cmd.success and cmd.hold and not cmd.delivered


def test_emergency_overrides_full_return():
    job = dispatch_job()
    _, m, cmd = rig()
    job.stage, job.capacity_stop, m.stop = 'Parking', True, True
    with pytest.raises(RuntimeError, match='Drive permission'):
        job.update(m, cmd)
    assert job.stage == 'Parking'


def test_more_than_six_loads_and_capacity_overrides_pending_other_material():
    from shantui_agent.contract import compile_choices
    groups = [dict(source=s, hopper=h, loads=5) for s,h in [('S01','H04'), ('S02','H03')]]
    plan = compile_choices('先石头后沙子，各五斗，交替执行', dict(groups=groups, alternate=True))
    job = Mission(indoor=True, steps=plan['steps'], scoop=MeasuredBite, tracker=IdealTracker())
    scales = {'H04': 0., 'H03': 0.}
    cmd, receipts = run_dispatch(job, scales, gains=(900.,)*10)
    assert receipts == ['H04','H03']*3 + ['H04']
    assert scales == {'H04': 3600., 'H03': 2700.}
    assert cmd.capacity_stop and cmd.stage == 'Full' and cmd.delivered == 7


@pytest.mark.parametrize('station,custom', [(0, False), (0, True), (3, False), (3, True)])
def test_dispatch_separates_geometry_from_per_bite_controls(station, custom):
    from shantui_agent.contract import POINTS
    from shantui_scoop.gravel import GravelControl
    step = POINTS[station]
    job = Mission(indoor=True, steps=[step]*2, tracker=IdealTracker(),
                  bite_controls={} if custom else None)
    _, m, cmd = rig()
    m.x, m.hopper_id, m.face_source = step['lane_x'], step['hopper'], step['source']
    m.profile = [SimpleNamespace(x=m.x+j/5., slope=.92, height=1.6, toe_y=2.52)
                 for j in range(-12, 13)]
    m.scan = [2.52-m.y-m.reach]*5
    for cycle in (1, 2):
        job.cycle = cycle
        job.stage = 'Start'
        m.tick = cycle*100
        job.update(m, cmd)
        m.tick = m.face_tick = m.tick+1
        job.fill.stage = 'Scan'
        job.update(m, cmd)
        assert cmd.stage == 'Approach' and cmd.face_tick == m.tick
        assert cmd.entry_x == pytest.approx(m.x-(.05 if station == 0 else 0.))
        if station == 0 and not custom:
            assert isinstance(job.fill.control, GravelControl)
            assert job.fill.control.steep and job.fill.control.loss == 0.
            job.fill.control.loss = .9
        else:
            assert job.fill.control is None
