"""No hardware. Test scheduling authorizations, DDS, and the stopped review boundary."""
from io import StringIO
import json
import os
from threading import Event
import time

import pytest
import rclpy
from rclpy.executors import SingleThreadedExecutor
from shantui_agent.contract import compile_choices
from shantui_agent.runtime import Advisor, recommend
from shantui_interfaces.msg import YardState, PileSlice
from shantui_interfaces.srv import GetEnvironment, CallSkill
from shantui_yard.node import Controller
from shantui_yard.skills import SkillSession
from shantui_yard.skill_server import SkillServer


def plan():
    return compile_choices('碎石和干砂各两斗，顺序不限', dict(alternate=False, groups=[
        dict(source='S01', hopper='H04', loads=2), dict(source='S02', hopper='H03', loads=2)
    ]))['steps']


def measured(tick=120):
    return YardState(tick=tick, enabled=True, valid=True, clear=True, lift=.07, curl=.095,
                     free_height=.85, hopper_id='H04', scales_ready=True, x=6.45, y=-12.8)


def goal(s, **values):
    w = s.pending
    args = dict(run_id=s.run_id, decision_id=w.number, revision=w.revision, snapshot_tick=w.tick,
                skill=w.skill, source=w.choices[0] if w.choices else '',
                provider='forced' if len(w.choices) <= 1 else 'codex')
    return CallSkill.Request(**dict(args, **values))


def setup(flexible=True):
    events, state = [], measured()
    job = SkillSession(plan(), flexible, events.append, clock=lambda:0.)
    lanes = [s['lane_x'] for s in job.steps]
    job.observe(state)
    assert job.authorize(state, lanes) is None
    return job, state, lanes, events


def accept(job, state, lanes, **values):
    request = goal(job, **values)
    assert job.submit(request) == ''
    assert job.submit(request)
    state.tick += 1
    assert job.authorize(state, lanes) == request.skill
    assert job.submit(request)


def finish(job, state, lanes):
    job.receipt(job.delivered+1, 870.)
    state.tick += 1
    assert job.authorize(state, lanes) is None


@pytest.mark.parametrize('wrong', [dict(run_id='foreign'), dict(decision_id=0), dict(revision=2),
    dict(snapshot_tick=119), dict(source='S02'), dict(source='S03'), dict(skill='RETURN_PARK'),
    dict(skill='drive'), dict(provider='codex'), dict(provider='external')])
def test_reject_illegal_goals(wrong):
    job, state, lanes, _ = setup()
    assert job.submit(goal(job, **wrong))
    assert job.queued is None and job.delivered == job.revision == 0
    assert job.authorize(state, lanes) is None


def test_reorder_preserves_subsequence_and_receipts():
    job, state, lanes, events = setup()
    accept(job, state, lanes)
    finish(job, state, lanes)
    assert job.submit(goal(job, source='S02', provider='fallback'))
    accept(job, state, lanes, source='S02')
    assert [s['source'] for s in job.steps] == ['S01','S02','S01','S02']
    assert lanes == [-12.25,.05,-14.85,-2.55]
    with pytest.raises(RuntimeError, match='receipt'):
        job.receipt(1, 870.)
    finish(job, state, lanes)
    accept(job, state, lanes)
    finish(job, state, lanes)
    assert job.submit(goal(job, source='S01'))
    accept(job, state, lanes)
    finish(job, state, lanes)
    assert job.pending.skill == 'RETURN_PARK' and job.pending.choices == ()
    assert job.submit(goal(job, skill='HAUL_ONE'))
    accept(job, state, lanes)
    assert job.revision == 1 and job.totals == {'S01':1740.,'S02':1740.}
    assert sum(e['kind']=='receipt' for e in events) == 4


def test_no_implicit_permission():
    job, state, lanes, _ = setup(False)
    accept(job, state, lanes)
    finish(job, state, lanes)
    assert job.pending.choices == ('S01',)
    assert job.submit(goal(job, source='S02'))


@pytest.mark.parametrize('use_tick', [True, False])
def test_ttl_and_cancel(use_tick):
    job, state, lanes, events = setup()
    req = goal(job)
    if use_tick:
        state.tick += 4000
    else:
        job.clock = lambda:40.
    assert job.submit(req)
    with pytest.raises(RuntimeError, match='expired'):
        job.authorize(state, lanes)
    job.capacity_return(1)
    assert job.pending is None and job.queued is None and job.submit(req)
    assert [e['kind'] for e in events][-2:] == ['cancelled','interlock']


@pytest.mark.parametrize('field,value', [('speed',.03),('lift',.10),('curl',0.),('h04_kg',100.),
                                         ('h03_kg',float('nan')),('scales_ready',False)])
def test_recheck_environment_before_commit(field, value):
    job, state, lanes, _ = setup()
    assert not job.submit(goal(job))
    setattr(state,field,value)
    with pytest.raises(RuntimeError):
        job.authorize(state, lanes)
    assert not job.current


def test_provider_error_returns_only_approved_default():
    view = GetEnvironment.Response(state=measured(), choices=['S01','S02'], last_source='S01',
                                   last_gain_kg=900., stone_left=1, sand_left=2)
    view.decision_h04_kg = 900.
    def timeout(_):
        raise TimeoutError()
    assert recommend(view, 'codex', timeout) == ('S01','fallback')
    assert recommend(view, 'codex', lambda _: 'S03') == ('S01','fallback')
    assert recommend(view, 'rules', timeout) == ('S02','rules')


@pytest.mark.parametrize('interrupt', [False, True])
def test_review_over_dds_stays_responsive_and_requires_receipt(interrupt):
    """Exercise both services and feedback with a deliberately blocked advisor."""
    rclpy.init(args=[])
    ns = '/simulation/skills_'+str(os.getpid())
    control = Controller(ns, simulation=True, indoor=True, steps=plan())
    log = StringIO()
    server = SkillServer(control, True, log)
    job = server.session
    entered, release = Event(), Event()
    inputs = []

    def slow_model(snapshot):
        inputs.append(snapshot)
        entered.set()
        release.wait(timeout=4.)
        return 'S02'

    client = Advisor(ns, 'codex', slow_model)
    executor = SingleThreadedExecutor()
    executor.add_node(control)
    executor.add_node(client)

    def wait(predicate):
        end = time.monotonic()+4.
        while not predicate():
            assert time.monotonic() < end
            executor.spin_once(timeout_sec=.005)

    try:
        wait(client.ready)
        m = measured()
        m.face_tick, m.face_source = m.tick,'S01'
        m.profile = [PileSlice(x=-12., toe_y=2., slope=.66, height=1.5)]
        job.observe(m,'H04')
        mission = control.mission
        assert not job.authorize(m, mission.lanes)
        wait(lambda: job.queued)
        m.tick += 1
        assert job.authorize(m, mission.lanes) == 'HAUL_ONE'
        # The normal telemetry checks ran before this synthetic Verify window.
        mission.stage, mission.load, mission.base = 'Verify', 900., 0.
        mission.lift, mission.curl = .07,.095
        m.h04_kg = m.hopper_kg = 900.
        m.left_n = m.right_n = 23390.
        m.profile = []

        def step():
            m.tick += 1
            m.stamp.sec, tail = divmod(m.tick,100)
            m.stamp.nanosec = tail*10000000
            control.update(m)
            assert not control.fault, control.fault

        for _ in range(101):
            step()
        assert mission.stage == 'Review' and mission.delivered == 1
        wait(entered.is_set)
        assert inputs[0]['last'] == {'source':'S01','gain_kg':900.}
        assert inputs[0]['remaining'] == {'S01':1,'S02':2}
        for _ in range(30):
            step()
            assert mission.stage=='Review' and mission.v == 0.
        external = client.env.call_async(GetEnvironment.Request())
        wait(external.done)
        view = external.result()
        assert view.state.tick == m.tick and view.awaiting and view.last_gain_kg == 900.
        assert view.stone_profile[0].x == -12. and not view.sand_profile
        if interrupt:
            m.stop = True
            m.tick += 1
            m.stamp.nanosec += 10000000
            control.update(m)
            assert control.fault and job.terminal and not job.pending
            assert mission.steps[1]['source'] == 'S01'
        else:
            release.set()
            wait(lambda: job.queued)
            step()
            assert mission.stage == 'ExitDock' and mission.steps[1]['source'] == 'S02'
            assert mission.receiver == 'H04'  # handoff only on reaching the next bay
            assert job.revision == 1
        records = [json.loads(line) for line in log.getvalue().splitlines()]
        assert len([e for e in records if e['kind']=='receipt']) == 1
        assert records[-1]['stage'] == ('Fault' if interrupt else 'ExitDock')
    finally:
        release.set()
        executor.shutdown()
        client.destroy_node()
        control.destroy_node()
        rclpy.shutdown()


def waiting_at_h04():
    mission_steps = plan()
    # Fixed order: after the first stone receipt the next target is H03.
    mission_steps[1], mission_steps[2] = mission_steps[2], mission_steps[1]
    from shantui_yard.mission import Mission
    job = Mission(steps=mission_steps, indoor=True)
    events = []
    s = job.skills = SkillSession(job.steps, False, events.append)
    m = measured()
    s.observe(m,'H04')
    s.authorize(m, job.lanes)
    accept(s,m,job.lanes)
    s.receipt(1,900.)
    job.delivered = 1
    m.hopper_kg = m.h04_kg = 900.
    job.lift, job.curl = .07,.095
    job._change('Review')
    return job, m, events


@pytest.mark.parametrize('before', [True, False])
@pytest.mark.parametrize('current', [True, False])
def test_full_interlock_cancels_and_preserves_correct_scale(before, current):
    from shantui_interfaces.msg import YardCommand
    job,m,events = waiting_at_h04()
    session = job.skills
    if not before:
        job.update(m, YardCommand())
        old = goal(session)
        assert not session.submit(old)
    if current:
        m.h04_kg = m.hopper_kg = 3250.
    else:
        m.h03_kg = 3250.
    m.tick += 1
    cmd = YardCommand()
    job.update(m, cmd)
    assert cmd.stage == 'ReturnPark' and cmd.capacity_stop and cmd.delivered == 1
    assert session.capacity_hopper == ('H04' if current else 'H03')
    assert not session.pending and not session.queued and session.current == 'RETURN_PARK'
    if not before:
        assert session.submit(old) and events[-2]['kind'] == 'cancelled'


@pytest.mark.parametrize('field,value', [('speed',.2),('lift',.2),('curl',.03),
                                          ('x',5.5),('y',-11.9),('yaw',.18),('gamma',.4)])
def test_capacity_cannot_override_unstable_pose(field, value):
    from shantui_interfaces.msg import YardCommand
    job,m,_ = waiting_at_h04()
    setattr(m, field, value)
    m.hopper_kg = m.h04_kg = 3350.
    with pytest.raises(RuntimeError, match='stationary'):
        job.update(m, YardCommand())
    assert job.stage == 'Review'


def test_early_fault_still_publishes_hold_on_feedback_failure():
    from unittest.mock import Mock
    rclpy.init(args=[])
    node = Controller('/simulation/failed_feedback',simulation=True,indoor=True,steps=plan())
    try:
        node.tx = Mock()
        def broken(_):
            raise OSError('journal offline')
        node.mission.skills = SkillSession(node.mission.steps,False,broken)
        node.last_tick = 2
        node.update(measured())
        cmd = node.tx.publish.call_args.args[0]
        assert cmd.hold and cmd.done and cmd.stage=='Fault' and 'sequence' in cmd.reason
    finally:
        node.destroy_node()
        rclpy.shutdown()
