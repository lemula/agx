"""Dynamic branch selection, independent of the ROS and LPV implementations."""
import numpy as np
import pytest

from shantui_planning import plan
from shantui_planning.local import LocalPlanner, arrival, lattice, margin, predict, straight_run


CROSSING = (1.4, -15.27, -.46, 0., .87)
BARRIER = (0., -9., 0., 0., 1.5)


def start(outbound=True, lane=.05):
    policy = LocalPlanner()
    nominal = plan(outbound, -4.37, lane)
    policy.start(nominal, outbound, -4.37, lane)
    return policy, nominal


@pytest.mark.parametrize('outbound,lane', [(True,.05), (False,.05), (True,-2.55),
                                           (False,-2.55), (True,2.55)])
def test_kinematic_branches(outbound, lane):
    original = plan(outbound, -4.37, lane)
    variants = list(lattice(outbound, -4.37, lane))
    assert variants
    for a,b in variants:
        assert not a.forward and b.forward
        np.testing.assert_allclose(a.states[0], original[0].states[0], atol=1e-5)
        np.testing.assert_allclose(a.states[-1], b.states[0], atol=1e-5)
        np.testing.assert_allclose(b.states[-1], original[1].states[-1], atol=1e-5)
        for leg in (a,b):
            assert np.all(np.diff(leg.s)>0)
            g = leg.states[:,3]
            assert np.max(np.abs(g)) <= .35
            assert np.max(np.abs(np.diff(g)/np.diff(leg.s)))*1.32 < .24


@pytest.mark.parametrize("outbound", [True, False])
@pytest.mark.parametrize("lane_x", [-14.85, -12.25, -9.75, -2.55, .05, 2.55])
def test_h04_branches_keep_endpoints_and_yard_clearance(outbound, lane_x):
    pair = plan(outbound, -4.37, lane_x, dock_y=-12.8)
    local = LocalPlanner(through=.45)
    local.start(pair, outbound, -4.37, lane_x)
    # Blocking the initial pose forces candidate generation in both directions.
    pose = pair[0].states[0]
    assert local.update(0, 0, pose, 0., 0, [(*pose[:2], 0., 0., .9)]).waiting
    assert local.candidates
    for first, second in local.candidates:
        np.testing.assert_allclose(first.states[0], pose)
        np.testing.assert_allclose(second.states[-1], pair[1].states[-1])
        for leg in (first, second):
            assert leg.states[:, 0].min() >= -17.5
            assert leg.states[:, 1].min() >= -22.1


def test_approaching_vs_receding_same_position():
    local, route = start()
    p = route[0].states[0]
    away = (*CROSSING[:2], .46, 0., .87)
    assert local.update(0,0,p,0.,0,[away]).replace is None
    assert local.active is route
    m = route[0].states[20]
    branch = local.update(10,10,m,-.4,0,[CROSSING])
    assert local.detour and not branch.waiting
    assert branch.replace.states[0] == pytest.approx(m, abs=.01)
    assert predict(route,0,20,-.4,[CROSSING]) < 0.
    assert predict(local.active,0,20,-.4,[CROSSING]) > 0.
    assert local.active[0].states[-1,0] < route[0].states[-1,0] - 1.
    # An empty frame cannot abruptly pull the vehicle back to the global leg.
    assert local.update(20,20,local.active[0].states[450],-1.,0,[]).replace is None
    assert local.detour
    merge = local.update(30,30,local.active[1].states[-150],1.,1,[])
    assert merge.replace.forward and local.active is route and not local.detour
    assert np.allclose(merge.replace.states, route[1].states[-len(merge.replace.s):])
    assert local.replans == 1


@pytest.mark.parametrize('outbound', [True, False])
def test_other_side_for_stationary_load(outbound):
    local, route = start(outbound)
    choice = local.update(0,0,route[0].states[0],0.,0,[(-4.,-10.,0.,0.,.87)])
    assert not choice.waiting and local.detour
    assert local.active[0].states[-1,0] > route[0].states[-1,0]+.6


def test_yield_until_stationary_and_three_distinct_safe_frames():
    local, route = start()
    pose = route[0].states[0]
    assert local.update(0,0,pose,0.,0,[BARRIER, CROSSING]).waiting
    assert local.update(10,10,pose,0.,0,[]).waiting
    assert local.update(19,10,pose,0.,0,[]).waiting
    assert local.update(20,20,pose,0.,0,[]).waiting
    assert local.update(30,30,pose,-.15,0,[]).waiting
    decision = local.update(40,40,pose,0.,0,[])
    assert not decision.waiting and not local.detour and not decision.replace.forward


def test_no_teleport_after_branch_or_unsafe_resume():
    local, route = start()
    pose = route[1].states[50]
    for t in range(0,801,10):
        assert local.update(t,t,pose,0.,1,[tuple(pose[:2])+(0.,0.,1.)]).waiting
    with pytest.raises(RuntimeError, match='blocked'):
        local.update(810,810,pose,0.,1,[tuple(pose[:2])+(0.,0.,1.)])


@pytest.mark.parametrize('tick,stamp,data', [(40,24,[]), (0,1,[]),
    (0,0,[(0.,0.,0.,0.,0.)]), (0,0,[(np.nan,1.,1.,1.,1.)])])
def test_refuse_bad_data(tick, stamp, data):
    local, route = start()
    with pytest.raises(RuntimeError):
        local.update(tick,stamp,route[0].states[0],0.,0,data)


def test_check_swept_front_and_rear():
    pose = np.array([[0.,0.,0.,0.]])
    t = np.zeros(1)
    track = [(4.9,2.25,0.,0.,.25)]
    assert margin(pose,t,track) > 0.
    pose[0,3] = .34
    assert margin(pose,t,track) < 0.
    assert margin(pose,t,[(-2.1,-1.48,0.,0.,.1)]) < 0.


@pytest.mark.parametrize('length', [0., .02, .5, 7.])
def test_prediction_times_near_stop(length):
    t = arrival(np.linspace(0., length, 50), length, -1.32)
    assert t[0] == pytest.approx(0.) and np.all(np.diff(t) >= 0.)


@pytest.mark.parametrize('axis,offset', [(1, .12), (2, .05), (3, .08)])
def test_geometric_overlap_alone_is_not_a_merge(axis, offset):
    local, route = start()
    local.update(0, 0, route[0].states[0], 0., 0, [CROSSING])
    assert local.detour and straight_run(local.active[1]) >= 1.10
    p = local.active[1].states[-140].copy()
    p[axis] += offset
    assert local.update(10, 10, p, 1., 1, []).replace is None
    assert local.detour
    assert local.update(20, 20, local.active[1].states[-130], .95, 1, []).replace.forward
    assert not local.detour


def test_braking_preview_accounts_for_approach_speed():
    x = np.linspace(0., 3., 31)
    a = arrival(x, 3., 1.32, True)
    b = arrival(x, 3., -1.32, False)
    assert a[-1] > b[-1] and (np.diff(a) >= 0.).all()


def test_rolling_preview_holds_the_gate_speed_but_still_stops_in_reverse():
    s = np.linspace(0., 3., 31)
    rolling = arrival(s, 3., 1.32, True, through=.45)
    assert rolling[0] == 0. and np.all(np.diff(rolling) > 0.)
    assert np.diff(rolling[-8:]) == pytest.approx(np.full(7, .10/.45))
    assert arrival(s, 3., -.8, False, through=.45) == pytest.approx(arrival(s, 3., -.8))


@pytest.mark.parametrize("narrow_start", [False, True])
def test_recheck_detour_before_leaving_common_reverse_prefix(narrow_start):
    # Recorded S02 exit. Lidar velocity converges as the pallet enters the aisle.
    local = LocalPlanner()
    local.start(plan(True, -4.356, .05), True, -4.356, .05)
    if narrow_start:
        # Replay the old narrow branch independently of the initial scoring.
        local.active = plan(True, -4.356, .05, split=.70)
        local.detour = True
    for t, z, v, x, vx in [(0, -4.662, -.696, 1.526, -.228),
                           (10, -4.738, -.793, 1.484, -.300),
                           (20, -4.823, -.878, 1.451, -.355),
                           (30, -4.917, -.969, 1.426, -.383)]:
        pose = (.05, z, np.pi/2, 0.)
        tracks = [(x, -15.265, vx, 0., .868)]
        before = local.active
        choice = local.update(t, t, pose, v, 0, tracks)
        assert local.detour and not choice.waiting
    i = int(np.argmin(abs(before[0].states[:, 1]-z)))
    if narrow_start:
        assert 0. < predict(before, 0, i, v, tracks) < .10
        assert choice.replace is not None
    assert predict(local.active, 0, i, v, tracks) > .5


def test_earlier_exit_leaves_space_for_a_pallet_accelerating_across_the_aisle():
    local = LocalPlanner(through=.45)
    local.start(plan(True, -4.304, .05), True, -4.304, .05)
    pose = (.05, -5.173, np.pi/2, 0.)
    decision = local.update(1820, 1820, pose, -1.18, 0, [(1.57, -15.26, -.214, 0., .868)])
    assert decision.replace is not None and not decision.waiting
    tracks = [(1.57, -15.26, -.46, 0., .868)]
    assert predict((decision.replace, local.active[1]), 0, 0, -1.18, tracks, .45) > .16


def test_empty_route_yields_then_resumes_without_splicing_a_v_cycle():
    from shantui_planning.transit import transit, PARK
    route = transit((6.45, -12.8, 0.), PARK)
    policy = LocalPlanner(through=.45)
    policy.start_transit(route)
    pose = route[0].states[0]
    hazard = [(1., -12.8, 0., 0., .68)]
    assert policy.update(0, 0, pose, 0., 0, hazard).waiting
    assert not policy.detour and not policy.replans
    assert policy.update(10, 10, pose, 0., 0, []).waiting
    assert policy.update(20, 20, pose, 0., 0, []).waiting
    resume = policy.update(30, 30, pose, 0., 0, [])
    assert not resume.waiting
    np.testing.assert_allclose(resume.replace.states[-1,:3], PARK)


def test_mixed_replan_accounts_for_initial_velocity_lag():
    # S02 after unloading at H04. When first braking is still optional, the
    # lidar track has accelerated to only 0.19 m/s of the eventual 0.46 m/s.
    planner = LocalPlanner(through=.45)
    route = plan(True, -4.315, .05)
    planner.start(route, True, -4.315, .05)
    pose = (.04966, -4.55467, 1.570686, -.00134)
    track = (1.549, -15.2663, -.1892, -.0019, .8705)
    decision = planner.update(14840, 14840, pose, -.5958, 0, [track])
    assert planner.detour and not decision.waiting
    np.testing.assert_allclose(planner.active[1].states[-1], route[1].states[-1])
    stable = [(track[0], track[1], -.46, 0., track[4])]
    assert predict((decision.replace, planner.active[1]), 0, 0, -.5958, stable, .45) > .4


def test_no_early_restart_on_a_partially_cleared_turn():
    # The chassis alone clears the pallet, but a restart along this curve
    # crosses its braking corridor. Preserve the independent raw lidar guard.
    from shantui_planning.local import nearest
    route = plan(True, -4.315, .05, split=.74)
    planner = LocalPlanner(through=.45)
    planner.start(route, True, -4.315, .05)
    pose = (-.00305, -6.44829, 1.457249, .17404)
    tracks = [(-1.9971, -15.2638, -.4627, .0006, .8678)]
    index = nearest(route[0], pose)
    assert predict(route, 0, index, 0., tracks, .45) > .14
    assert predict(route, 0, index, 0., tracks, .45, restarting=True) < 0.
    assert planner.update(0, 0, pose, 0., 0, [(*pose[:2], 0., 0., .8)]).waiting
    for tick in range(10, 51, 10):
        assert planner.update(tick, tick, pose, 0., 0, tracks).waiting
    assert planner.safe_frames == 0
    for tick in (60, 70):
        assert planner.update(tick, tick, pose, 0., 0, []).waiting
    resumed = planner.update(80, 80, pose, 0., 0, [])
    assert not resumed.waiting and not resumed.replace.forward


@pytest.mark.parametrize('direction,obstacle', [(1, 6.2), (-1, -3.1)])
def test_only_the_leading_end_needs_longitudinal_braking_room(direction, obstacle):
    poses, time = np.zeros((1, 4)), np.zeros(1)
    track = [(obstacle, 0., 0., 0., .35)]
    velocity = np.array([direction*1.32])
    assert margin(poses, time, track) > 0.
    assert margin(poses, time, track, velocity) < 0.
    assert margin(poses, time, track, -velocity) > 0.
