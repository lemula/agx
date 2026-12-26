from math import pi

import numpy as np
import pytest

from shantui_planning.transit import PARK, _can_brake, _clear, transit


@pytest.mark.parametrize("start", [PARK, (1.,-17.5,pi/2), (4.,-15.5,.45), (-2.8,-14.,-pi/2), (2.,-17.,pi)])
@pytest.mark.parametrize("lane", [.05, -12.25])
def test_approach(start, lane):
    goal = (lane,-5.58,pi/2)
    legs = transit(start,goal)
    np.testing.assert_allclose(legs[0].states[0], (*start,0.),atol=1e-8)
    np.testing.assert_allclose(legs[-1].states[-1], (*goal,0.),atol=1e-8)
    for leg in legs:
        assert np.min(np.diff(leg.s))>0
        assert np.max(abs(leg.states[:,3]))<=.36
        assert np.max(abs(np.diff(leg.states[:,3])/np.diff(leg.s))*1.32)<.24
        # Independent midpoint residual of the articulated rear-axle model.
        ds = np.diff(leg.s)*(1 if leg.forward else -1)
        mid = .5*(leg.states[:-1]+leg.states[1:])
        g = mid[:,3]
        d_yaw = (ds*np.sin(g) - 1.17*np.diff(leg.states[:,3]))/(1.17+1.48*np.cos(g))
        np.testing.assert_allclose(np.diff(leg.states[:,2]), d_yaw, atol=1e-7)
        np.testing.assert_allclose(np.diff(leg.states[:,0]), ds*np.cos(mid[:,2]), atol=1e-7)
        np.testing.assert_allclose(np.diff(leg.states[:,1]), ds*np.sin(mid[:,2]), atol=1e-7)

        x, y, heading, gamma = leg.states.T
        rear = x+1j*y
        u = np.exp(1j*heading)
        v = np.exp(1j*(heading+gamma))
        for origin, axis, limits in ((rear, u, (-2.10, 1.76)), (rear+1.48*u, v, (-.28, 3.76))):
            for extent in limits:
                for side in (-1, 1):
                    corners = origin+(extent+side*1.48j)*axis
                    assert np.min(corners.real) >= -20.15 and np.max(corners.real) <= 12.48
                    assert np.min(corners.imag) >= -25.30 and np.max(corners.imag) <= -.30
    for a,b in zip(legs,legs[1:]):
        assert a.forward != b.forward
        np.testing.assert_allclose(a.states[-1], b.states[0],atol=1e-8)
        assert abs(a.states[-1,3])<1e-10


@pytest.mark.parametrize("dz", [-.03,0.,.03])
@pytest.mark.parametrize("yaw", [-.015,0.,.015])
def test_parallel_hopper_uses_one_gentle_reverse(dz, yaw):
    leg, = transit((6.465,-12.8+dz,yaw),PARK)
    assert not leg.forward
    assert np.max(abs(leg.states[:,3])) < .1
    np.testing.assert_allclose(leg.states[-1], (*PARK,0.),atol=1e-8)


@pytest.mark.parametrize("start", [(6.465,-7.8,0.), (6.46,-7.81,.011)])
def test_other_hopper_s_bend(start):
    leg, = transit(start,PARK)
    assert not leg.forward
    assert leg.states[:,3].min()<-.1 and leg.states[:,3].max()>.1
    np.testing.assert_allclose(leg.states[-1], (*PARK,0.),atol=1e-8)


def test_no_gear_hunt_when_scan_pose_already_reached():
    goal = (-12.25,-5.58,pi/2)
    assert transit(goal,goal) == ()
    assert transit((-12.26,-5.59,pi/2+.005),goal) == ()
    assert transit((.05,-5.58,-3*pi/2),(.05,-5.58,pi/2)) == ()


def test_wrong_side_of_angle_wrap_and_fallback():
    goal = (-12.25,-5.58,pi/2)
    for start in ((2.,-17.,-pi), (-11.71,-15.87,-1.62), (-17.8,-12.2,-1.23)):
        legs = transit(start,goal)
        last = legs[-1].states[-1]
        assert np.linalg.norm(last[:2]-goal[:2])<1e-7
        assert abs(np.exp(1j*last[2])-1j)<1e-7
        for leg in legs:
            assert abs(np.diff(leg.states[:,2])).max() < .01
        for leg,nxt in zip(legs,legs[1:]):
            np.testing.assert_allclose(leg.states[-1],nxt.states[0],atol=1e-7)


@pytest.mark.parametrize("lane", [-12.25, .05])
@pytest.mark.parametrize("start", [
    (9.904472073149396, -19.65152575203153, -2.3626597413028874),  # sample seed 3221
    (9.91, -19.65, -2.362),
])
def test_open_departure_angle_in_a_tight_corner(start, lane):
    goal = (lane, -5.58, pi/2)
    legs = transit(start, goal)
    np.testing.assert_allclose(legs[0].states[0], (*start, 0.), atol=1e-8)
    x, y, yaw, joint = legs[-1].states[-1]
    np.testing.assert_allclose([x, y, joint], [lane, -5.58, 0.], atol=1e-7)
    assert abs(np.exp(1j*yaw)-1j) < 1e-7
    shunts = [leg for leg in legs if leg.speed_limit == .65]
    assert 2 <= len(shunts) <= 6 and len(shunts) % 2 == 0
    assert all(leg.speed_limit == .65 for leg in legs[:len(shunts)])
    for leg in legs:
        assert leg.s[-1] >= 1. and np.all(np.diff(leg.s) > 0.)
        assert _clear(leg.states) and _can_brake(leg)
        assert np.max(np.abs(leg.states[:, 3])) <= .36
        assert np.max(abs(np.diff(leg.states[:, 3])/np.diff(leg.s))*1.32) < .24
    for a,b in zip(legs, legs[1:]):
        assert a.forward != b.forward
        np.testing.assert_allclose(a.states[-1], b.states[0], atol=1e-8)
        assert abs(a.states[-1, 3]) < 1e-10


@pytest.mark.parametrize("bad", [(0.,float("nan"),0.), (0.,-10.), (-19.,-10.,0.),
                                  (7.8,-7.8,0.), (0.,-3.,pi/2), (0.,-23.,-pi/2)])
def test_bad_pose_or_body_outside_aisle(bad):
    with pytest.raises(ValueError):
        transit(bad,PARK)
    with pytest.raises(ValueError):
        transit(PARK,bad)
