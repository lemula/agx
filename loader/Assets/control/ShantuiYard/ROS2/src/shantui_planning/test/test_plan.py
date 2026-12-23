from math import pi

import numpy as np
import pytest

from shantui_planning import lane, plan


def test_plan():
    legs = plan(entry_z=-3.4)+plan(False)
    for a,b in zip(legs, legs[1:]):
        assert a.forward != b.forward
        np.testing.assert_allclose(a.states[-1], b.states[0])
    for leg in legs:
        assert min(np.diff(leg.s)) > 0.
        assert np.max(abs(leg.states[:,3])) <= .35
        assert np.max(abs(np.diff(leg.states[:,3])/np.diff(leg.s)*1.32)) <= .24
    np.testing.assert_allclose(legs[1].at(legs[1].s[-1]-2.), [5., -7.8, 0., 0.], atol=1e-5)
    np.testing.assert_allclose(legs[-1].states[-1], [.05, -5.58, pi/2, 0.])


def test_straight():
    assert np.all(lane(5., .4, 1., .1)==.4)
    assert np.all(lane(-5., .4, 1., .1)==-.4)
    assert np.all(lane(.01, .4, 1., .1)[1:]==0.)
    with pytest.raises(ValueError):
        lane(np.nan, .4, 1., .1)
    with pytest.raises(ValueError):
        plan(entry_z=-20.)


@pytest.mark.parametrize('lane_x', [-2.55, -2.35, -1.7, .05, 1.7, 2.35, 2.55])
def test_shifted_entry(lane_x):
    outbound = plan(True, -4.3, lane_x)
    inbound = plan(False, -5.58, lane_x)
    for legs in [outbound,inbound]:
        np.testing.assert_allclose(legs[0].states[-1], legs[1].states[0])
        assert not legs[0].forward and legs[1].forward
    np.testing.assert_allclose(outbound[1].states[-1], [7.,-7.8,0.,0.],atol=1e-5)
    np.testing.assert_allclose(inbound[1].states[-1], [lane_x,-5.58,pi/2,0.])
