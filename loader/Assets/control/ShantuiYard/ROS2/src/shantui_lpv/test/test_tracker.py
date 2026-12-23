from math import cos, sin, pi

import numpy as np
import pytest

from shantui_lpv import Tracker
from shantui_planning import plan


@pytest.mark.parametrize("offset", [0., -.08, .08])
def test_cycle(offset):
    # Independent 100 Hz kinematics with finite wheel acceleration.
    tracker = Tracker()
    x, z, yaw, g = .05+offset, -4.1, pi/2, 0.
    v = 0.
    errors = []
    for leg in plan()+plan(False):
        tracker.start(leg)
        for _ in range(2200):
            speed, w, done = tracker.step((x,z,yaw,g),v)
            assert abs(w) <= .28
            assert 0 <= (speed if leg.forward else -speed) <= 1.46
            errors.append(tracker.error)
            if done:
                assert abs(v)<.025
                break
            v += max(-.036, min(.036, speed-v))
            x += .01*v*cos(yaw)
            z += .01*v*sin(yaw)
            yaw += .01*(v*sin(g)-1.17*w)/(1.17+1.48*cos(g))
            g += .01*w
        assert done
        assert np.linalg.norm(leg.states[-1][:2]-[x,z]) < .04
    assert np.sqrt(np.mean(np.square(errors))) < .025
    assert tracker.solves >= 120


def test_failure_and_switch():
    tracker = Tracker()
    tracker.start(plan()[0])
    with pytest.raises(RuntimeError):
        tracker.step((5., -4., pi/2, 0.), 0.)
    for i in range(20):
        v, w = tracker.straight(.6, .42, 1., .15, 0., 0., 0., i==0)
        assert 0 < v <= .42 and abs(w)<.08
    assert tracker.solves == 1
    v, _ = tracker.straight(-.6, .42, 1., .15, 0., 0., 0., True)
    assert -.42 <= v < 0.
