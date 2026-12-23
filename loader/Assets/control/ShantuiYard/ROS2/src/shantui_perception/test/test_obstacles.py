"""Exercise tracking with simulated first returns, moving scanner and dropped hits."""
from math import cos, pi, sin

import numpy as np
import pytest

from shantui_perception.obstacles import Obstacles


def scan(pose, boxes):
    # Ray against box slabs using the simulator's actual sparse elevation fan.
    px, py, yaw = pose
    elevation = np.deg2rad([8,12,16,19,22,25,28,31,35,39,43,48,53,59,65])
    azimuth = np.deg2rad(np.arange(360)) + yaw
    a, e = np.meshgrid(azimuth, elevation)
    d = np.column_stack((np.cos(a.ravel()), np.sin(a.ravel()), -np.tan(e.ravel())))
    origin = np.array([px, py, 4.25])
    r = -origin[2]/d[:, 2]
    for x, y in boxes:
        with np.errstate(divide='ignore', invalid='ignore'):
            t1 = (np.array([x-.55, y-.55, 0.])-origin) / d
            t2 = (np.array([x+.55, y+.55, 1.6])-origin) / d
        enter, exit_ = np.minimum(t1,t2).max(axis=1), np.maximum(t1,t2).min(axis=1)
        hit = (enter > 0.) & (enter < exit_)
        r[hit] = np.minimum(enter[hit], r[hit])
    r += np.random.default_rng(17).normal(0., .004, r.shape)
    x, y, z = (d*r[:, None]).T
    return np.column_stack((x*cos(yaw)+y*sin(yaw), y*cos(yaw)-x*sin(yaw), z+4.25))


@pytest.mark.parametrize('velocity', [(0., 0.), (.65, 0.), (-.4, .25)])
def test_map_velocity_on_a_moving_machine(velocity):
    tracker = Obstacles()
    for tick in range(0, 501, 10):
        t = tick*.01
        pose = (1.-.5*t, -5.-1.1*t, pi/2-.1*t)
        point = np.array([-4., -15.]) + t*np.asarray(velocity)
        [(x, y, vx, vy, radius)] = tracker.update(tick, scan(pose,[point]), pose)
        assert .8 < radius < 1.1
        assert (x, y) == pytest.approx(point, abs=.16)
        if t >= .8:
            assert (vx, vy) == pytest.approx(velocity, abs=.19)


def test_crossing_nearly_perpendicular_to_reversing_machine():
    # The same azimuth can repeatedly hit the broad face at different heights.
    # The track should not jump as the visible narrow side changes.
    tracker = Obstacles()
    for tick in range(0, 641, 10):
        t = tick*.01
        pose = (.05, -4.35-max(0., t-2.)*1.18, pi/2-.005*t)
        point = (1.9-.46*t, -15.27)
        [(x, y, vx, vy, _)] = tracker.update(tick, scan(pose, [point]), pose)
        if t >= 1.:
            assert (x, y) == pytest.approx(point, abs=.08)
            assert (vx, vy) == pytest.approx((-.46, 0.), abs=.08)


def test_occlusion_coast_then_expire():
    pose = (0., -5., pi/2)
    tracker = Obstacles()
    for tick in range(0, 101, 10):
        box = [(1.+tick*.01, -15.)]
        [track] = tracker.update(tick, scan(pose,box), pose)
    empty = scan(pose, [])
    [recent] = tracker.update(130, empty, pose)
    assert recent[0] == pytest.approx(2.3, abs=.2)
    assert recent[-1] > track[-1]
    assert tracker.update(170, empty, pose) == []


def test_two_tracks_and_map_mask():
    pose = (0., -5., 0.)
    tracker = Obstacles()
    for tick in range(0, 91, 10):
        boxes = [(-3.+tick*.01, -15.), (4.-tick*.01,-12.), (13., -8.), (1., 4.)]
        tracks = sorted(tracker.update(tick, scan(pose,boxes), pose))
        assert len(tracks) == 2
    assert tracks[0][2] > .7 and tracks[1][2] < -.7


def test_bad_frames():
    tracker = Obstacles()
    pose = (0., -4., 0.)
    with pytest.raises(RuntimeError):
        tracker.update(0, [[0., np.nan, 0.]], pose)
    assert tracker.update(0, [[0., 9., 2.]], pose) == []
    with pytest.raises(RuntimeError):
        tracker.update(0, [[1., 2., 3.]], pose)
