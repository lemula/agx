"""Pile shape estimates from noisy, partial, levelled lidar returns."""
from math import cos, pi, sin

import numpy as np
import pytest

from shantui_perception.face import measure_face


def samples(pose, east, north, above):
    x, y, yaw = pose
    de, dn = east-x, north-y
    return np.column_stack((de*cos(yaw)+dn*sin(yaw), dn*cos(yaw)-de*sin(yaw), above))


@pytest.mark.parametrize('bay, yaw', [(0., pi/2), (-12.3, pi/2+.06)])
def test_fresh_and_previously_cut_face(bay, yaw):
    pose = (bay+1.85, -4.8, yaw)
    # A fresh flank and a recessed, steeper cut with grains at the former toe.
    x, z = np.meshgrid(np.arange(-3.8, 3.81, .04), np.arange(.05, 1.92, .05))
    x, z = x.ravel(), z.ravel()
    cut = np.abs(x) < 1.10
    y = np.where(cut, 2.65+z/.84, 2.20+z/.66)
    p = samples(pose, bay+x, y, z)
    debris = samples(pose, bay+x[cut], 2.21+.25*z[cut], .04*z[cut])
    points = np.vstack((p, debris))
    points += np.random.default_rng(125).normal(0., .005, points.shape)
    rows = measure_face(points.astype(np.float32), pose, bay)
    assert len(rows) >= 35
    assert all(b[0]-a[0] >= .199 for a, b in zip(rows, rows[1:]))
    for x, toe, slope, h in rows:
        if abs(x-bay) < .9:
            assert (toe, slope) == pytest.approx((2.65, .84), abs=.025)
        if abs(x-bay) > 1.3:
            assert (toe, slope) == pytest.approx((2.20, .66), abs=.025)
        assert 1.72 < h < 2.


def test_wall_occlusion_gaps_and_stray_returns():
    pose = (0., -4., pi/2)
    h = np.linspace(.12, 1.2, 50)
    y = 2.5+h/.60
    # A vertical object blocks x=0. There is no evidence behind a missing band
    # at x=.2 even though a line spanning both fragments would fit perfectly.
    east = np.zeros_like(h)
    gap = (h < .31) | (h > .79)
    points = np.vstack((samples(pose, east, 2.10+east, h),
                        samples(pose, east, y, h),
                        samples(pose, east[gap]+.2, y[gap], h[gap]),
                        samples(pose, east+.4, y, h),
                        samples(pose, east[:3]+.4, y[:3]-.6, h[:3]),
                        samples(pose, east+5., y, h)))
    rows = measure_face(points, pose, 0.)
    assert len(rows) == 1
    assert rows[0][:3] == pytest.approx((.4, 2.5, .6))


def test_unknown_profiles_are_not_filled_in():
    pose = (0., -4., pi/2)
    assert measure_face([[8., .1, .3]], pose, 0.) == []
    with pytest.raises(RuntimeError):
        measure_face([[8., .1, .3]], pose, np.nan)
    with pytest.raises(RuntimeError):
        measure_face([[8., .1, np.inf]], pose, 0.)
