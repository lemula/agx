"""Analytic first returns from the rectangle, including occlusions and slip."""
from math import cos, pi, sin

import numpy as np
import pytest

from shantui_perception.localization import Localization


def scan(x=.05, y=-5.58, yaw=pi/2, seed=1):
    angle = np.arange(720) * pi/360 + yaw
    dx, dy = np.cos(angle), np.sin(angle)
    with np.errstate(divide='ignore'):
        tx = (np.where(dx > 0., 57., -21.) - x) / dx
        ty = (np.where(dy > 0., 16., -32.) - y) / dy
    rng = np.random.default_rng(seed)
    ranges = np.minimum(tx, ty) + rng.normal(0., .005, len(dx))
    ranges[20:115] = 0.
    ranges[::4] *= rng.uniform(.1, .99, len(dx[::4]))
    return ranges


def test_alignment_with_partial_visibility_and_starting_error():
    loc = Localization()
    actual = (.31, -5.87, pi/2-.065)
    assert loc.update(0, 0., 0., scan(*actual)) == pytest.approx(actual, abs=.002)
    assert loc.rmse < .008 and loc.inliers > 400


def test_motion_between_scans_and_slip():
    loc = Localization()
    x, y, yaw = .05, -5.58, pi/2
    loc.update(0, 0., 0., scan())
    for i in range(1, 101):
        yaw += .002
        x += .004*cos(yaw-.001)
        y += .004*sin(yaw-.001)
        cloud = scan(x, y, yaw, i) if i % 10 == 0 else None
        estimate = loc.update(i, .7, .20, cloud)
        if i >= 10:
            assert estimate == pytest.approx((x, y, yaw), abs=.004)
            assert loc.speed == pytest.approx(.4, abs=.015)
    loc.update(101, 0., 0., None)
    assert loc.speed == 0.


@pytest.mark.parametrize('bad', [None, np.zeros(720), np.ones(720), scan()[:360],
                                 np.full(720, np.inf), scan(3., 1.)])
def test_no_initial_pose_without_a_valid_match(bad):
    with pytest.raises(RuntimeError):
        Localization().update(0, 0., 0., bad)


def test_scan_age_and_inconsistent_motion():
    loc = Localization()
    loc.update(0, 0., 0., scan())
    for tick in range(1, 16):
        loc.update(tick, 0., 0., None)
    with pytest.raises(RuntimeError, match='expired'):
        loc.update(16, 0., 0., None)
    loc = Localization()
    loc.update(0, 0., 0., scan())
    with pytest.raises(RuntimeError, match='sequence'):
        loc.update(2, 0., 0., None)
    with pytest.raises(RuntimeError, match='odometry'):
        loc.update(1, np.nan, 0., None)
