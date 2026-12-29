"""Synthetic metric walls with an asymmetric permanent wall panel."""
import math

import numpy as np
import pytest

from shantui_localization.amcl import Amcl


def _walls(panel):
    # Segment form (x0,y0,x1,y1), mark a side with a 2 m protrusion.
    walls = [(-12, -9, 12, -9), (-12, 9, 12, 9), (-12, -9, -12, 9)]
    if panel:
        walls += [(12, -9, 12, -6), (12, -6, 10, -6), (10, -6, 10, 2),
                  (10, 2, 12, 2), (12, 2, 12, 9)]
    else:
        walls.append((12, -9, 12, 9))
    return walls


def _map(panel=True):
    return np.vstack([np.linspace((x, y), (u, v), int((abs(u-x)+abs(v-y))*20)+1)
                      for x, y, u, v in _walls(panel)])


def _scan(pose, panel=True):
    x, y, yaw = pose
    a = yaw+np.arange(720)*np.pi/360
    dx, dy = np.cos(a), np.sin(a)
    ranges = np.full(720, np.inf)
    with np.errstate(divide='ignore', invalid='ignore'):
        for x0, y0, x1, y1 in _walls(panel):
            if x0 == x1:
                r, low, high = (x0-x)/dx, min(y0, y1), max(y0, y1)
                hit = y+dy*r
            else:
                r, low, high = (y0-y)/dy, min(x0, x1), max(x0, x1)
                hit = x+dx*r
            ranges = np.minimum(ranges, np.where((r > 0) & (low <= hit) & (hit <= high), r, np.inf))
    return ranges


def test_asymmetric_map_disambiguates_alternate_start():
    truth = (2., -1., 1.2)
    wrong = (-2., 1., 1.2-math.pi)
    a = Amcl(_map(), [wrong, truth])
    estimate = a.step((0., 0., 0.), _scan(truth))
    assert estimate == pytest.approx(truth, abs=.003)
    assert a.confidence > .9
    assert a.inliers > 670
    assert a.rmse < .002
    assert a.covariance.shape == (3, 3)
    assert np.linalg.eigvalsh(a.covariance).min() > -1e-10


def test_symmetric_map_cannot_disambiguate_without_a_landmark():
    truth = (2., -1., 1.2)
    wrong = (-2., 1., 1.2-math.pi)
    a = Amcl(_map(False), [truth, wrong])
    ring = _scan(truth, False)
    with pytest.raises(RuntimeError, match='ambiguous'):
        a.step((0., 0., 0.), ring)
    a.reset(truth)
    assert a.step((0., 0., 0.), ring) == pytest.approx(truth, abs=.003)


def test_reverse_and_turn_with_occlusion_and_motion_error():
    p = np.array([0.3, -1., 3.12])
    a = Amcl(_map(), p+(.36, -.22, -.04))
    rng = np.random.default_rng(14)
    initial = a.count
    for i in range(40):
        d = (.0, .0, .0) if i == 0 else (-.1, .008, .008)
        c, s = np.cos(p[2]), np.sin(p[2])
        p += (d[0]*c-d[1]*s, d[0]*s+d[1]*c, d[2])
        p[2] = math.remainder(p[2], math.tau)
        ring = _scan(p)+rng.normal(0., .005, 720)
        ring[45:100] = 0.
        ring[::5] *= .5
        odom = (d[0]*1.08, d[1], d[2])
        assert a.step(odom, ring) == pytest.approx(p, abs=.003)
    assert 96 <= a.count < initial


def test_rejects_invalid_inputs_and_wrong_room():
    truth = (0., -1., .3)
    a = Amcl(_map(), truth)
    for scan in ([], np.zeros(720), np.full(720, np.nan), np.ones(720), _scan((5., 4., .3))):
        with pytest.raises(RuntimeError):
            a.step((0., 0., 0.), scan)
    with pytest.raises(RuntimeError):
        a.step((np.nan, 0., 0.), _scan(truth))


def test_parallel_walls_with_a_few_spurious_perpendicular_hits():
    truth = (0., 0., 0.)
    a = Amcl(_map(False), truth)
    scan = _scan(truth, False)
    # All but eight of the surviving beams see the two y-normal walls.
    visible = np.abs(np.sin(np.arange(720)*np.pi/360)) > .8
    visible[:8] = True
    with pytest.raises(RuntimeError, match='independent wall'):
        a.step((0., 0., 0.), np.where(visible, scan, 0.))
