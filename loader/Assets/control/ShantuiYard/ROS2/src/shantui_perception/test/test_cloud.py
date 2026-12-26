"""Synthetic lidar returns generated from tilted surfaces and angular samples."""
from math import pi

import numpy as np
import pytest

from shantui_perception.cloud import hazard, hopper, sand_ranges


def rays():
    a, e = np.deg2rad(np.meshgrid(np.arange(-40, 40, .5), np.arange(12, 48, .35)))
    return np.tan(a), np.tan(e)/np.cos(a)


def cloud(x, y, z, keep):
    data = np.column_stack((x[keep], y[keep], z[keep]))
    data += np.random.default_rng(77).normal(0, .004, data.shape)
    return data.astype(np.float32)


@pytest.mark.parametrize('toe, grade', [(7.78, .66), (8.38, .45), (7.53, .74)])
def test_measured_toe(toe, grade):
    lateral, down = rays()
    x = (4.25 + grade*toe) / (grade + down)
    z = 4.25-down*x
    p = cloud(x, x*lateral, z, z > 0)
    assert sand_ranges(p, 4.89) == pytest.approx([toe-4.89]*5, abs=.035)
    half = p[p[:, 1] > -.19]
    assert sand_ranges(half, 4.89)[:2] == [-1., -1.]
    with pytest.raises(RuntimeError):
        sand_ranges(p[p[:, 1] > .2], 4.89)
    p[:, 2] = .5
    with pytest.raises(RuntimeError):
        sand_ranges(p, 4.89)


def bin_face(offset, heading, width=4.4, height=1.45):
    lateral, down = rays()
    x = 5.8/(1-heading*lateral)
    y = x*lateral
    z = 4.25-down*x
    return cloud(x, y, z, (np.abs(y-offset) <= width/2) & (z > .24) & (z < height))


@pytest.mark.parametrize('offset, heading', [(.09, -.02), (-.06, .01), (0., 0.)])
def test_feed_wall(offset, heading):
    assert hopper(bin_face(offset, heading)) == pytest.approx((5.8, offset), abs=.04)
    for p in (bin_face(offset, heading, width=2.), bin_face(offset, heading, height=1.12)):
        with pytest.raises(RuntimeError):
            hopper(p)


def test_rear_front_sweep_and_stopping_distance():
    def margin(x, y, speed, gamma=0.):
        return hazard([[x, y, 1.4]], (0., -6., pi/2), speed, gamma, 'ExitBay')
    assert margin(6., 0., 0.) > 0
    assert margin(6., 0., 1.2) <= 0
    assert margin(-3., 0., -1.2) <= 0
    assert margin(-3., 0., 1.2) > 0
    assert margin(5., 2.4, 1.) > 0
    assert margin(5., 2.4, 1., .35) <= 0


def test_contact_envelope_excludes_unexpected_obstacles():
    pose = (0., -2.4, pi/2)
    assert hazard([[5., 0., .25]], pose, .4, 0., 'Fill') > 0
    assert hazard([[5., 0., 1.4]], pose, .4, 0., 'Fill') <= 0
    pose = (8.6, -7.8, 0.)
    assert hazard([[4.2, 0., 1.45]], pose, 0., 0., 'Tip') > 0
    assert hazard([[4., 0., 1.4]], pose, 0., 0., 'Tip') <= 0
    assert hazard([[4.2, 0., 1.45]], pose, 0., 0., 'EnterBay') <= 0


def test_overhead_return_depends_on_implement_and_mast():
    p = [[2., 0., 3.93]]
    assert hazard(p, (1.7, -1.85, pi/2), .4, 0., 'Fill') > 0
    assert hazard(p, (5., -7.8, 0.), .9, 0., 'EnterDock') <= 0
    assert hazard(p, (7., -7.8, 0.), 0., 0., 'Raise') <= 0
    assert hazard([[.2, 0., 4.1]], (1.7, -1.85, pi/2), .4, 0., 'Fill') <= 0


@pytest.mark.parametrize('p', [[], [[0., 0., 0.]], [[1., 2., np.nan]]])
def test_invalid_cloud_is_not_clear(p):
    with pytest.raises(RuntimeError):
        hazard(p, (0., 0., 0.), 0., 0., 'Start')
