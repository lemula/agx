"""Surveyed, stationary geometry. No vehicle poses, piles or moving objects."""
from math import cos, sin, pi
from pathlib import Path

import numpy as np


def rotate(xy, angle):
    c, s = cos(angle), sin(angle)
    return xy @ np.array([[c, s], [-s, c]])


def compose(a, b):
    c, s = cos(a[2]), sin(a[2])
    return a[0]+c*b[0]-s*b[1], a[1]+s*b[0]+c*b[1], a[2]+b[2]


def relative(a, b):
    c, s = cos(a[2]), sin(a[2])
    u, v = b[0]-a[0], b[1]-a[1]
    return c*u+s*v, -s*u+c*v, (b[2]-a[2]+pi) % (2*pi)-pi


def horizontal(ranges):
    r = np.asarray(ranges, float)
    if r.shape != (720,):
        raise RuntimeError('Expected 720 horizontal beams')
    a = np.arange(720)*pi/360
    good = np.isfinite(r) & (r > .25) & (r <= 90)
    return np.column_stack((r[good]*np.cos(a[good]), r[good]*np.sin(a[good])))


class Survey:
    bounds = (-21., 57., -32., 16.)
    height = 4.25

    def __init__(self, path=None):
        if path is None:
            from ament_index_python.packages import get_package_share_directory
            path = Path(get_package_share_directory('shantui_localization'))/'config/hall.csv'
        self.targets = np.loadtxt(path, skiprows=1, delimiter=',', ndmin=2)
        if (self.targets.shape[1] != 6 or not np.isfinite(self.targets).all() or
                not (self.targets[:, 1::2] > self.targets[:, ::2]).all()):
            raise ValueError('Invalid surveyed geometry')
        # axis, coordinate, horizontal interval, height interval, target number.
        self.faces = []
        samples = []
        for label, box in enumerate([(*self.bounds, 0., 10.5), *self.targets]):
            x0, x1, y0, y1, low, high = box
            for axis, k, lo, hi in ((0,x0,y0,y1), (0,x1,y0,y1), (1,y0,x0,x1), (1,y1,x0,x1)):
                self.faces.append((axis, k, lo, hi, low, high, label))
                if low <= self.height <= high:
                    u = np.linspace(lo, hi, round((hi-lo)*20)+1)
                    xy = np.column_stack((np.full_like(u,k), u))
                    samples.append(xy[:, ::-1] if axis else xy)
        self.xy = np.concatenate(samples)

    def evidence(self, xyz, pose):
        """Count distinct surveyed reflectors, without knowing a point's ID."""
        if not len(xyz):
            return 0, 0.
        xy = rotate(xyz[:, :2], pose[2])+pose[:2]
        x, y = xy.T
        z = xyz[:, 2]+self.height
        hits = np.zeros(len(x), bool)
        n = 0
        for x0,x1,y0,y1,z0,z1 in self.targets:
            mask = ((x >= x0-.14) & (x <= x1+.14) & (y >= y0-.14) & (y <= y1+.14) &
                    (z >= z0-.25) & (z <= z1+.25))
            hits |= mask
            n += int(mask.sum() >= 3)
        return n, float(hits.mean())
