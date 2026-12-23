"""Track unmapped objects in the open transfer aisle from level lidar returns.

All data are metric. The raw-cloud stopping check in cloud.hazard is independent
of segmentation, association, and the presumed minimum pallet footprint here.
"""
from collections import deque
from math import cos, hypot, isfinite, sin

import cv2
import numpy as np

from .cloud import _cloud


def _clusters(points, pose, bounds, footprint):
    x, y, z = _cloud(points)
    px, py, yaw = pose
    raised = (z > .145) & (z < 3.78)
    x, y = x[raised], y[raised]
    east = px + x*cos(yaw) - y*sin(yaw)
    north = py + x*sin(yaw) + y*cos(yaw)
    xmin, xmax, ymin, ymax = bounds
    keep = (east > xmin) & (east < xmax) & (north > ymin) & (north < ymax)
    if not keep.any():
        return
    # At 20 m, adjacent rays are ~0.35 m apart. Different elevation rings
    # can also leave a gap of one pallet width between top and side hits.
    # Connect across that gap; nearby loads may form one enclosing disk.
    xy = np.column_stack((east[keep], north[keep]))
    cells = np.floor((xy - (xmin, ymin)) / .2).astype(int)
    grid = np.zeros(cells.max(axis=0)+1, np.uint8)
    grid[tuple(cells.T)] = 1
    occupied = cv2.dilate(grid, np.ones((7, 7), np.uint8))
    count, labels = cv2.connectedComponents(occupied, connectivity=8)
    which = labels[tuple(cells.T)]
    for i in range(1, count):
        sample = xy[which == i]
        if len(sample) < 2:
            continue
        lo, hi = sample.min(axis=0), sample.max(axis=0)
        side = np.maximum(hi-lo, footprint)
        centre = .5*(lo+hi)
        # A front face may be the only visible part. Extend away from the
        # scanner on axes with a supported planar edge. Keep the midpoint
        # along the face instead of forcing a second, invisible corner.
        offset = np.abs((px, py) - centre)
        for axis, origin in enumerate((px, py)):
            # Within ~10 degrees of a head-on view, repeated returns from
            # different elevation rings may mimic a side wall. Use the
            # observed span along the broad face if sufficiently complete.
            grazing = offset[axis] - .5*side[axis] < .17*offset[1-axis]
            if grazing and hi[axis]-lo[axis] > .65*side[axis]:
                continue
            if origin < lo[axis] and np.count_nonzero(sample[:, axis]-lo[axis] < .025) >= 2:
                centre[axis] = lo[axis] + .5*side[axis]
            elif origin > hi[axis] and np.count_nonzero(hi[axis]-sample[:, axis] < .025) >= 2:
                centre[axis] = hi[axis] - .5*side[axis]
        yield centre, .5*hypot(*side) + .09


class _Track:
    def __init__(self, tick, xy, radius):
        self.history = deque([(tick, xy)])
        self.tick, self.xy, self.radius = tick, xy, radius
        self.velocity = np.zeros(2)

    def predict(self, tick):
        return self.xy + self.velocity*((tick-self.tick)*.01)

    def observe(self, tick, xy, radius):
        self.history.append((tick, xy))
        while self.history[0][0] < tick-80:
            self.history.popleft()
        dt = .01*(tick-self.tick)
        self.xy = .35*self.predict(tick) + .65*xy
        self.radius = max(radius, self.radius-.15*dt)
        self.tick = tick
        # Regress in map coordinates over a short window so ego-motion and
        # changing point densities do not become object velocities.
        if tick-self.history[0][0] >= 30 and len(self.history) >= 3:
            stamp, centres = zip(*self.history)
            t = .01*(np.asarray(stamp)-np.mean(stamp))
            slope = (t @ centres)/(t @ t)
            v = .55*self.velocity + .45*slope
            self.velocity = v if hypot(*v) > .065 else np.zeros(2)


class Obstacles:
    """One instance per sensor. Update once per cloud, with 100 Hz tick stamps.

    Return (map x, map y, vx, vy, radius) tuples. Defaults describe the
    surveyed clear aisle and axis-aligned pallets in ShantuiIndoor.
    """
    def __init__(self, bounds=(-19., 12., -30., -.45), footprint=1.1):
        self.bounds, self.footprint = bounds, footprint
        self._tracks = []
        self._last = -1

    def update(self, tick, points, pose):
        if not all(map(isfinite, (*pose, tick))) or tick <= self._last:
            raise RuntimeError('Invalid pose or unordered obstacle scan')
        observations = list(_clusters(points, pose, self.bounds, self.footprint))
        self._last = tick
        self._tracks = [tr for tr in self._tracks if tick-tr.tick <= 60]
        # One-to-one gated nearest neighbours from predicted centres.
        pairs = []
        for i, tr in enumerate(self._tracks):
            expected = tr.predict(tick)
            for j, (xy, _) in enumerate(observations):
                distance = hypot(*(xy-expected))
                if distance < .45 + 3.*.01*(tick-tr.tick):
                    pairs.append((distance, i, j))
        assigned, used = set(), set()
        for _, i, j in sorted(pairs):
            if i not in assigned and j not in used:
                self._tracks[i].observe(tick, *observations[j])
                assigned.add(i)
                used.add(j)
        for j, obs in enumerate(observations):
            if j not in used:
                self._tracks.append(_Track(tick, *obs))
        # Brief occlusion: keep predicting and grow the uncertainty disk.
        return [tuple(map(float, (*tr.predict(tick), *tr.velocity,
                                  tr.radius+.006*(tick-tr.tick)))) for tr in self._tracks]
