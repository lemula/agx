"""Single-frame, map-aligned profiles of the visible working face of a bay."""
from math import cos, isfinite, sin

import numpy as np

from .cloud import _cloud, _line


def _profile(y, h):
    """Estimate the toe of the main rising surface, excluding loose grains."""
    order = np.argsort(y)
    y, h = y[order], h[order]
    # Do not join surfaces across an occlusion. An isolated group of a few
    # grains can be ignored; a substantial but invalid foreground blocks us.
    for group in np.split(np.arange(y.size), np.flatnonzero(np.diff(y) > .23) + 1):
        if len(group) < 5:
            continue
        sy, sh = y[group], h[group]
        # The bottom decimetre often contains the tread of a previous cut.
        # Fit only the lower rising face, well below the flat crest.
        low = (sh <= 1.08) & (sy <= sy[0] + 1.55)
        if low.sum() < 10 or sh[low].min() > .32:
            return
        a, b = sy[low], sh[low]
        slope, offset, _ = _line(a, b)
        clean = np.abs(b - slope*a - offset) <= .10
        if clean.sum() < max(9, .78*len(a)):
            return
        a, b = a[clean], b[clean]
        if np.ptp(a) < .5 or np.ptp(b) < .30 or np.max(np.diff(a)) > .23:
            return
        slope, offset, rms = _line(a, b)
        if not .24 < slope < 1.12 or rms > .065:
            return
        toe = -offset/slope
        if 1.95 <= toe <= 7.0 and -.08 <= a[0]-toe <= .65:
            # A high quantile is less sensitive than the maximum to flying grains.
            return float(toe), float(slope), float(np.quantile(sh, .95))
        return


def measure_face(points, pose, bay_x):
    """Return supported (map x, map toe y, rise/run, visible height m) rows.

    PointCloud2 samples are levelled (forward, left, above grade), just as in
    cloud.sand_ranges. Gaps in this 20 cm grid are unknown, never empty space.
    """
    forward, left, h = _cloud(points)
    px, py, yaw = pose
    if not all(map(isfinite, (px, py, yaw, bay_x))):
        raise RuntimeError('Invalid lidar pose or source bay')
    x = px + forward*cos(yaw) - left*sin(yaw) - bay_x
    y = py + forward*sin(yaw) + left*cos(yaw)
    roi = ((forward > 0.) & (np.abs(x) < 4.10) & (y > 1.9) & (y < 9.)
           & (h > .115) & (h < 2.5))
    cells = np.rint(x[roi]*5.).astype(int)
    y, h = y[roi], h[roi]
    rows = []
    for i in np.unique(cells):
        keep = cells == i
        fit = _profile(y[keep], h[keep])
        if fit is not None:
            rows.append((float(bay_x + i/5.), *fit))
    return rows
