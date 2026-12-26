"""Geometry in the levelled rear-axle lidar frame: forward, left, above grade (m)."""
from math import cos, sin, isfinite

import numpy as np


def _cloud(points):
    p = np.asarray(points)
    if p.ndim != 2 or p.shape[1] != 3 or not len(p) or not np.isfinite(p).all():
        raise RuntimeError('Missing or invalid lidar cloud')
    if not np.any(p[:, :2]):
        raise RuntimeError('No lidar returns')
    return p.T


def _line(u, v):
    """Ordinary least squares, with centring to avoid losing precision at range."""
    a = u - u.mean()
    b = v - v.mean()
    slope = float((a @ b) / max(float(a @ a), 1e-9))
    residual = b - slope*a
    return slope, float(v.mean() - slope*u.mean()), float(np.sqrt(np.mean(residual**2)))


def sand_ranges(points, reach):
    """Extrapolate five independent, continuous slope profiles down to the floor."""
    x, y, z = _cloud(points)
    if not isfinite(reach) or reach <= 0:
        raise RuntimeError('Invalid cutting edge reach')
    roi = (x > reach + .20) & (x < reach + 7.) & (z > .055) & (z < 1.25)
    ranges = [-1.] * 5
    for i, center in enumerate(np.arange(-2, 3)*.39):
        indices = np.flatnonzero(roi & (np.abs(y-center) <= .19))
        if len(indices) < 9:
            continue
        ordered = indices[x[indices].argsort()]
        # Discard isolated grains, never fit a ramp between disjoint surfaces.
        for part in np.split(ordered, np.flatnonzero(np.diff(x[ordered]) > .23)+1):
            if len(part) < 9 or x[part[-1]]-x[part[0]] < .52:
                continue
            face = part[x[part] < x[part[0]] + 1.15]
            slope, offset, rms = _line(x[face], z[face])
            if not .24 < slope < 1.12 or rms > .105 or z[face].min() > .29:
                break
            toe = -offset/slope
            if .4 <= toe-reach <= 5.8 and abs(toe-x[part[0]]) < .55:
                ranges[i] = float(toe-reach)
            break
    if sum(v > 0 for v in ranges) < 3:
        raise RuntimeError('No continuous diggable slope')
    return ranges


def hopper(points):
    """Find the broad upright feed wall and its upper lip at the H03 gate."""
    x, y, z = _cloud(points)
    roi = (x > 4.6) & (x < 6.8) & (np.abs(y) < 2.7) & (z > .25) & (z < 1.53)
    if roi.sum() < 80:
        raise RuntimeError('Hopper not visible')
    # Extract the modal range. Reject anything that cannot be explained by
    # a single near-frontal wall, including clutter in front of the feed wall.
    face = roi & (np.abs(x - np.median(x[roi])) < .24)
    if face.sum() < 80 or np.ptp(y[face]) < 3.9:
        raise RuntimeError('Hopper face incomplete')
    slope, offset, rms = _line(y[face], x[face])
    wall = face & (np.abs(x-slope*y-offset) < .05)
    lip = wall & (z > 1.28)
    if abs(slope) > .09 or rms > .045 or lip.sum() < 15 or z[wall].min() > .60:
        raise RuntimeError('Hopper wall or rim mismatch')
    low, high = np.percentile(y[wall], [0.25, 99.75])
    width = high-low
    bins = np.linspace(low, high, 12)
    if (not 4.10 < width < 4.52 or not 1.36 < np.percentile(z[wall], 99) < 1.51
            or np.histogram(y[lip], bins=bins)[0].min() < 1
            or np.histogram(y[wall & (z < .95)], bins=bins)[0].min() < 1):
        raise RuntimeError('Hopper span, height or visibility mismatch')
    center = float((low+high)*.5)
    return float(offset+slope*center), center


_BAY = {'Start', 'Lower', 'Scan', 'Approach', 'Probe', 'Cut', 'Fill', 'Breakout',
        'Reverse', 'Weigh', 'Seal', 'ExitBay', 'EnterBay'}
_BIN = {'EnterDock', 'Raise', 'Dock', 'Tip', 'RollBack', 'BackClear', 'LowerClear',
        'Verify', 'Complete', 'Full', 'ExitDock'}


def hazard(points, pose, speed, gamma, stage, *, bay_x=0., dock_y=-7.8):
    """Return signed remaining stopping margin, 99 for a clear local corridor.

    Test both frame footprints at all times; extend the leading one by
    latency, braking and a lateral turning allowance. Negative means brake.
    """
    x, y, z = _cloud(points)
    px, py, yaw = pose
    if not all(map(isfinite, (px, py, yaw, speed, gamma))):
        raise RuntimeError('Invalid pose for obstacle detection')
    stop = .20*abs(speed) + speed*speed/(2*.9)
    # Above the lowered linkage, only the roof mast reaches the S02 overhead
    # sign band. Include its own braking corridor, not the full bucket reach.
    high = ((np.abs(y) < .40) & (np.abs(x) < .40+stop))
    if stage in {'EnterDock', 'Raise', 'Dock', 'Tip', 'RollBack', 'BackClear', 'LowerClear'}:
        high |= x > 1.48
    candidate = (z > .145) & ((z < 3.78) | high) & (x > -9.) & (x < 12.) & (np.abs(y) < 5.)
    if not candidate.any():
        return 99.
    x, y, z = x[candidate], y[candidate], z[candidate]
    east = px + x*cos(yaw) - y*sin(yaw)
    north = py + x*sin(yaw) + y*cos(yaw)
    permitted = np.zeros(len(x), dtype=bool)
    if stage in _BAY:
        # The mapped material envelope permits only a sloping surface.
        # A vertical crate or divider rising above it remains an obstacle.
        inset = np.minimum(4.6-np.abs(east-bay_x), np.minimum(north-2.2, 11.6-north))
        permitted |= (inset > -.20) & (z <= np.minimum(2.5, .75*inset+.32))
    if stage in _BIN and abs(yaw) < .14 and abs(py-dock_y) < .28:
        permitted |= ((east > 12.72) & (east < 16.28) & (np.abs(north-dock_y) < 2.28)
                      & (z < 1.52))
    x, y = x[~permitted], y[~permitted]
    # Hinge 1.48 m in front of the rear axle. Front coordinates rotate about
    # the hinge, so the bucket sweep differs from the rear chassis corridor.
    u = (x-1.48)*cos(gamma)+y*sin(gamma)
    v = y*cos(gamma)-(x-1.48)*sin(gamma)
    turn = min(.65, abs(sin(gamma))*(.65+stop))
    front = (u > -.28) & (np.abs(v) < 1.48 + (turn if speed >= 0 else 0))
    rear = (x < 1.76) & (np.abs(y) < 1.48 + (turn if speed < 0 else 0))
    a = np.min(u[front], initial=110.) - 3.76 - .24 - (stop if speed >= 0 else 0)
    b = np.min(-x[rear], initial=110.) - 2.1 - .24 - (stop if speed < 0 else 0)
    return float(min(99., a, b))
