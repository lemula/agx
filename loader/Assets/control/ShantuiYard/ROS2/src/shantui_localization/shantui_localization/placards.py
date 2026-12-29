"""Independent visual check of a map pose, separate from task placard selection."""
from math import cos, radians, sin, tan

import cv2
import numpy as np


# IndoorBuilder and DualYardBuilder. The 1.6 m prints have a 1.2 m black
# square after excluding the white quiet zone. Coordinates are map X,Y,Z.
_BOARDS = {1: (-12.3, .05, 4.5), 2: (0., .05, 4.5),
           13: (16.45, -7.8, 4.2), 14: (16.45, -12.8, 4.2)}
_CORNERS = np.array([[-.6, .6, 0.], [.6, .6, 0.], [.6, -.6, 0.], [-.6, -.6, 0.]])
_FOCAL = 160 / tan(radians(34))
_K = np.array([[_FOCAL, 0., 239.5], [0., _FOCAL, 159.5], [0., 0., 1.]])
_TAGS = cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_4X4_50)


def _legible(pixels):
    # A planar square can produce two IPPE solutions. Require a physically
    # plausible image fit, but never pick the first pose as an absolute fix.
    ok, rotations, offsets, errors = cv2.solvePnPGeneric(
        _CORNERS, pixels, _K, None, flags=cv2.SOLVEPNP_IPPE_SQUARE)
    if not ok:
        return False
    for r, t, err in zip(rotations, offsets, errors.ravel()):
        if not np.isfinite(err) or err > 1.5:
            continue
        rot, _ = cv2.Rodrigues(r)
        if rot[:, 2] @ t.ravel() < 0 and np.all(_CORNERS @ rot[2] + t[2, 0] > 0):
            return True
    return False


def _residual(tag, pixels, pose):
    x, y, yaw = pose
    c, s = cos(yaw), sin(yaw)
    # Virtual horizontal mast 4.25 m above floor, front camera tilted down 12°.
    origin = np.array([x + .25*c, y + .25*s, 4.25 - .14])
    a, b = cos(radians(12)), sin(radians(12))
    optical = np.array([[s, -c, 0.], [-b*c, -b*s, -a], [a*c, a*s, -b]])
    right = np.array([1., 0., 0.] if tag in (1, 2) else [0., -1., 0.])
    up = np.array([0., 0., 1.])
    center = np.array(_BOARDS[tag]) - origin
    board = center + _CORNERS[:, :1]*right + _CORNERS[:, 1:2]*up
    projected = board @ optical.T @ _K.T
    if center @ np.cross(right, up) >= 0 or np.any(projected[:, 2] <= .08):
        return 1000.  # Behind the camera or looking through the board.
    delta = projected[:, :2] / projected[:, 2:] - pixels
    return float(np.sqrt(np.mean(np.sum(delta**2, axis=1))))


def inspect(rgb, pose):
    """Return (id, RMS corner error in pixels) at exposure time, or None.

    Validate the largest independently readable surveyed board. A missing,
    uncalibrated or duplicated marker provides no positive localization evidence.
    """
    if rgb.shape != (320, 480, 3) or rgb.dtype != np.uint8 or not np.isfinite(pose).all():
        return None
    corners, ids, _ = cv2.aruco.detectMarkers(cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY), _TAGS)
    if ids is None:
        return None
    for pts, tag in sorted(zip(corners, ids.ravel()), key=lambda p: -cv2.contourArea(p[0])):
        if tag not in _BOARDS or np.count_nonzero(ids == tag) != 1 or cv2.contourArea(pts) < 310:
            continue
        pixels = pts[0].astype(np.float64)
        if _legible(pixels):
            return int(tag), _residual(tag, pixels, pose)
    return None
