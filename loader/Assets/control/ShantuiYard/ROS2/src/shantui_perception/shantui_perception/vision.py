"""Read visible ArUco placards and inspect registered images. No scene labels."""
import cv2
import numpy as np

cv2.setNumThreads(1)
aruco = cv2.aruco
tags = aruco.getPredefinedDictionary(aruco.DICT_4X4_50)


def placard(rgb, *, pile=False):
    """Require a single legible tag near the approaching machine's optical axis."""
    if rgb.shape != (320, 480, 3):
        raise RuntimeError('Front camera calibration mismatch')
    grey = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
    corners, ids, _ = aruco.detectMarkers(grey, tags)
    if ids is None:
        return -1
    # The outer S02 lanes are 2.55 m off centre. The moving scan sees the
    # board at ~4.7 m optical depth (f=237 px), i.e. ~129 px off axis.
    # Include either lane with alignment margin, keeping H03's original ROI.
    half_width = 145 if pile else 125
    visible = [int(k) for pts, k in zip(corners, ids.ravel())
               if abs(pts[0,:,0].mean()-240) < half_width and cv2.contourArea(pts) > 310]
    return visible[0] if len(visible) == 1 else -1


def sand_color(rgb):
    """Coarse dry-sand appearance check in the lower forward field, behind the lip."""
    area = rgb[163:233, 170:310].astype(np.float32)
    r, g, b = area.transpose(2, 0, 1)
    return float(np.mean((r > 1.08*g) & (g > 1.15*b) & (r > 72) & (b > .30*r)))


def headroom(depth):
    """Orthographic top range camera, 7.5 m above the apron; rim at 1.45 m."""
    d = np.asarray(depth)
    if d.shape != (82, 62) or not np.isfinite(d).all():
        raise RuntimeError('Invalid H03 overhead depth frame')
    if np.mean((d >= 5.8) & (d < 7.40)) < .95:
        raise RuntimeError('H03 range dropout or obstructed view')
    return float(np.percentile(d, .5) - (7.5-1.45))
