import cv2
import numpy as np
import pytest
from shantui_perception.vision import headroom, placard, sand_color, tags


@pytest.mark.parametrize('code', [2, 13, 14])
def test_rendered_code_must_be_readable(code):
    frame = np.full((320,480,3), 210, np.uint8)
    frame[68:128,192:252] = cv2.aruco.drawMarker(tags, code, 60)[:,:,None]
    assert placard(frame) == code
    frame[68:98,192:252] = 82
    assert placard(frame) == -1


def test_ambiguous_or_dark_or_off_axis():
    frame = np.full((320,480,3), 220, np.uint8)
    for x in (15,162,268):
        frame[68:128,x:x+60] = cv2.aruco.drawMarker(tags, 2, 60)[:,:,None]
    assert placard(frame) == -1
    assert placard(np.zeros_like(frame)) == -1
    assert sand_color(frame) == 0
    frame[175:221,178:293] = (215,162,84)
    assert sand_color(frame) > .3


def test_depth_camera_rejects_dropouts_and_measures_local_peak():
    d = np.full((82,62),7.26,dtype=np.float32)
    assert headroom(d) == pytest.approx(1.21)
    d[30:42,12:30] = 6.48
    assert headroom(d) == pytest.approx(.43)
    d[:12] = 0.
    with pytest.raises(RuntimeError):
        headroom(d)
    d[4,4] = np.nan
    with pytest.raises(RuntimeError):
        headroom(d)
