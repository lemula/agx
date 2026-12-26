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


@pytest.mark.parametrize('offset', [-130, 130])
def test_moving_pile_scan_at_outer_lane(offset):
    frame = np.full((320,480,3), 220, np.uint8)
    x = 240 + offset - 30
    frame[32:92,x:x+60] = cv2.aruco.drawMarker(tags, 2, 60)[:,:,None]
    assert placard(frame, pile=True) == 2
    assert placard(frame) == -1
    # Two readable placards must never resolve to the expected one by ID.
    frame[32:92,210:270] = cv2.aruco.drawMarker(tags, 14, 60)[:,:,None]
    assert placard(frame, pile=True) == -1


def test_pile_scan_preserves_off_axis_and_wrong_id_rejections():
    frame = np.full((320,480,3), 220, np.uint8)
    frame[32:92,36:96] = cv2.aruco.drawMarker(tags, 2, 60)[:,:,None]
    assert placard(frame, pile=True) == -1
    frame[32:92,340:400] = cv2.aruco.drawMarker(tags, 14, 60)[:,:,None]
    assert placard(frame, pile=True) == 14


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
