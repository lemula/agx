"""Render square markers at fixed camera pixels, independent of the estimator."""
from math import pi

import cv2
import numpy as np
import pytest

from shantui_localization.placards import inspect


def _frame(tag, corners):
    tags = cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_4X4_50)
    code = cv2.aruco.drawMarker(tags, tag, 120)
    transform = cv2.getPerspectiveTransform(
        np.float32([[0, 0], [119, 0], [119, 119], [0, 119]]), np.float32(corners))
    gray = cv2.warpPerspective(code, transform, (480, 320), borderValue=255)
    return cv2.cvtColor(gray, cv2.COLOR_GRAY2RGB)


_SAND = [(205, 55), (269, 54), (267, 119), (207, 119)]
_HOPPER = [(223, 91), (254, 91), (254, 122), (224, 122)]


@pytest.mark.parametrize('tag, pose, corners', [
    (1, (-12.24, -4.88, 1.574), _SAND),
    (2, (.06, -4.88, 1.574), _SAND),
    (13, (6.98, -7.79, -.0036), _HOPPER),
    (14, (6.98, -12.79, -.0036), _HOPPER),
])
def test_global_reprojection_agrees_only_at_correct_end(tag, pose, corners):
    rgb = _frame(tag, corners)
    code, rms = inspect(rgb, pose)
    assert code == tag and rms < 2.
    x, y, yaw = pose
    assert inspect(rgb, (36-x, -16-y, yaw+pi))[1] > 100


def test_detects_lateral_disagreement_even_when_marker_is_in_front():
    rgb = _frame(2, _SAND)
    assert inspect(rgb, (.8, -4.88, 1.574))[1] > 25


def test_no_evidence_on_missing_unknown_or_duplicate_tag():
    pose = (0, -4.88, pi/2)
    assert inspect(np.zeros((320, 480, 3), np.uint8), pose) is None
    assert inspect(_frame(37, _SAND), pose) is None
    rgb = _frame(2, _SAND)
    assert inspect(np.minimum(rgb, np.roll(rgb, 120, axis=1)), pose) is None
