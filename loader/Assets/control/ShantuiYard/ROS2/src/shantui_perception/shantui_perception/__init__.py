"""Measurements in SI, sampled at 100 Hz. Recalibrate for a different machine."""
from math import isfinite
from statistics import median


def toe_range(scan):
    """Five lane-profile distances from the bucket lip. Negative denotes no return."""
    valid = [v for v in scan if isfinite(v) and .4 <= v <= 5.8]
    if len(scan) != 5 or len(valid) < 3:
        raise RuntimeError("No traversable sand face in range")
    return median(valid)


def estimate_kg(mean_force, tare=46780., scale=66.8):
    """Sum of both lift forces at rest, at lift 0.070 m and curl 0.095 m."""
    if not all(map(isfinite, (mean_force, tare, scale))) or scale <= 0:
        raise RuntimeError("Invalid load calibration or measurement")
    return max(0., (mean_force - tare) / scale)


class SandSensor:
    def __init__(self):
        self.force = self.slip = 0.

    def update(self, m):
        if not all(map(isfinite, (m.speed, m.wheel_speed, m.gamma, m.lift, m.curl,
                                  m.split, m.left_n, m.right_n, m.curl_n,
                                  m.lip_height, m.heel_height, m.reach, m.x, m.y, m.yaw))):
            raise RuntimeError("Non-finite measurement")
        self.force += .11 * (m.left_n + m.right_n - self.force)
        slip = max(0., min(1., 1. - m.speed / m.wheel_speed)) if m.wheel_speed > .1 else 0.
        self.slip += .1 * (slip - self.slip)
        return self.force, self.slip
