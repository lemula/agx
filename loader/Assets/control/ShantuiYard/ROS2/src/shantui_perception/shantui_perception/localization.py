"""Planar rear-axle localization from wheel/gyro prediction and wall returns.

The level scan starts on vehicle forward and samples anticlockwise. The map
contains surveyed inner wall faces only. The initial pose prior resolves the 180
degree symmetry of the rectangle; this is local acquisition, not global SLAM.
"""
from math import cos, hypot, isfinite, pi, sin

import numpy as np


class Localization:
    def __init__(self, bounds=(-21., 57., -32., 16.), prior=(0., -5.5, pi/2)):
        self.bounds = bounds
        self.x, self.y, self.yaw = prior
        self._angles = np.arange(720) * (2*pi/720)
        self._tick = self._scan_tick = None
        self._distance = self._slip = self.speed = 0.
        self.rmse, self.inliers = float('inf'), 0

    def _match(self, ranges):
        r = np.asarray(ranges, dtype=float)
        if r.shape != self._angles.shape:
            raise RuntimeError('Invalid localization scan dimensions')
        valid = np.isfinite(r) & (r > .25) & (r <= 90.)
        r, angle = r[valid], self._angles[valid]
        xmin, xmax, ymin, ymax = self.bounds
        x, y, yaw = self.x, self.y, self.yaw
        acquiring = self._scan_tick is None
        # Reduce robust scale as alignment improves. The final pass computes
        # quality at the returned pose, independent of rejected interior hits.
        widths = ((1.2, .35, .09) if acquiring else (.065,)) + (.025, .012, .012, .012)
        for i, width in enumerate(widths):
            dx, dy = r * np.cos(angle + yaw), r * np.sin(angle + yaw)
            px, py = x + dx, y + dy
            ex = px - np.where(px < (xmin+xmax)/2, xmin, xmax)
            ey = py - np.where(py < (ymin+ymax)/2, ymin, ymax)
            vertical = np.abs(ex) < np.abs(ey)
            residual = np.where(vertical, ex, ey)
            keep = np.abs(residual) < 3*width
            normal, error = vertical[keep], residual[keep]
            if min(normal.sum(), (~normal).sum()) < 40 or len(error) < 150:
                raise RuntimeError('Too few lidar returns on perpendicular walls')
            # Jacobian of signed point-to-line distance wrt x, y, yaw.
            turn = np.where(vertical, -dy, dx)[keep]
            jacobian = np.column_stack((normal, ~normal, turn))
            weight = (1 + (error / width)**2)**-.5
            delta, _, rank, singular = np.linalg.lstsq(
                jacobian * weight[:, None], -error * weight, rcond=None)
            if rank != 3 or singular[0] > 250*singular[-1]:
                raise RuntimeError('Poor wall geometry for localization')
            if i < len(widths)-1:
                x += delta[0]
                y += delta[1]
                yaw += delta[2]

        self.rmse = float(np.sqrt(np.mean(error**2)))
        self.inliers = len(error)
        max_distance, max_angle = (.85, .10) if acquiring else (.20, .035)
        if (self.rmse > .016 or hypot(x-self.x, y-self.y) > max_distance or
                abs(yaw-self.yaw) > max_angle or not (xmin < x < xmax and ymin < y < ymax)):
            raise RuntimeError('Wall registration residual or pose correction too large')
        return float(x), float(y), float(yaw)

    def update(self, tick, wheel_speed, yaw_rate, ranges):
        """100 Hz odometry, 10 Hz scan. Invalid or missing localization stops motion."""
        if not (isfinite(wheel_speed) and isfinite(yaw_rate) and
                abs(wheel_speed) < 10. and abs(yaw_rate) < 3.):
            raise RuntimeError('Invalid odometry')
        if self._tick is not None:
            if tick != self._tick + 1:
                raise RuntimeError('Odometry sequence gap')
            self._distance += wheel_speed * .01
            mid = self.yaw + .005*yaw_rate
            distance = self._corrected(wheel_speed) * .01
            self.x += distance*cos(mid)
            self.y += distance*sin(mid)
            self.yaw += .01*yaw_rate
        if self._scan_tick is not None and tick - self._scan_tick > 15:
            raise RuntimeError('Localization scan expired')
        if ranges is not None:
            self.x, self.y, self.yaw = self._match(ranges)
            if self._scan_tick is not None:
                x, y, yaw = self._anchor
                mid = .5*(yaw+self.yaw)
                advance = (self.x-x)*cos(mid) + (self.y-y)*sin(mid)
                self._slip = (self._distance-advance) / (.01*(tick-self._scan_tick))
            self._anchor = self.x, self.y, self.yaw
            self._distance = 0.
            self._scan_tick = tick
        if self._scan_tick is None:
            raise RuntimeError('Initial lidar scan required')
        self.speed = self._corrected(wheel_speed)
        self._tick = tick
        return self.x, self.y, self.yaw

    def _corrected(self, wheel_speed):
        # Correct sustained wheel spin from the last scan pair. Do not create
        # motion at rest or reverse direction when a cut ends abruptly.
        if abs(self._slip) < .025 or self._slip * wheel_speed <= 0.:
            return wheel_speed
        return wheel_speed - max(-abs(wheel_speed), min(self._slip, abs(wheel_speed)))
