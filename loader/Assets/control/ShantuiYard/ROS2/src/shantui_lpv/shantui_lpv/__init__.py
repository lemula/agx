"""Stateful LPV-MPC adapter. Call once per 10 ms feedback frame, solve at 5 Hz."""
from math import atan2, cos, sin, sqrt
import numpy as np
from shantui_planning import lane

try:
    from .model import DT, N, Vehicle
    from .tracking import LinearMPC
except ModuleNotFoundError as exc:
    # Direct source-tree tests may set PYTHONPATH to LPV_MPC/Python.
    if exc.name != __name__ + '.model':
        raise
    from model import DT, N, Vehicle
    from tracking import LinearMPC


class Tracker:
    def __init__(self):
        self.turn = LinearMPC(Vehicle(1.17, 1.48, 1.46, 1.46, .28, .39, -.39))
        self.line = LinearMPC(Vehicle(1.17, 1.48, 2., 2., .08, .025, -.025))
        self.solves = 0
        self.error = 0.
        self.reference = np.zeros(4)
        self._hold = 0
        self._leg = None

    def _solve(self, solver, actual, segment):
        v, w = solver.solve(actual, segment, 0)
        if not np.isfinite([v, w]).all():
            raise RuntimeError("Invalid LPV result")
        self._cmd = float(v), float(w)
        self._hold = 20
        self.solves += 1

    def straight(self, remaining, limit, taper, minimum, offset, yaw_error, gamma, new_leg=False):
        """Along-lane speed and steering rate. Offset is positive to the left."""
        if not np.isfinite([remaining, offset, yaw_error, gamma]).all():
            raise ValueError("Invalid lane state")
        if new_leg or not self._hold or self._leg is not None:
            self._leg = None
            speeds = lane(remaining, limit, taper, minimum)
            x = np.zeros((N+1, 4))
            x[1:, 0] = DT * speeds.cumsum()
            u = np.column_stack((speeds, np.zeros(N)))
            self._solve(self.line, np.array([0., offset, yaw_error, gamma]),
                        (x, u, remaining >= 0))
        self._hold -= 1
        self.error = float(offset)
        cap = min(limit, max(minimum, abs(remaining)*taper))
        v, rate = self._cmd
        return (max(-cap, min(v, cap)) if v*remaining > 0 else 0.), rate

    def start(self, leg):
        self._leg = leg
        self._index = 0
        self._hold = self._dwell = self._ticks = 0
        self.reference = leg.states[0]

    def _project(self, actual):
        leg = self._leg
        # Restrict jumps between 100 Hz frames, even near the reversing cusp.
        lo = max(0, self._index-2)
        hi = self._index + (80 if self._ticks == 1 else 10)
        delta = leg.states[lo:hi, :2] - actual[:2]
        self._index = lo + int((delta[:, 0]**2 + delta[:, 1]**2).argmin())
        self.reference = leg.states[self._index]
        dx, dz, heading, _ = self.reference
        dx, dz = actual[0]-dx, actual[1]-dz
        self.error = float(dz*cos(heading)-dx*sin(heading))
        if dx*dx+dz*dz > .55**2 or abs(self.error) > .4:
            raise RuntimeError("V-cycle path deviation")
        return leg.s[self._index]

    def _window(self, s, speed):
        leg = self._leg
        length = leg.s[-1]
        steps = [s]
        v = abs(speed)
        for _ in range(N):
            left = max(0., length-steps[-1])
            v = min(1.32, v+.85*DT, sqrt(2*.78*left), left/DT)
            steps.append(steps[-1]+v*DT)
        x = leg.at(steps)
        u = np.column_stack((np.diff(steps)*(1 if leg.forward else -1),
                             np.diff(x[:, 3]))) / DT
        return x, u, leg.forward

    def step(self, pose, speed):
        """Return signed speed, hinge rate and stopped flag for the active leg."""
        actual = np.asarray(pose, dtype=float)
        if actual.shape != (4,) or not np.isfinite(actual).all() or not np.isfinite(speed):
            raise ValueError("Invalid rear axle state")
        if self._leg is None:
            raise RuntimeError("No active travel leg")
        self._ticks += 1
        if self._ticks > 2200 or abs(actual[3]) > .414:
            raise RuntimeError("Travel timeout or excessive articulation")
        s = self._project(actual)
        left = self._leg.s[-1]-s
        if not self._hold:
            self._solve(self.turn, actual, self._window(s, speed))
        self._hold -= 1
        v, rate = self._cmd
        if left < .025:
            v = 0.
            rate = max(-.20, min(.20, -5.*actual[3]))
            stable = abs(speed) < .025 and abs(actual[3]) < .009
            self._dwell = self._dwell + 1 if stable else 0
        else:
            self._dwell = 0
        done = self._dwell >= 20
        if done:
            end = self._leg.states[-1]
            yaw = actual[2]-end[2]
            if np.linalg.norm(actual[:2]-end[:2]) > .14 or abs(atan2(sin(yaw),cos(yaw))) > .06:
                raise RuntimeError("Travel endpoint error")
            return 0., 0., True
        return v, rate, False
