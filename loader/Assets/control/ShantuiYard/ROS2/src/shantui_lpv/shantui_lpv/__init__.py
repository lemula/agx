"""100 Hz feedback, 5 Hz LPV-MPC cruise and 20 Hz precision approach."""
from collections import deque
from math import atan2, cos, sin
import numpy as np
from shantui_planning import ACCEL, CRUISE, braking_speed, lane

CONTROL_DT = .01

try:
    from .model import DT, N, Vehicle
    from .tracking import LinearMPC
except ModuleNotFoundError as exc:
    # Direct source-tree tests may set PYTHONPATH to LPV_MPC/Python.
    if exc.name != __name__ + '.model':
        raise
    from model import DT, N, Vehicle
    from tracking import LinearMPC


class Standstill:
    """Independent pose check for the 100 Hz feedback stream."""
    def __init__(self, samples=26):
        self.samples = deque(maxlen=samples)

    def reset(self):
        self.samples.clear()

    def update(self, pose, speed):
        if abs(speed) >= .025:
            self.reset()
            return False
        self.samples.append(tuple(pose[:3]))
        if len(self.samples) < self.samples.maxlen:
            return False
        samples = np.asarray(self.samples, dtype=float)
        # A stationary axle facing -X can measure both +pi and -pi.
        samples[:, 2] = np.unwrap(samples[:, 2])
        span = np.ptp(samples, axis=0)
        return bool(np.hypot(*span[:2]) < .005 and span[2] < .002)


class Tracker:
    def __init__(self):
        self.turn = LinearMPC(Vehicle(1.17, 1.48, 1.46, 1.46, .28, .39, -.39))
        self.approach = LinearMPC(self.turn.car, yaw_weight=3.)
        # Unwind the hinge while still rolling. Leave feedback margin inside
        # the 10 mrad entry tolerance, even after a lateral disturbance.
        self.gate = LinearMPC(Vehicle(1.17, 1.48, 1.46, 1.46, .28, .005, -.005),
                              yaw_weight=3.)
        self.line = LinearMPC(Vehicle(1.17, 1.48, 2., 2., .08, .025, -.025))
        self.docking = LinearMPC(Vehicle(1.17, 1.48, .49, .49, .08, .040, -.040),
                                 yaw_weight=4.)
        self.solves = 0
        self.error = 0.
        self.reference = np.zeros(4)
        self._hold = 0
        self._leg = None
        # Smooth each MPC update before it reaches the 100 Hz vehicle command.
        self.applied_v = 0.
        self.applied_rate = 0.
        self.max_accel = 1.80
        self.max_rate_accel = 1.40

    def _slew(self, speed, rate):
        speed = float(np.clip(speed, -2., 2.))
        rate = float(np.clip(rate, -.30, .30))
        self.applied_v += float(np.clip(speed-self.applied_v,
                                        -self.max_accel*CONTROL_DT,
                                        self.max_accel*CONTROL_DT))
        self.applied_rate += float(np.clip(rate-self.applied_rate,
                                           -self.max_rate_accel*CONTROL_DT,
                                           self.max_rate_accel*CONTROL_DT))
        return self.applied_v, self.applied_rate

    def hold(self):
        """Decay the internal command while a local planner yields."""
        return self._slew(0., 0.)

    def reset_command(self):
        """Reset a stopped route hand-off without affecting solver state."""
        self.applied_v = self.applied_rate = 0.

    def _solve(self, solver, actual, segment, period=20):
        v, w = solver.solve(actual, segment, 0)
        if not np.isfinite([v, w]).all():
            raise RuntimeError("Invalid LPV result")
        self._cmd = float(v), float(w)
        self._hold = period
        self.solves += 1

    def straight(self, remaining, limit, taper, minimum, offset, yaw_error, gamma, new_leg=False,
                 *, precision=False):
        """Along-lane speed and steering rate. Offset is positive to the left."""
        if not np.isfinite([remaining, offset, yaw_error, gamma]).all():
            raise ValueError("Invalid lane state")
        if new_leg or not self._hold or self._leg is not None:
            self._leg = None
            speeds = lane(remaining, limit, taper, minimum)
            x = np.zeros((N+1, 4))
            x[1:, 0] = DT * speeds.cumsum()
            u = np.column_stack((speeds, np.zeros(N)))
            self._solve(self.docking if precision else self.line,
                        np.array([0., offset, yaw_error, gamma]),
                        (x, u, remaining >= 0), 5 if precision else 20)
        self._hold -= 1
        self.error = float(offset)
        cap = min(limit, max(minimum, abs(remaining)*taper))
        v, rate = self._cmd
        desired = max(-cap, min(v, cap)) if v*remaining > 0 else 0.
        if new_leg:
            self.applied_v = self.applied_rate = 0.
        return self._slew(desired, rate)

    def start(self, leg):
        self._leg = leg
        self._index = 0
        self._hold = self._ticks = 0
        self._rest = Standstill()
        self._stopping = False
        self._recover_yaw = False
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

    def _window(self, s, speed, through=0.):
        leg = self._leg
        length = leg.s[-1]
        steps = [s]
        v = abs(speed)
        for _ in range(N):
            left = max(0., length-steps[-1])
            bound = braking_speed(left, leg.forward, through)
            if not through:
                bound = min(bound, left/DT)
            v = min(leg.speed_limit, v+ACCEL*DT, bound)
            steps.append(steps[-1]+v*DT)
        x = leg.at(steps)
        if through:
            # Continue the reference straight through the station gate. Merely
            # removing the stop flag still makes MPC brake at a clamped endpoint.
            yaw = leg.states[-1, 2]
            extra = np.maximum(0., np.asarray(steps)-length)
            x[:, :2] += extra[:, None] * np.array([cos(yaw), sin(yaw)])
        u = np.column_stack((np.diff(steps)*(1 if leg.forward else -1),
                             np.diff(x[:, 3]))) / DT
        return x, u, leg.forward

    def step(self, pose, speed, *, through=0.):
        """Return speed, hinge rate and leg completion. Only forward gates may roll."""
        actual = np.asarray(pose, dtype=float)
        if actual.shape != (4,) or not np.isfinite(actual).all() or not np.isfinite(speed):
            raise ValueError("Invalid rear axle state")
        if self._leg is None:
            raise RuntimeError("No active travel leg")
        if not 0. <= through <= CRUISE or (through and not self._leg.forward):
            raise ValueError("Invalid handoff speed")
        self._ticks += 1
        timeout = max(2200, int((self._leg.s[-1] / CRUISE + 5.) / CONTROL_DT))
        if self._ticks > timeout or abs(actual[3]) > .414:
            raise RuntimeError("Travel timeout or excessive articulation")
        s = self._project(actual)
        left = self._leg.s[-1]-s
        # After a sideways slide, avoid holding full lock to correct the
        # remaining offset at the cost of missing the reversing cusp heading.
        if not self._leg.forward and left <= 2.4 and abs(self.error) > .10:
            self._recover_yaw = True
        precision = (self._leg.forward or self._recover_yaw) and left <= 2.4
        if not self._hold or (precision and self._hold > 5):
            solver = self.approach if precision else self.turn
            if (through and left <= .55 and abs(self.reference[3]) < .001
                    and abs(actual[3]) <= self.gate.car.rate*DT):
                solver = self.gate
            # With a large lateral offset, predicting from a declining command
            # shortens the horizon until steering alone appears optimal. Keep
            # the bend visible without imposing a lower bound on actual speed.
            preview_v = self.applied_v
            if through and left > 2.4 and abs(self.error) > .10:
                preview_v = max(.80, preview_v)
            self._solve(solver, actual, self._window(s, preview_v, through),
                        5 if precision else 20)
        self._hold -= 1
        v, rate = self._cmd
        if precision and self._leg.forward:
            v = min(v, braking_speed(left, True, through))
        # Don't alternate between re-steering and centering on adjacent samples.
        # Resume only on real rollback, never on a single 1 cm projection step.
        self._stopping = not through and left < (.045 if self._stopping else .025)
        done = bool(through and left < .025)
        if self._stopping:
            v = 0.
            rate = max(-.20, min(.20, -5.*actual[3]))
            if abs(actual[3]) < .009:
                done = self._rest.update(actual, speed)
            else:
                self._rest.reset()
        else:
            self._rest.reset()
        if done:
            end = self._leg.states[-1]
            yaw = actual[2]-end[2]
            if np.linalg.norm(actual[:2]-end[:2]) > .14 or abs(atan2(sin(yaw),cos(yaw))) > .06:
                raise RuntimeError("Travel endpoint error")
            if not through:
                self.reset_command()
                return 0., 0., True
        # A confined manoeuvre limits feedback as well as the horizon.
        if self._leg.speed_limit < CRUISE:
            v = max(-self._leg.speed_limit, min(self._leg.speed_limit, v))
        v, rate = self._slew(v, rate)
        return v, rate, done
