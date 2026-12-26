"""Two-bay V cycles. Horizontal map axes (x,z), yaw CCW from +x."""
from dataclasses import dataclass
from math import pi, sqrt
import numpy as np


# SI. Prediction and reference generation share the braking envelope.
CRUISE, ACCEL, BRAKE, APPROACH_BRAKE = 1.32, .85, .78, .52
GATE_RUN = .70  # final straight-line speed zone before a rolling handoff


def braking_speed(left, approach, through=0.):
    if not approach:
        return sqrt(2*BRAKE*left)
    if through:
        return sqrt(through**2 + 2*APPROACH_BRAKE*max(0., left-GATE_RUN))
    # Keep a creeping reference to recover a small rollback at the staging line.
    return min(sqrt(2*APPROACH_BRAKE*left), max(.095, 1.8*left))


@dataclass(frozen=True)
class Leg:
    """Rear-axle arc length in travel order, and [x,z,yaw,gamma] samples."""
    s: np.ndarray
    states: np.ndarray
    forward: bool
    speed_limit: float = CRUISE

    def __post_init__(self):
        if not 0. < self.speed_limit <= CRUISE:
            raise ValueError('Invalid leg speed limit')

    def at(self, distance):
        return np.stack([np.interp(distance, self.s, col)
                         for col in self.states.T], axis=-1)


def _bend(start, angle, direction, peak=.35):
    """Integrate dpsi = ds sin(g)/D - Lf dg/D with linear hinge transitions."""
    lf, lr = 1.17, 1.48
    ramp = 2.1

    def k(g):
        return np.sin(g) / (lf + lr * np.cos(g))

    # The signed steering-rate term integrates to zero over a full bend.
    r = np.linspace(0., peak, 201)
    turn = ramp * k((r[1:] + r[:-1]) * .5).mean()
    length = 2*ramp + (angle - 2*turn) / k(peak)
    s = np.linspace(0., length, int(np.ceil(length/.01))+1)
    g = -direction*peak*np.minimum(1., np.minimum(s, length-s)/ramp)
    mid = .5 * (g[:-1] + g[1:])
    ds = direction*np.diff(s)
    dyaw = ds*k(mid) - lf*np.diff(g)/(lf+lr*np.cos(mid))
    yaw = start[2] + np.r_[0., dyaw.cumsum()]
    heading = .5*(yaw[:-1]+yaw[1:])
    x = start[0] + np.r_[0., (ds*np.cos(heading)).cumsum()]
    z = start[1] + np.r_[0., (ds*np.sin(heading)).cumsum()]
    return np.column_stack((x, z, yaw, g))


def _leg(start, samples, end, forward):
    def between(a, b):
        n = int(np.ceil(np.linalg.norm(a[:2]-b[:2])/.01))
        return np.linspace(a, b, n+1)

    poses = np.vstack((between(start, samples[0])[:-1], samples,
                       between(samples[-1], end)[1:]))
    s = np.r_[0., np.linalg.norm(np.diff(poses[:, :2], axis=0), axis=1).cumsum()]
    return Leg(s, poses, forward)


def plan(outbound=True, entry_z=-4.1, lane_x=.05, *, dock_y=-7.8, split=None, peak=.35):
    """Connect an absolute cut lane and a surveyed hopper, stopping at the cusp.

    Outbound starts at the weighed position. On return, use the hopper just
    served and the next cut's lane, which may belong to a different bay.
    """
    if not np.isfinite(entry_z) or not -6.8 <= entry_z <= -2.0:
        raise ValueError("Departure outside reserved cut lane")
    rock = -14.9 <= lane_x <= -9.7
    if not rock and not -2.6 <= lane_x <= 2.60:
        raise ValueError("Cut outside tested bay corridor")
    if dock_y not in (-7.8, -12.8):
        raise ValueError("Unknown hopper approach")
    start = np.array([lane_x, entry_z if outbound else -5.58, pi/2, 0.])
    dock = np.array([7., dock_y, 0., 0.])
    if split is None:
        # S01 has ample eastbound runway but limited space behind the west cut.
        split = .46 if rock else .58 + .05 * (lane_x-.05)
        if not rock and dock_y == -12.8:
            # H04 is farther south. Use that space to straighten before docking.
            split += .09
    if not .29 <= split <= 1.28 or not .26 <= peak <= .35:
        raise ValueError('Infeasible turn profile')
    reverse = _bend(start, split, -1, peak)
    forward = _bend(reverse[-1], pi/2-split, 1, peak)
    # Slide the cusp along the entry lane; leave a straight segment before lifting.
    dz = dock[1]-forward[-1, 1]
    if dz >= 0. or dock[0]-forward[-1, 0] < .60:
        raise ValueError("Insufficient straight section")
    reverse[:, 1] += dz
    forward[:, 1] += dz
    cusp = reverse[-1]
    # Reserve 3.5 m from the rear axle to the west wall (x=-21) and
    # south edge of the terrain (z=-25.6), including the 2.57 m rear
    # corner radius. Wide detour candidates can otherwise leave the yard.
    if (min(reverse[:, 0].min(), forward[:, 0].min()) < -17.5 or
            min(reverse[:, 1].min(), forward[:, 1].min()) < -22.1):
        raise ValueError("Turn outside transfer aisle")
    if outbound:
        return _leg(start, reverse, cusp, False), _leg(cusp, forward, dock, True)
    return _leg(dock, forward[::-1], cusp, False), _leg(cusp, reverse[::-1], start, True)


def lane(remaining, limit, taper, minimum):
    """Replan 10 signed speed samples every solve for a short, straight motion."""
    if not np.isfinite([remaining, limit, taper, minimum]).all() or not (
            0 <= minimum <= limit <= 2 and taper > 0):
        raise ValueError("Invalid lane limits")
    distance = abs(remaining)
    speeds = np.zeros(10)
    for i in range(len(speeds)):
        if distance <= 0:
            break
        speeds[i] = min(limit, max(minimum, distance*taper))
        distance -= speeds[i]*.2
    return speeds if remaining >= 0 else -speeds
