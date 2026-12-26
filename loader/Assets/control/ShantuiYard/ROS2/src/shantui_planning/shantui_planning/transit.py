"""Empty travel in the surveyed aisle. Positions refer to the rear axle.

Shoot continuous-steering bends between a lattice of intermediate headings.
For each heading and travel direction the entire bend, including both steering
ramps, is fixed. Two straight runs can then be solved analytically to close
the pose constraint. Gears only change with a straight articulation joint.
"""
from dataclasses import replace
from functools import lru_cache
from itertools import product
from math import atan2, cos, hypot, isfinite, pi, sin

import numpy as np

from . import ACCEL, APPROACH_BRAKE, BRAKE, CRUISE, Leg

PARK = (-10., -12.8, 0.)
# West wall including columns, hopper fronts, terrain edge, reserved bay mouths.
WEST, EAST, SOUTH, NORTH = -20.45, 12.78, -25.6, 0.
LF, LR = 1.17, 1.48
PEAK, RAMP = .34, 2.1
SLOPE = PEAK/RAMP


def _wrap(angle):
    return atan2(sin(angle), cos(angle))


def _unit(yaw):
    return complex(cos(yaw), sin(yaw))


def _cross(a, b):
    return a.real*b.imag - a.imag*b.real


def _inside(p, heading):
    # With zero articulation, the convex hull is a single rectangle.
    # Straight runs need this check only at their ends in a convex aisle.
    x, y = p.real, p.imag
    c, s = heading.real, heading.imag
    for d in (-2.10, 5.24):
        a, b = x+d*c, y+d*s
        if not (WEST+.30+1.48*abs(s) <= a <= EAST-.30-1.48*abs(s)
                and SOUTH+.30+1.48*abs(c) <= b <= NORTH-.30-1.48*abs(c)):
            return False
    return True


def _clear(poses):
    """Check both rotated rectangles, including outer corners and lip."""
    x, y, yaw, gamma = poses.T
    c, s = np.cos(yaw), np.sin(yaw)
    hx, hy = x+LR*c, y+LR*s
    fc, fs = np.cos(yaw+gamma), np.sin(yaw+gamma)
    for ox, oy, u, v, limits in ((x, y, c, s, (-2.10, 1.76)), (hx, hy, fc, fs, (-.28, 3.76))):
        for d in limits:
            a, b = ox+d*u, oy+d*v
            if (np.min(a-1.48*abs(v)) < WEST+.30 or np.max(a+1.48*abs(v)) > EAST-.30
                    or np.min(b-1.48*abs(u)) < SOUTH+.30 or np.max(b+1.48*abs(u)) > NORTH-.30):
                return False
    return True


@lru_cache(maxsize=512)
def _arc(angle, gear, lock=PEAK, slope=SLOPE):
    """Symmetric hinge trapezoid or triangle, integrated in the start frame."""
    # Integral of sin(g)/(Lf+Lr cos(g)) under a constant steering slope.
    size = abs(angle)
    limit = 2*np.log((LF+LR)/(LF+LR*cos(lock))) / (LR*slope)
    peak = lock if size >= limit else np.arccos(
        ((LF+LR)*np.exp(-.5*size*LR*slope)-LF)/LR)
    arc = max(0., size-limit)*(LF+LR*cos(lock))/sin(lock)
    length = 2*peak/slope + arc
    s = np.linspace(0., length, int(np.ceil(length/.01))+1)
    g = gear*np.sign(angle)*np.minimum(peak, slope*np.minimum(s, length-s))
    mid = .5*(g[1:]+g[:-1])
    ds = gear*np.diff(s)
    dyaw = (ds*np.sin(mid)-LF*np.diff(g))/(LF+LR*np.cos(mid))
    # Distribute the small midpoint integration error over the ramp.
    yaw = np.r_[0., dyaw.cumsum()]
    yaw += (angle-yaw[-1])*(s/length)
    a = .5*(yaw[1:]+yaw[:-1])
    pos = np.r_[0j, np.cumsum(ds*(np.cos(a)+1j*np.sin(a)))]
    return pos, yaw, g, length


def _leg(parts, forward):
    states = np.concatenate([part[:-1] for part in parts] + [parts[-1][-1:]])
    s = np.r_[0., np.linalg.norm(np.diff(states[:, :2], axis=0), axis=1).cumsum()]
    return Leg(s, states, forward)


def _can_brake(leg):
    """Propagate the same longitudinal buffer as the lidar stopping guard."""
    x, y, yaw, gamma = leg.states.T
    brake = APPROACH_BRAKE if leg.forward else BRAKE
    v = np.minimum(CRUISE, np.sqrt(2*np.minimum(ACCEL*leg.s, brake*(leg.s[-1]-leg.s))))
    stop = .20*v + v*v/1.8
    width = 1.48 + np.minimum(.65, abs(np.sin(gamma))*(.65+stop))
    if leg.forward:
        x = x + LR*np.cos(yaw)
        y = y + LR*np.sin(yaw)
        yaw = yaw + gamma
        reach = 3.76+.24+stop
    else:
        reach = -2.10-.24-stop
    c, s = np.cos(yaw), np.sin(yaw)
    x = x + reach*c
    y = y + reach*s
    return (np.min(x-width*abs(s)) >= WEST and np.max(x+width*abs(s)) <= EAST
            and np.min(y-width*abs(c)) >= SOUTH and np.max(y+width*abs(c)) <= NORTH)


def _sample(origin, yaw, parts):
    legs, run = [], []
    last = None
    for signed, bend in parts:
        if abs(signed) < 1e-8:
            continue
        forward = signed > 0
        if last is not None and last != forward:
            legs.append(_leg(run, last))
            run = []
        last = forward
        if bend:
            p, a, g, _ = bend
            points = origin + p*_unit(yaw)
            states = np.column_stack((points.real, points.imag, yaw+a, g))
            if not _clear(states):
                return None
            yaw += a[-1]
        else:
            points = origin + np.linspace(0., signed, int(np.ceil(abs(signed)/.01))+1)*_unit(yaw)
            states = np.column_stack((points.real, points.imag, np.full(len(points), yaw),
                                      np.zeros(len(points))))
        run.append(states)
        origin = points[-1]
    if run:
        legs.append(_leg(run, last))
    return tuple(legs) if all(map(_can_brake, legs)) else None


def _candidates(origin, yaw, dest, target, *, tight=False):
    u, w = _unit(yaw), _unit(target)
    delta = dest-origin
    if abs(_wrap(yaw-target)) < 1e-9 and abs(_cross(u, delta)) < 1e-8:
        signed = (u.conjugate()*delta).real
        yield abs(signed), ((signed, None),)
        return

    # A direct quarter turn can fit without a reversing cusp if the
    # steering ramp is shortened slightly. Keep the command rate below
    # .24 rad/s at 1.32 m/s and leave .03 rad of feedback authority.
    angle = _wrap(target-yaw)
    if abs(sin(angle)) > .04:
        for gear in (-1, 1):
            for lock, slope in ((PEAK, SLOPE), (.36, .18)):
                a = _arc(angle, gear, lock, slope)
                rem = delta - a[0][-1]*u
                x, z = _cross(rem, w)/sin(angle), _cross(u, rem)/sin(angle)
                if (gear*x < 0 or gear*z < 0 or not _inside(origin+x*u, u)
                        or not _inside(dest-z*w, w)):
                    continue
                cost = abs(x)+a[3]+abs(z)+max(0.,1.8-abs(z))+(lock-PEAK)*30
                yield cost, ((x, None), (gear*a[3], a), (z, None))

    # S-C-S-C-S paths: sweep the heading between bends. Fix one run and
    # solve for the other two, allowing both reverse and forward travel.
    lock, slope = (.36, .18) if tight else (PEAK, SLOPE)
    angles = [k*pi/60 for k in range(-59, 60) if k]
    if abs(angle) < .08:
        # Small pose noise at a parallel dock should not force a gear
        # change or full-lock turn just to enter the coarse lattice.
        angles.extend(k*.002 for k in range(-24, 25) if k)
    for alpha in angles:
        beta = _wrap(target-yaw-alpha)
        if abs(beta) < .0001 or abs(alpha)+abs(beta) > 1.45*pi:
            continue
        v = _unit(yaw+alpha)
        for first, second in product((-1, 1), repeat=2):
            a, b = _arc(alpha, first, lock, slope), _arc(beta, second, lock, slope)
            p, q = a[0][-1]*u, b[0][-1]*v
            rem = delta-p-q
            for i, j, k0 in ((0, 1, 2), (1, 2, 0), (0, 2, 1)):
                directions = (u, v, w)
                base, end = directions[i], directions[j]
                det = _cross(base, end)
                if abs(det) < .0001:
                    continue
                for fixed in (0., 1.8, 4., 7., -2., -5.):
                    runs = [0.]*3
                    r = rem-fixed*directions[k0]
                    runs[k0], runs[i], runs[j] = fixed, _cross(r, end)/det, _cross(base, r)/det
                    x, y, z = runs
                    length = abs(x)+abs(y)+abs(z)+a[3]+b[3]
                    if length > 60. or (0. < abs(x) < .75 and x*first < 0) or (0. < abs(z) < .75 and z*second < 0):
                        continue
                    if abs(y) < .75 and y*first < 0 and y*second < 0:
                        continue
                    start1, end2 = origin+x*u, dest-z*w
                    if not (_inside(start1, u) and _inside(end2, w)
                            and _inside(start1+p, v) and _inside(end2-q, v)):
                        continue
                    changes = sum((x*first < 0, z*second < 0, first != second,
                                   2*(first == second and first*y < 0)))
                    cost = length+4*changes+max(0.,1.8-z*second)+.5*(abs(alpha)+abs(beta))
                    yield cost, ((x, None), (first*a[3], a), (y, None), (second*b[3], b), (z, None))


def _connect(origin, yaw, dest, target, *, tight=False):
    candidates = sorted(_candidates(origin, yaw, dest, target, tight=tight), key=lambda item:item[0])
    for _, parts in candidates:
        legs = _sample(origin, yaw, parts)
        if legs:
            return legs
    return None


def _shunt(origin, yaw, gear, turn):
    """One low-speed bend, starting and ending with a straight joint."""
    low, high = 0., .24
    best = None
    # Search for turning room without relaxing the full-speed braking check.
    for _ in range(11):
        angle = (low+high)/2
        bend = _arc(turn*angle, gear, .36, .18)
        route = _sample(origin, yaw, [(gear*bend[3], bend)])
        if route:
            low, best = angle, route[0]
        else:
            high = angle
    if best is None or best.s[-1] < 1.:
        return None
    return replace(best, speed_limit=.65)


def _leave_corner(origin, yaw, dest, target):
    """Open the departure angle with at most three forward/reverse pairs."""
    for gear, turn in product((1, -1), (-1, 1)):
        p, heading = origin, yaw
        steps = []
        for i in range(6):
            leg = _shunt(p, heading, gear if i%2 == 0 else -gear, turn)
            if leg is None:
                break
            steps.append(leg)
            x, y, heading, _ = leg.states[-1]
            p = complex(x, y)
            if i%2:
                exit_route = _connect(p, heading, dest, target, tight=True)
                if (exit_route and exit_route[0].forward != leg.forward
                        and all(part.s[-1] >= 1. for part in exit_route)):
                    return tuple(steps) + exit_route
    return None


def transit(start, goal):
    """Connect two straight, stationary axle poses (x, z, yaw), in m and rad.

    Returned legs share a stopped pose at each handoff. Yaw remains
    continuous along the route, so the terminal angle may differ from the
    requested angle by an integer multiple of 2*pi. An empty tuple means
    that the goal is already reached. An infeasible search raises ValueError.
    """
    if len(start) != 3 or len(goal) != 3 or not all(map(isfinite, (*start, *goal))):
        raise ValueError('Invalid transit pose')
    x, y, yaw = map(float, start)
    gx, gy, target = map(float, goal)
    origin, dest = complex(x, y), complex(gx, gy)
    if not _inside(origin, _unit(yaw)) or not _inside(dest, _unit(target)):
        raise ValueError('Vehicle footprint outside the transit aisle')
    if hypot(gx-x, gy-y) < .04 and abs(_wrap(target-yaw)) < .01:
        return ()
    direct = _connect(origin, yaw, dest, target)
    if direct:
        return direct
    # A wall-facing or opposing start can need more than two bends.
    # Split at a clear aisle standstill and solve each half independently.
    for x, y, heading in (PARK, (-3., -16., pi/2), (-5., -14., pi)):
        middle = complex(x, y)
        if min(abs(middle-origin),abs(middle-dest)) < .5:
            continue
        first = _connect(origin, yaw, middle, heading)
        if first:
            second = _connect(middle, first[-1].states[-1, 2], dest, target)
            if second:
                return first+second
    escape = _leave_corner(origin, yaw, dest, target)
    if escape:
        return escape
    raise ValueError('No feasible smooth transit between these poses')
