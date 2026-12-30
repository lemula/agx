"""Stop-to-stop curriculum. Only the isolated V3 batch editor may install it."""
from dataclasses import dataclass
from math import cos, hypot, remainder, sin, tau

import numpy as np

from .v3_short import BUDGET, SCALE, vector


@dataclass(frozen=True)
class Course:
    # Each pair is signed arc length in m and peak reference hinge in rad.
    legs: tuple = ()
    limit: float = .65
    offset_mm: tuple = (0., 0.)
    circuit: bool = False

    @property
    def loaded(self):
        return not self.legs


def courses():
    result = {'haul': Course(), 'circuit': Course(circuit=True)}
    for group, lengths in [('a', (.68, 1.35, 2.10)),
                           ('s', (.92, 1.63, 2.22)), ('d', (.85, 1.50, 2.45)),
                           ('f', (1.07, 1.82, 2.73))]:
        for i, length in enumerate(lengths):
            for j, q in enumerate((1, -1)):
                result[f'{group}{2*i+j+1}'] = Course(((q*length, 0.),))
    # Training, development and evaluation paths are disjoint. Use both
    # curvature signs, two travel directions and different initial strokes.
    for g, base, peak, cap in [('t', 5., .19, .92), ('c', 5.5, .23, 1.),
                               ('h', 6.1, .27, 1.10)]:
        for j, (q, turn) in enumerate(((1, 1), (-1, -1), (1, -1), (-1, 1)), 1):
            result[f'{g}{j}'] = Course(((q*base, peak*turn),), cap, (q*1.25, -turn*1.45))
            # Each cusp requires an independent stop. No path interpolation
            # across it. The actor carries its state across all three.
            result[f'{g}r{j}'] = Course(((q*(base-.9), .67*peak*turn),
                                         (-q*(base-1.3), -.52*peak*turn),
                                         (q*(base-1.6), .36*peak*turn),
                                         (-q*(base-1.9), 0.)), cap*.85, (-q*1.3, turn*1.4))
    # Long-horizon error accumulation and separate off-pose recovery probes.
    # The latter intentionally start outside the ordinary 2 mm carry band.
    for i, q in enumerate((1, -1), 1):
        repeated = tuple((q*direction*4.8, q*turn*.19)
                         for turn in (1, -1)*3 for direction in (1, -1))
        result[f'long{i}'] = Course(repeated, .98, (1.25*q, -1.4*q))
        result[f'pose{i}'] = Course(((q*5.2, q*.21), (-q*5.2, q*.21)), .93,
                                    (q*6.5, -q*8.))
    return result


COURSES = courses()
MODES = ('policy', 'lpv', 'no_rate', 'no_lift', 'no_curl', 'no_drive', 'all_off')


def stop_candidate(left, hinge, speed, wheel, last):
    """Permit a standstill sample, without writing or zeroing a command.

    Keep a margin to the independent 25/35 mm/s truth checks while the
    filtered ROS speed estimate is lagging during deceleration.
    """
    return (0. <= left < .025 and abs(hinge) < .009 and abs(speed) < .015
            and abs(wheel) < .015 and abs(last) < .015)


def route(start, course):
    """Integrate the same articulated reference as shantui_planning._bend."""
    from shantui_planning import Leg
    legs = []
    for length, peak in course.legs:
        s = np.linspace(0., abs(length), round(100*abs(length))+1)
        g = peak*np.sin(np.pi*s/s[-1])**2
        mid = .5*(g[:-1]+g[1:])
        ds = np.sign(length)*np.diff(s)
        angle = (ds*np.sin(mid)-1.17*np.diff(g))/(1.17+1.48*np.cos(mid))
        yaw = start[2]+np.r_[0., angle.cumsum()]
        heading = .5*(yaw[:-1]+yaw[1:])
        x = start[0]+np.r_[0., (ds*np.cos(heading)).cumsum()]
        y = start[1]+np.r_[0., (ds*np.sin(heading)).cumsum()]
        poses = np.column_stack((x, y, yaw, g))
        legs.append(Leg(s, poses, length > 0, course.limit))
        start = poses[-1]
    return legs


class TravelRamp:
    """A guard, never a source of traction, centering or implement motion."""
    def __init__(self, mode):
        if mode not in MODES or mode == 'lpv':
            raise ValueError('Invalid policy test')
        self.mode = mode
        self.last = self.tick = self.gear = None
        self.confirmations = 0

    def step(self, tick, receipt, proposal, gear, cap, measured):
        prev = vector(receipt)
        if gear not in (-1, 1) or not 0. < cap <= 1.32001:
            raise ValueError('Unsupported path direction or speed')
        if self.tick is not None and (tick != self.tick+1 or abs(prev-self.last).max() > 2.e-6):
            raise ValueError('Discontinuous action receipt')
        phase = tick % 5
        if (proposal is None) != bool(phase) or (phase and self.gear != gear):
            raise ValueError('Travel action outside grid')
        if not phase:
            a = vector(proposal).copy()
            if abs(a).max() > 1.:
                raise ValueError('Invalid normalized action')
            if self.mode == 'all_off':
                a[:] = 0.
            elif self.mode != 'policy':
                a[('no_drive', 'no_rate', 'no_lift', 'no_curl').index(self.mode)] = 0.
            self.origin = prev.copy()
            goal = a*SCALE
            goal[2:] += prev[2:]
            self.raw = goal.copy()
            if self.gear is None:
                self.confirmations = 2
            elif gear != self.gear:
                if abs(prev[0]) > BUDGET[0]+1.e-6:
                    raise RuntimeError('Reversing under traction')
                self.confirmations = 0
            self.gear = gear
            if self.confirmations < 2:
                self.confirmations = self.confirmations+1 if gear*goal[0] > .001 else 0
            self.locked = self.confirmations < 2
            self.opposite = bool(gear*goal[0] < 0.)
            if self.opposite or self.locked:
                goal[0] = 0.
            self.delta = np.clip(goal-prev, -5*BUDGET, 5*BUDGET)
            self.slew = bool(abs(goal-prev-self.delta).max() > 1.e-6)
        fraction = (phase+1)*.2
        raw = self.origin+fraction*(self.raw-self.origin)
        request = self.origin+fraction*self.delta
        lo = np.array([-cap, -.28, -.05, -.15])
        hi = np.array([cap, .28, .52, .115])
        if gear == 1:
            lo[0] = 0.
        else:
            hi[0] = 0.
        stroke = np.asarray(measured, dtype=float)
        if stroke.shape != (2,) or not np.isfinite(stroke).all():
            raise ValueError('No servo feedback')
        lead = np.array([.009, .014])
        lo[2:] = np.maximum(lo[2:], stroke-lead)
        hi[2:] = np.minimum(hi[2:], stroke+lead)
        if self.locked:
            lo[0] = hi[0] = 0.
        goal = np.clip(request, lo, hi)
        out = prev + np.clip(goal-prev, -BUDGET, BUDGET)
        if np.any(lo > hi) or np.any(out < lo-1.e-6) or np.any(out > hi+1.e-6):
            raise RuntimeError('Incompatible travel limits')
        self.tick, self.last = tick, out.copy()
        return out, dict(raw=raw.tolist(), ramp=request.tolist(), projected=goal.tolist(),
                         lock=self.locked, opposite=self.opposite, slew=self.slew,
                         changed=bool(abs(raw-out).max() > 1.e-6))


class TravelMotion:
    """An explicit policy window. No LPV solve or teacher fallback inside it."""
    def __init__(self, base, name, mode):
        from shantui_lpv import Standstill
        self.base, self.name, self.mode = base, name, mode
        self.course = COURSES[name]
        if self.course.circuit and mode != 'policy':
            raise ValueError('Circuit trial requires the common frozen actor')
        self.pending = self.started = self.origin_solves = self.settle_start = None
        # A commanded stop can precede chassis deceleration. Require 100 ms
        # of settling in addition to the 26 samples audited on Unity truth.
        self.rest = Standstill(36)
        self.log = {}
        self.ramp = None if mode == 'lpv' else TravelRamp(mode)
        if not self.course.loaded:
            base.transfer = lambda start, _: route(start, self.course)

    def __getattr__(self, key):
        return getattr(self.base, key)

    def observe(self, tick, ack, state, proposal):
        if self.pending is not None or (proposal is None) != bool(tick % 5):
            raise RuntimeError('Missing policy proposal or unconsumed state')
        self.pending = (tick, None if tick == 0 else ack[1:], state, proposal)

    def active(self, stage):
        if self.course.circuit:
            return stage in ('ToBay', 'ExitBay', 'EnterDock', 'ReturnPark')
        return stage in ('ExitBay', 'EnterDock') if self.course.loaded else stage == 'ToBay'

    def _emit(self, c, out):
        b = self.base
        c.speed, c.rate, c.lift, c.curl = map(float, out)
        b.v, b.lift, b.curl = c.speed, c.lift, c.curl
        c.stage, c.hold, c.cycle, c.delivered = b.stage, False, b.cycle, b.delivered
        c.hopper_gain = float(b.gain)
        c.solves, c.error = b.tracker.solves, float(b.tracker.error)
        c.ref_x, c.ref_y = map(float, b.tracker.reference[:2])
        if b.fill is not None:
            c.estimate = float(b.fill.estimate)
            c.slip, c.advance = float(b.fill.slip), float(b.fill.advance)

    def _setup(self, m, c, prev):
        # Standstill only. Set any experimental initial stroke offsets before
        # handover, never again after the first policy-controlled command.
        if self.settle_start is None:
            self.settle_start = m.tick
        warm = 35 if any(self.course.offset_mm) else 0
        if m.tick-self.settle_start >= warm and m.tick % 5 == 0:
            return False
        b = self.base
        b.ticks += 1
        b._check(m)
        if abs(prev[0]) > .001 or abs(prev[1]) > .001 or abs(m.speed) >= .025:
            raise RuntimeError('Unexpected motion during preparation')
        out = np.array(prev, dtype=float)
        if warm:
            target = np.array([.07, .095])+.001*np.array(self.course.offset_mm)
            out[2:] += np.clip(target-out[2:], -BUDGET[2:], BUDGET[2:])
        self.log['writer'] = 'setup'
        self._emit(c, out)
        return True

    def update(self, m, c):
        b = self.base
        if self.pending is None or self.pending[0] != m.tick:
            raise RuntimeError('Misaligned travel measurement')
        k, prev, x, proposal = self.pending
        self.pending = None
        self.log = dict(writer='prefix' if self.started is None else 'suffix',
                        changed=False, mode=self.mode, course=self.name)
        if not self.active(b.stage):
            if not self.course.loaded and (b.stage != 'Prepare' or self.started is not None):
                raise RuntimeError('Unexpected empty test stage')
            b.update(m, c)
            return
        loaded = b.stage in ('ExitBay', 'EnterDock')
        if self.started is None:
            if self._setup(m, c, prev):
                return
            if (abs(m.speed) >= .025 or abs(m.wheel_speed) >= .035 or
                    max(abs(prev[0]), abs(prev[1])) > .001):
                raise RuntimeError('Travel requires stationary handover')
            if loaded and (b.load < 600. or not x[119] or x[118] < 600.):
                raise RuntimeError('Unverified transport load')
            self.started, self.origin_solves = k, b.tracker.solves
        index = int(b.stage == 'EnterDock') if loaded else b.leg_index
        leg = b.legs[index]
        self.log.update(writer=self.mode, leg=index, start=self.started)
        if self.mode == 'lpv':
            b.update(m, c)
            if not self.course.loaded and b.stage == 'Start':
                c.stage, c.done, c.hold = 'EmptyComplete', True, True
            return
        b.ticks += 1
        b._check(m)
        if (b.tracker.solves != self.origin_solves or not x[75] or x[71] != 1 or
                x[69] != (1 if leg.forward else -1) or abs(x[70]-leg.speed_limit) > 1.e-6 or
                not all(x[i] == 1 for i in (150, 152, 154))):
            raise RuntimeError('Invalid route, localization or controller authority')
        if not self.course.loaded:
            if not (-18.5 < m.x < -.75 and -17. < m.y < -8.5 and
                    abs(m.yaw) < .88 and min(m.lip_height, m.heel_height) > .10 and
                    abs(m.speed) < 1.45 and abs(m.wheel_speed) < 1.6 and
                    -.005 <= m.lift <= .11 and -.005 <= m.curl <= .1151):
                raise RuntimeError('Empty course envelope')
            if self.name[0] in 'asdf' and (
                    not (-14. < m.x < -6. and -14. < m.y < -11.) or
                    k-self.started >= 950 or abs(x[64]) > .18 or
                    hypot(m.x-leg.states[-1, 0], m.y-leg.states[-1, 1]) > leg.s[-1]+.15 or
                    abs(m.gamma) >= .24 or abs(m.yaw) >= .15 or
                    abs(m.speed) >= .85 or abs(m.wheel_speed) >= 1.):
                raise RuntimeError('Short-test timeout or deviation')
        elif not loaded:
            if min(m.lip_height, m.heel_height) < .04:
                raise RuntimeError('Empty travel ground clearance')
        elif (not b._room(m) or min(m.lip_height, m.heel_height) < .46 or
              m.curl < .074 or not x[119] or x[118] < 600.):
            raise RuntimeError('Lost load permission or transport clearance')
        pose = (m.x, m.y, m.yaw, m.gamma)
        tracks = [(o.x, o.y, o.vx, o.vy, o.radius) for o in m.obstacles]
        decision = b.local.update(k, m.obstacle_tick, pose, m.speed, index, tracks)
        if decision.waiting or decision.replace is not None or b.local.detour:
            raise RuntimeError('Local planner intervention')
        b.tracker._ticks += 1
        b.tracker._project(np.asarray(pose))
        end = leg.states[-1]
        error = hypot(m.x-end[0], m.y-end[1])
        if abs(m.gamma) > .414 or (x[68] < .001 and error > .18):
            raise RuntimeError('Travel overshoot or excessive hinge')
        out, audit = self.ramp.step(k, prev, proposal, int(x[69]), leg.speed_limit, (m.lift, m.curl))
        self.log.update(audit)
        if stop_candidate(x[68], m.gamma, m.speed, m.wheel_speed, prev[0]):
            done = self.rest.update(pose, m.speed)
        else:
            self.rest.reset()
            done = False
        self._emit(c, out)
        if not (done and k % 5 == 4 and abs(out[0]) <= BUDGET[0] and abs(out[1]) <= BUDGET[1]):
            return
        if error > .14 or abs(remainder(m.yaw-end[2], tau)) > .06:
            raise RuntimeError('Travel endpoint error')
        self.rest.reset()
        self.log['arrived'] = True
        if index+1 < len(b.legs):
            b.leg_index = index+1
            b.tracker.start(b.legs[b.leg_index])
            b._change('EnterDock' if loaded else b.stage)
            c.stage = b.stage
        elif self.course.loaded:
            if loaded:
                if not b._aligned(m) or not b.coordination.can_enter(m):
                    raise RuntimeError('Transport ended without alignment or clearance')
                b._change('Raise')
            else:
                b._change('Start' if b.stage == 'ToBay' else 'Parking')
            c.stage = b.stage
            if self.course.circuit:
                # A new handover requires a fresh receipt and a stationary
                # grid alignment. Never reset the policy or its GRU here.
                self.started = self.origin_solves = self.settle_start = None
                self.ramp = TravelRamp(self.mode)
        else:
            self.log['writer'] = 'stop'
            c.stage, c.done, c.hold = 'EmptyComplete', True, True
