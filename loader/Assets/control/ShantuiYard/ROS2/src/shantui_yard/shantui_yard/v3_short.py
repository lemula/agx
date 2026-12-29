"""Opt-in empty-aisle test. Only the isolated Unity lockstep pilot constructs this.

The base prepares the carry pose. Once a vehicle enters its single short leg
either the ordinary tracker OR the frozen actor supplies commands. The adapter
can reject or limit the latter; it never calls the tracker for a substitute.
"""
from math import cos, hypot, sin, sqrt

import numpy as np


# Stand-alone simulations, never assigned to a dispatch or used for BC.
# Both signs at each distance. Within a block, only the controller varies.
CASES = {f'{prefix}{i}': (direction*length, 34100+i, mode)
         for i, (direction, length) in enumerate(
             [(v, length) for length in (.8, 1.4, 2.4) for v in (1, -1)], 1)
         for prefix, mode in [('t', 'lpv'), ('b', 'bc'), ('z', 'zone'),
                              ('r', 'refit'), ('w', 'refit-zone')]}
# Additional, disjoint short-leg teacher examples. Never relabel them as full cycles.
CASES.update({f'a{i}': (v*length, 34200+i, 'lpv')
              for i, (v, length) in enumerate(
                  [(v, length) for length in (.65, 1.15, 1.95, 2.75) for v in (1, -1)], 1)})
FIRST = tuple(CASES)
# Recovery labels come only from b1..b6 and r1..r6. Use s for replay on
# those same development conditions. All fresh tests use other lengths/seeds.
CASES.update({f's{i}': (*CASES[f't{i}'][:2], 'recovery') for i in range(1, 7)})
CASES.update({f'{prefix}{i}': (v*length, 34300+i, mode)
              for i, (v, length) in enumerate(
                  [(v, length) for length in (1.02, 1.78, 2.62) for v in (1, -1)], 1)
              for prefix, mode in [('u', 'lpv'), ('v', 'refit'), ('h', 'recovery')]})
SECOND = tuple(k for k in CASES if k not in FIRST)
# Diagnostic intervention after the unguarded failures, with the same refit
# weights. These limits only apply to the designated straight empty aisle.
for prefix, reference, mode in [('c', 't', 'refit-box'), ('g', 't', 'refit-envelope'),
                                ('k', 'u', 'refit-envelope')]:
    CASES.update({f'{prefix}{i}': (*CASES[f'{reference}{i}'][:2], mode) for i in range(1, 7)})
THIRD = tuple(k for k in CASES if k not in FIRST and k not in SECOND)
# Matched hinge-bound sensitivity check. No curves or loaded steering here.
for prefix, reference in [('j', 't'), ('l', 'u')]:
    CASES.update({f'{prefix}{i}': (*CASES[f'{reference}{i}'][:2], 'refit-straight')
                  for i in range(1, 7)})
FOURTH = tuple(k for k in CASES if k[0] in 'jl')
# Freeze a final paired engineering check after choosing the limits.
# Independent lengths and seeds, same aisle and preparation, no model selection.
CASES.update({f'{prefix}{i}': (v*length, 34400+i, mode)
              for i, (v, length) in enumerate(
                  [(v, length) for length in (.92, 1.63, 2.22) for v in (1, -1)], 1)
              for prefix, mode in [('m', 'lpv'), ('n', 'refit'), ('p', 'refit-straight')]})
SPEED = .65
BUDGET = np.array([.018, .014, .00084, .00115])
LIMIT = np.array([SPEED, .28, .52, .115])
LOW = np.array([-SPEED, -.28, -.05, -.15])
SCALE = np.array([2., .3, .0042, .00575])


def vector(x):
    a = np.asarray(x, dtype=float)
    if a.shape != (4,) or not np.isfinite(a).all():
        raise ValueError('Invalid short-test vector')
    return a


class Ramp:
    """One policy endpoint per 50 ms, checking the last executed value every 10 ms."""
    def __init__(self, gear, zone, *, posture=False, brake=False, hinge=False):
        if gear not in (-1, 1):
            raise ValueError('Only a single directed leg is supported')
        self.gear, self.zone = gear, zone
        self.posture, self.brake, self.hinge = posture, brake, hinge
        self.k = self.last = None

    @classmethod
    def for_mode(cls, gear, mode):
        brake = mode in ('refit-envelope', 'refit-straight')
        return cls(gear, mode.endswith('zone'), posture=brake or mode == 'refit-box',
                   brake=brake, hinge=mode == 'refit-straight')

    def step(self, k, previous, proposal, remaining, strokes, gamma=None):
        prev = vector(previous)
        if (not np.isfinite(remaining) or remaining < 0 or
                np.any(prev < LOW-1e-6) or np.any(prev > LIMIT+1e-6) or
                self.gear*prev[0] < -1e-7):
            raise ValueError('Invalid travel state')
        if self.k is not None and (self.k+1 != k or np.max(abs(self.last-prev)) > 2e-6):
            raise ValueError('Command discontinuity')
        phase = k % 5
        if phase == 0:
            a = vector(proposal)
            if abs(a).max() > 1.:
                raise ValueError('Action outside normalized range')
            goal = a*SCALE
            goal[2:] += prev[2:]
            self.opposite = bool(self.gear*goal[0] < 0)
            self.parking = bool(self.zone and remaining < .025 and abs(prev[0]) <= .09000001)
            if self.opposite or self.parking:
                goal[0] = 0.
            self.origin = prev.copy()
            self.delta = np.clip(goal-prev, -5*BUDGET, 5*BUDGET)
            self.limited = bool(np.any(abs(goal-prev-self.delta) > 1e-6))
        elif self.k is None or proposal is not None:
            raise ValueError('Policy must run on the 20 Hz grid')
        request = self.origin+(phase+1)*.2*self.delta
        target = np.clip(request, LOW, LIMIT)
        extra = {}
        if self.posture:
            # Subset of the two carry intervals. 0.5 mm margin to the measured
            # stroke boundary. Never create a motion back to the interval.
            lower = np.array([.0685, .0935])
            upper = np.array([.0715, .0965])
            if np.any(prev[2:] < lower-1.e-7) or np.any(prev[2:] > upper+1.e-7):
                raise RuntimeError('Unexpected handover outside carry limits')
            clipped = np.clip(target[2:], lower, upper)
            extra['carry_limit'] = bool(np.max(abs(target[2:]-clipped)) > 1e-7)
            target[2:] = clipped
        if self.brake:
            # Use the simulated LPV approach deceleration and 25 mm stop
            # region only as an upper bound. No speed floor or new traction.
            cap = 0. if remaining < .025 else sqrt(2.*.52*(remaining-.025))
            extra['brake_limit'] = bool(abs(target[0]) > cap+1e-7)
            target[0] = np.clip(target[0], -cap, cap)
        if self.hinge:
            if gamma is None or not np.isfinite(gamma):
                raise ValueError('Missing measured articulation')
            # Only reduce outward proposals near a straight-leg hinge limit.
            # The threshold mirrors the LPV straight gate. No recentering law.
            lo = -sqrt(2.*1.4*max(0., .005+gamma))
            hi = sqrt(2.*1.4*max(0., .005-gamma))
            extra['hinge_limit'] = bool(target[1] < lo-1e-7 or target[1] > hi+1e-7)
            target[1] = np.clip(target[1], lo, hi)
        measured = np.asarray(strokes, dtype=float)
        if measured.shape != (2,) or not np.isfinite(measured).all():
            raise ValueError('Missing implement stroke')
        lead = np.array([.009, .014])
        lo, hi = np.maximum(measured-lead, LOW[2:]), np.minimum(measured+lead, LIMIT[2:])
        if np.any(lo > hi):
            raise ValueError('Servo stroke outside travel range')
        target[2:] = np.clip(target[2:], lo, hi)
        out = prev+np.clip(target-prev, -BUDGET, BUDGET)
        if (np.any(abs(out[2:]-measured) > lead+1e-7) or self.gear*out[0] < -1e-7 or
                np.any(out < LOW-1e-7) or np.any(out > LIMIT+1e-7)):
            raise RuntimeError('Incompatible servo, direction or slew limits')
        changed = bool(self.opposite or self.parking or self.limited or np.any(abs(out-request) > 1e-6))
        self.k, self.last = k, out.copy()
        return out, dict(changed=changed, opposite=self.opposite, parking=self.parking,
                         slew=self.limited, projected=bool(np.any(abs(out-request) > 1e-6)), **extra)


def leg_for(start, distance):
    from shantui_planning import Leg
    x, y, yaw = start
    s = np.linspace(0., abs(distance), round(abs(distance)*100)+1)
    d = s if distance > 0 else -s
    states = np.column_stack((x+d*cos(yaw), y+d*sin(yaw), np.full_like(s, yaw), np.zeros_like(s)))
    return Leg(s, states, distance > 0, SPEED)


class ShortMotion:
    """No live transport, no loaded motion, no teacher fallback and no delivery."""
    def __init__(self, base, trial):
        from shantui_lpv import Standstill
        self.distance, _, self.mode = CASES[trial]
        self.trial, self.base = trial, base
        self.ramp = Ramp.for_mode(1 if self.distance > 0 else -1, self.mode)
        self.skills = self.entry = None
        self.cycle, self.delivered = 1, 0
        self.lanes, self.dock_y, self.receiver = base.lanes, base.dock_y, base.receiver
        self.local, self.tracker = base.local, base.tracker
        base.transfer = lambda start, _: [leg_for(start, self.distance)]
        self.rest, self.pending, self.start = Standstill(), None, None
        self.log = {}

    def observe(self, k, ack, observation, proposal):
        if self.pending is not None or (proposal is None) != (k % 5 != 0):
            raise ValueError('Missing policy proposal or unconsumed state')
        self.pending = (k, None if k == 0 else ack[1:], observation, proposal)

    def update(self, m, c):
        b = self.base
        if self.pending is None or self.pending[0] != m.tick:
            raise RuntimeError('Misaligned rollout frame')
        k, previous, x, proposal = self.pending
        self.pending = None
        self.log = dict(trial=self.trial, writer='prepare' if b.stage == 'Prepare' else self.mode,
                        changed=False)
        if (not (-14 < m.x < -6 and -14 < m.y < -11 and abs(m.yaw) < .15 and
                 abs(m.gamma) < .24 and min(m.lip_height, m.heel_height) > .10 and
                 abs(m.speed) < .85 and abs(m.wheel_speed) < 1. and
                 -.005 <= m.lift <= .11 and -.005 <= m.curl <= .1151) or
                not all(x[i] == 1 for i in (150, 152, 154))):
            raise RuntimeError('Empty short-test envelope')
        if b.stage == 'Prepare':
            b.update(m, c)
            if c.speed or c.rate or k >= 150 or c.stage not in ('Prepare', 'ToBay'):
                raise RuntimeError('Unexpected warm-up state')
            return
        if b.stage != 'ToBay' or not x[75] or x[69] != self.ramp.gear or x[71] != 1:
            raise RuntimeError('Unexpected route, direction or stop permission')
        if self.start is None:
            if k % 5 or abs(m.speed) >= .025 or abs(m.wheel_speed) >= .035:
                raise RuntimeError('Misaligned handover')
            self.start = k
        pose = (m.x, m.y, m.yaw, m.gamma)
        leg = b.legs[0]
        end = leg.states[-1]
        error = hypot(m.x-end[0], m.y-end[1])
        if k-self.start >= 950 or error > abs(self.distance)+.15 or abs(x[64]) > .18:
            raise RuntimeError('Short-test timeout or path deviation')
        if self.mode == 'lpv':
            b.update(m, c)
            if b.stage == 'ToBay':
                return
            if b.stage != 'Start':
                raise RuntimeError('Unexpected end of LPV leg')
        else:
            b.ticks += 1
            b._check(m)
            tracks = [(o.x,o.y,o.vx,o.vy,o.radius) for o in m.obstacles]
            decision = self.local.update(k, m.obstacle_tick, pose, m.speed, 0, tracks)
            if decision.waiting or decision.replace is not None or self.local.detour:
                raise RuntimeError('Local planner intervention')
            # Use projection and endpoint checks only. No solve or teacher call.
            self.tracker._ticks += 1
            self.tracker._project(np.asarray(pose))
            if self.tracker.solves or (x[68] < .001 and error > .18):
                raise RuntimeError('Unexpected tracker solve or terminal overshoot')
            if x[68] < .025 and abs(m.gamma) < .009 and abs(m.wheel_speed) < .035:
                done = self.rest.update(pose, m.speed)
            else:
                self.rest.reset()
                done = False
            if not done:
                out, audit = self.ramp.step(k, previous, proposal, x[68], (m.lift, m.curl), m.gamma)
                self.log.update(audit)
                c.speed, c.rate, c.lift, c.curl = map(float, out)
                c.hold, c.cycle, c.stage = False, 1, 'ToBay'
                c.error = float(self.tracker.error)
                return
        if error > .14 or abs(m.yaw-end[2]) > .06 or abs(m.gamma) > .009 or abs(m.wheel_speed) > .035:
            raise RuntimeError('Short leg terminal tolerance')
        self.log['writer'] = 'stop'
        c.cycle, c.hold, c.done, c.stage = 1, True, True, 'EmptyComplete'
