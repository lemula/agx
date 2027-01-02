"""Permissions and event accounting for one isolated simulation cycle.

A single immutable actor owns every moving and stationary setpoint. The common
travel implementation supplies projection, clearance and stop checks on the
long legs. In this subclass its inactive (teacher) code path is unreachable.
"""
from collections import deque
from math import hypot, pi, remainder, sin, tau
from statistics import fmean, median
from types import SimpleNamespace

import numpy as np

from .v3_cycle_ramp import CycleRamp
from .v3_travel import TravelMotion

TRANSIT = ('ToBay', 'ExitBay', 'EnterDock', 'ReturnPark')
CARRIAGE = (.070, .095)
MAX_TICKS = 15500


def at(m, pose=CARRIAGE, dl=.0015, dc=.002):
    return abs(m.lift-pose[0]) < dl and abs(m.curl-pose[1]) < dc


def require(ok, message):
    if not ok:
        raise RuntimeError(message)


class CycleMotion(TravelMotion):
    def __init__(self, base, course, disable=''):
        super().__init__(base, 'circuit', 'policy')
        if (course not in ('cut', 'tail', 'full') or len(base.steps or []) != 1 or not base.indoor
                or base.skills or base.obf_fill_law or base.bite_controls or base.tracker.solves):
            raise ValueError('Use a fresh one-bucket policy simulation only')
        self.scope, self.disable = course, disable
        self.adapter = CycleRamp(disable)
        self.tare = deque(maxlen=55)
        self.position = self.force = self.slip = 0.
        self.count = self.ready = self.reverse_ready = self.dock_ready = self.stall = 0
        self.contact = self.bound = None

    def _phase(self):
        b = self.base
        return b.fill.stage if b.stage == 'Scoop' else b.stage

    def _to(self, name):
        self.base.fill.stage = name
        self.count = self.ready = self.stall = 0

    def _entry(self, m, s, x, prev, command):
        from shantui_perception import toe_range
        b = self.base
        k, index = m.tick, m.tick % 5
        source, lane = b.steps[0]['source'], b.lanes[0]
        if s == 'Start':
            require(b._room(m) and abs(m.x-lane) <= .20 and abs(m.y+5.58) <= .30 and
                    abs(m.yaw-pi/2) <= .07, 'Invalid scan pose or capacity')
            b.coordination.dock_y = b.dock_y
            b.entry = None
            b.fill = SimpleNamespace(stage='Lower', estimate=0., slip=0., advance=0.)
            b._change('Scoop')
            self.entry_start = k
        f = b.fill
        self.count += 1
        self.position += .01*m.speed
        self.force += .11*(m.left_n+m.right_n-self.force)
        raw_slip = max(0., min(1., 1.-m.speed/m.wheel_speed)) if m.wheel_speed > .1 else 0.
        self.slip += .1*(raw_slip-self.slip)
        f.slip = self.slip
        require(abs(m.gamma) <= .09 and self.count <= 1700, 'Scoop alignment or timeout')
        require((k-self.entry_start < 100 and abs(m.speed) <= .025) or
                min(m.lip_height, m.heel_height) >= .004, 'Scoop ground clearance')
        if s in ('Start', 'Lower'):
            require(self.position <= .80, 'Left preparation band before scan')
            if at(m, (-.048, -.035), .001, .0015):
                steady = abs(m.speed-prev[0]) < .06 and self.slip < .20
                self.tare.append(self.force if steady else None)
            else:
                self.tare.clear()
            valid = [v for v in self.tare if v is not None]
            if len(self.tare) == 55 and len(valid) >= 30:
                require(m.lip_height <= .11 and abs(m.heel_height-m.lip_height) <= .04,
                        'Cutting posture out of tolerance')
                self.zero = median(valid)
                self._to('Scan')
        elif s == 'Scan':
            require(b._room(m), 'Receiver unavailable before approach')
            self.toe = self.position + m.reach + toe_range(m.scan)
            world = m.y + (m.reach+toe_range(m.scan))*sin(m.yaw)
            b.entry = b.planner.refine(m, source, lane, -12.3 if source == 'S01' else 0., world)
            self._to('Approach')
        elif s == 'Approach':
            if k % 20 == 0:
                b.planner.monitor(m, source, b.entry)
            if self.toe-self.position-m.reach < .78:
                self._to('Probe')
        elif s == 'Probe':
            offset = self.position + m.reach - self.toe
            require(not (offset < -.11 and (self.force-self.zero > 42000. or self.slip > .65)),
                    'Unexpected resistance before measured pile')
            loaded = self.force-self.zero > 4400. or self.slip > .2
            self.ready = self.ready+1 if 0. <= offset <= .82 and loaded else 0
            if self.ready >= 8:
                require(x[120], 'Contact confirmation mismatch')
                self.contact = self.progress_at = self.position
                self.progress_time = k
                self._to('Cut')
            else:
                require(offset <= .86, 'No contact after probe')
        elif s in ('Cut', 'Fill', 'Breakout'):
            f.advance = max(f.advance, float(x[97]))
            if s in ('Cut', 'Fill'):
                duration = k-self.progress_time
                if duration > 40:
                    self.stall = self.stall+duration if self.position-self.progress_at < .025 else 0
                    self.progress_time, self.progress_at = k, self.position
                require(self.stall <= 125, 'Stalled during loading')
                unloaded = self.zero + np.clip((m.lift+.048)/.118, 0., 1.)*(46780.-self.zero)
                flat = b.coordination.end_flat_cut(m, f.advance, (self.force-unloaded)/110000.)
                bound = (f.advance > 1.25 or x[99] > 1.33 or
                         self.position-self.contact > 1.33 or m.curl > .089 or flat)
                if bound:
                    self.bound = k
                    self.log['forced_exit'] = True
                    require(abs(command[0]) < .03, 'Reached loading bound under traction')
                    self._to('Breakout')
                elif s == 'Cut':
                    if m.lift > -.047 or m.curl > -.031:
                        self._to('Fill')
                    require(f.advance <= .80, 'Fill not engaged')
                elif command[0] < .23 and (m.lift > -.02 or m.curl > .025):
                    # Detect a voluntary withdrawal from forward thrust. No
                    # actuator request or endpoint is emitted by this event.
                    self._to('Breakout')
            else:
                if self.bound is not None or f.advance > 1.25 or x[99] > 1.33 or m.curl > .089:
                    require(abs(command[0]) < .03, 'Propulsion after loading bound')
                clear = b.coordination.can_reverse(m) and abs(prev[0]) < .03
                self.reverse_ready = self.reverse_ready+1 if clear else 0
                if (self.reverse_ready >= 4 and x[121] and abs(command[0]) <= .008 and index == 4):
                    self.pullout, self.start_lift = self.position, command[2]
                    self._to('Reverse')
        elif s == 'Reverse':
            require(x[121], 'Lost reverse permission')
            retreat = self.pullout-self.position
            floor = max(.036, self.start_lift)
            floor += (.070-floor)*min(1., max(0., retreat/1.45))
            require(retreat <= .25 or (floor-m.lift <= .010 and m.curl >= .088), 'Lift lag during extraction')
            stable = (self.contact-self.position >= 1.75 and at(m, CARRIAGE, .001, .0015)
                      and abs(m.speed) < .025 and abs(m.wheel_speed) < .045)
            self.ready = self.ready+1 if stable else 0
            if self.ready >= 12 and index == 4 and abs(command[0]) <= .001 and abs(command[1]) <= .01:
                self._to('Weigh')
        elif s == 'Weigh':
            if x[119]:
                f.estimate = b.load = float(x[118])
                require(b.load >= 600., 'Insufficient load from lift-force estimate')
                require(b._room(m), 'Receiver unavailable after weighing')
                b._change('Seal')
        else:
            raise RuntimeError('Unknown bucket event')

    def _dock_events(self, m, step, x, out):
        from shantui_perception import estimate_kg
        b = self.base
        coord = b.coordination
        edge = m.tick % 5 == 4
        still_request = abs(out[0]) <= .001 and abs(out[1]) <= .01
        if step in ('Dock', 'Tip', 'RollBack', 'BackClear'):
            coord.check_over_rim(m)
        if step in ('Dock', 'BackClear', 'LowerClear'):
            require(abs(m.y-b.dock_y) <= .18 and abs(m.yaw) <= .09 and abs(m.gamma) <= .07,
                    'Docking corridor error')
        if step == 'Raise':
            require(b._room(m) and b._aligned(m) and coord.can_enter(m) and abs(m.speed) < .025,
                    'Gate clearance or alignment')
            b._change('Dock')
        elif step == 'Dock':
            require(m.x <= 8.25 or m.lift >= .375, 'Lift lag on approach')
            if abs(8.70-m.x) <= .025:
                stable = b.dock_rest.update((m.x, m.y, m.yaw), m.speed)
            else:
                stable = False
                b.dock_rest.reset()
            if edge and stable and x[74] and still_request:
                require(b._room(m) and abs(m.y-b.dock_y) <= .10 and abs(m.yaw) <= pi/60 and
                        at(m, (.40, .095)), 'Docking pose or remaining capacity')
                b.base = m.hopper_kg
                b._change('Tip')
        elif step == 'Tip':
            require(x[74] and abs(m.speed) <= .04 and m.free_height >= .07, 'Lost tip permission')
            b.dwell = b.dwell+1 if (at(m, (.4, -.14)) and abs(m.speed) < .025) else 0
            if b.dwell >= 165:
                b._change('RollBack')
        elif step == 'RollBack':
            if edge and coord.can_withdraw(m):
                b.withdraw_x = m.x
                b._change('BackClear')
        elif step == 'BackClear':
            require(b.withdraw_x-m.x <= .70 or m.curl >= .045, 'Rollback lag')
            if coord.clear_of_rim(m):
                b._change('LowerClear')
        elif step == 'LowerClear':
            require(coord.clear_of_rim(m), 'Bucket not clear of rim')
            if abs(m.x-coord.weigh_x) <= .025:
                stable = b.dock_rest.update((m.x, m.y, m.yaw), m.speed)
                if edge and stable and at(m) and still_request:
                    b._change('Verify')
            else:
                b.dock_rest.reset()
        elif step == 'Verify':
            if not at(m, CARRIAGE, .002, .002) or abs(m.speed) > .025:
                b.window.clear()
            else:
                b.window.append((m.hopper_kg, m.left_n+m.right_n))
            if edge and len(b.window) == 100:
                weights, forces = zip(*b.window)
                if max(weights)-min(weights) < 25.:
                    b.gain = fmean(weights)-b.base
                    require(b.gain >= .90*b.load and estimate_kg(fmean(forces)) <= .05*b.load,
                            'Unload verification failed')
                    require(b.delivered == 0, 'Duplicate delivery')
                    b.delivered = 1
                    b._empty_route(m, True)
        else:
            raise RuntimeError('Unknown receiver event')

    def _working(self, m, s, x, prev, out):
        from shantui_planning.transit import PARK
        b = self.base
        if s == 'Prepare':
            b.dwell = b.dwell+1 if at(m) and abs(m.speed) < .025 else 0
            if m.tick % 5 == 4 and b.ticks >= 80 and b.dwell >= 25:
                require(b._room(m), 'Insufficient receiver capacity')
                b._empty_route(m, False)
        elif s == 'Parking':
            require(hypot(m.x-PARK[0], m.y-PARK[1]) <= .14 and
                    abs(remainder(m.yaw-PARK[2], tau)) <= .06 and abs(m.gamma) <= .015,
                    'Parking pose outside tolerance')
            if b.park_rest.update((m.x, m.y, m.yaw), m.speed):
                require(b.delivered == 1, 'Missing delivery')
                b._change('Complete')
        elif s == 'Start' or b.stage == 'Scoop':
            self._entry(m, s, x, prev, out)
        elif s == 'Seal':
            if b.ticks == 1:
                b.planner.survey(m, b.steps[0]['source'], b.lanes[0])
            b.dwell = b.dwell+1 if at(m, (.070, .112)) and abs(m.speed) < .025 else 0
            if m.tick % 5 == 4 and b.dwell >= 25:
                require(x[119] and x[118] >= 600., 'Missing load permission')
                b._navigate(m, True)
        else:
            self._dock_events(m, s, x, out)

    def update(self, m, c):
        b, s = self.base, self._phase()
        k = m.tick
        self.log = dict(writer='cycle', changed=False, scope=self.scope, disabled=self.disable)
        require(k < MAX_TICKS and b.tracker.solves == 0 and b.cycle == 1, 'Time or control authority')
        require(m.hopper_kg >= -25. and m.free_height >= 0., 'Invalid receiver measurement')
        require(self.pending is not None and self.pending[0] == k, 'Missing policy state')
        _, ack, x, proposal = self.pending
        require(all(x[i] == 1 for i in (150, 152, 154, 158)), 'Stale cycle state')
        if s in TRANSIT:
            require(self.active(s) and self.mode == 'policy', 'Lost transit authority')
            if self.started is None:
                require(k % 5 == 0, 'Route change off policy clock')
            self.ramp = self.adapter
            try:
                super().update(m, c)
            finally:
                self.log.update(writer='cycle', scope=self.scope, disabled=self.disable)
            require(self.adapter.tick == k, 'Travel command was not a policy action')
        else:
            self.pending = None
            b.ticks += 1
            b._check(m)
            prev = np.array([0., 0., m.lift, m.curl]) if k == 0 else np.asarray(ack, dtype=float)
            gear, cap = int(x[69]), float(x[70])
            stationary = s in ('Prepare', 'Tip', 'RollBack', 'Seal', 'Weigh', 'Verify', 'Parking')
            require(stationary == (not x[75]) == (not gear), 'Local geometry or permission lost')
            if s == 'Reverse':
                cap = min(cap, .375+max(0., m.lift-.036)*9.)
            out, record = self.adapter.step(k, prev, proposal, gear, cap, (m.lift, m.curl))
            self.log.update(record)
            self._working(m, s, x, prev, out)
            self._emit(c, out)
            c.stage = self._phase()
            c.request_scan = c.stage == 'Scan'
            if self.scope == 'cut' and c.stage == 'Seal':
                # A curriculum endpoint, explicitly never a dispatch success.
                c.stage, c.done, c.hold = 'Weighed', True, True
            elif c.stage == 'Complete':
                c.success = c.done = c.hold = True
        if b.entry is not None:
            e = b.entry
            c.entry_x, c.entry_y, c.entry_yaw, c.entry_curl = e.x, e.y, e.yaw, e.curl
            c.face_slope, c.face_tick = e.slope, e.tick
