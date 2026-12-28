"""100 Hz loader cycles from an approved station sequence. All inputs are driver measurements in SI."""
from collections import deque
from functools import partial
from math import pi, isfinite, sin, hypot, remainder, tau
from statistics import fmean
from shantui_lpv import Standstill, Tracker
from shantui_planning import plan
from shantui_planning.transit import PARK, transit
from shantui_planning.local import LocalPlanner
from shantui_scoop import Scoop, CARRY, Coordination, admittance, move
from shantui_perception import estimate_kg, toe_range
from shantui_planning.entry import EntryPlanner, GravelFace
from shantui_scoop.gravel import GravelControl


class Mission:
    def __init__(self, tracker=None, route=plan, scoop=None, indoor=False, local=None,
                 coordination=None, fill_law=None, steps=None, transfer=transit, entry_planner=None,
                 bite_controls=None):
        if steps is not None and (not indoor or not steps):
            raise ValueError("Dispatch requires validated indoor steps")
        self.transfer = transfer
        self.park_rest = Standstill(50)
        self.steps = steps
        self.skills = None
        self.planner = entry_planner or EntryPlanner({'S01': GravelFace()})
        self.bite_controls = {'stone': GravelControl} if bite_controls is None else bite_controls
        self.entry = None
        self.capacity_stop = False
        self.indoor = indoor
        self.coordination = coordination or Coordination()
        self.local = (local or LocalPlanner(through=self.coordination.gate_speed)) if indoor else None
        self.tracker = tracker or Tracker()
        self.route = route
        # Leave some freeboard in the dry-sand bucket during the two tight turns.
        self.obf_fill_law = fill_law is not None
        self.scoop_factory = scoop or partial(Scoop, max_advance=1.25 if indoor else 1.39,
                                               coordination=self.coordination, law=fill_law or admittance)
        self.cycle, self.delivered = 1, 0
        # Spread the legacy three passes across the face. Rescan every assigned lane.
        # Keep the returning wheels off the central spill strip, with a clear bucket width.
        self.lanes = (.05, -2.55, 2.55) if indoor else (.05, -1.70, 1.70)
        if self.steps:
            self.lanes = [s['lane_x'] for s in self.steps]
        self.stage = 'Prepare' if self.steps else 'Start'
        self.ticks = self.overload = self.dwell = 0
        self.gain = self.base = self.load = self.v = 0.
        self.lift = self.curl = 0.
        self.fill = None
        self.window = deque(maxlen=100)
        self.dock_rest = Standstill(30)

    @property
    def receiver(self):
        return self.steps[self.cycle-1]['hopper'] if self.steps else 'H03'

    @property
    def dock_y(self):
        return self.steps[self.cycle-1]['dock_y'] if self.steps else -7.8

    def _change(self, stage):
        self.stage = stage
        self.ticks = self.dwell = 0
        self.window.clear()
        self.dock_rest.reset()

    def _check(self, m):
        awaiting_id = self.indoor and self.stage in ('Prepare', 'ToBay', 'Start', 'Scoop', 'Seal', 'ExitBay', 'EnterDock')
        if self.capacity_stop and self.stage in ('ReturnPark', 'Parking'):
            awaiting_id = True
        if not m.enabled or not m.valid or not m.clear or m.stop or (
                m.hopper_id != self.receiver and not (awaiting_id and not m.hopper_id)):
            raise RuntimeError('Drive permission, route clearance, feedback or hopper ID')
        if not all(isfinite(v) for v in (m.x, m.y, m.yaw, m.gamma, m.speed, m.wheel_speed,
                m.lift, m.curl, m.split, m.left_n, m.right_n, m.curl_n, m.lip_height,
                m.heel_height, m.reach, m.hopper_kg, m.free_height)):
            raise RuntimeError('Invalid measurement')
        hard = max(abs(m.left_n), abs(m.right_n)) > 105000 or abs(m.curl_n) > 109000
        self.overload = self.overload + 1 if hard else 0
        overload_limit = 60 if self.obf_fill_law else 25
        if self.overload > overload_limit or abs(m.split) > .005 or abs(m.gamma) > .415:
            raise RuntimeError('Actuator protection')
        limit = 4100 if self.skills and self.stage in ('Review','Prepare') else 2700
        if self.steps and self.stage in ('ExitBay','EnterDock','ExitDock','EnterBay'):
            limit += 800  # Longer cross-bay travel, still bounded if the vehicle stalls.
        if self.stage in ('ToBay', 'ReturnPark'):
            limit = 1500 + int(self.legs[self.leg_index].s[-1]*105)
        if self.ticks > limit:
            raise RuntimeError('Timeout in ' + self.stage)

    @staticmethod
    def _room(m):
        # Conservative operating limit for a closed H03, including one full scoop in reserve.
        return -25. <= m.hopper_kg <= 4500.-1350. and m.free_height >= .26

    def _scoop_lane(self, m, remaining, limit, taper, minimum, new_leg):
        lateral, yaw = self.lanes[self.cycle-1]-m.x, pi/2
        if self.entry and remaining > 0.:
            yaw = self.entry.yaw
            lateral = (self.entry.line(m.y)-m.x)*sin(yaw)
        return self.tracker.straight(remaining, limit, taper, minimum,
                                     lateral, m.yaw-yaw, m.gamma, new_leg)

    def _move_axes(self, m, lift, curl):
        self.lift = move(max(m.lift-.009, min(m.lift+.009, self.lift)), lift, .084)
        self.curl = move(max(m.curl-.014, min(m.curl+.014, self.curl)), curl, .115)

    def _axes(self, m, lift, curl):
        self._move_axes(m, lift, curl)
        self.dwell = self.dwell+1 if (abs(m.lift-lift) < .0015 and
                     abs(m.curl-curl) < .002 and abs(m.speed) < .025) else 0
        return self.dwell >= 25

    def _navigate(self, m, outbound):
        if self.steps and not outbound:
            target = self.steps[self.cycle]
            source = target['source']
            self.lanes[self.cycle] = self.planner.gate(
                source, -12.3 if source == 'S01' else 0., target['lane_x'])
        args = (outbound, m.y if outbound else -5.58,
                self.lanes[self.cycle-1 if outbound else self.cycle])
        # The return leg still originates at the current receiver, even
        # when its destination is the next material's bay.
        self.legs = self.route(*args, dock_y=self.dock_y) if self.steps else self.route(*args)
        if self.local:
            self.local.start(self.legs, *args)
        if hasattr(self.tracker, 'reset_command'):
            self.tracker.reset_command()
        self.tracker.start(self.legs[0])
        self._change('ExitBay' if outbound else 'ExitDock')

    def _empty_route(self, m, parking):
        """Use the current localized rear axle for both empty travel manoeuvres."""
        if self.skills and parking and self.capacity_stop:
            self.skills.capacity_return(self.cycle)
        step = self.steps[0]
        goal = PARK if parking else (step['lane_x'], step['scan_y'], step['scan_yaw'])
        self.legs = self.transfer((m.x, m.y, m.yaw), goal)
        if not self.legs:
            self._change('Parking' if parking else 'Start')
            return
        self.leg_index = 0
        self.local.start_transit(self.legs)
        self.tracker.start(self.legs[0])
        self._change('ReturnPark' if parking else 'ToBay')

    def _empty_step(self, m):
        if min(m.lip_height, m.heel_height) < .04:
            raise RuntimeError('Empty travel ground clearance')
        v, w, done = self._travel(m, self.leg_index)
        if done:
            self.leg_index += 1
            if self.leg_index == len(self.legs):
                self._change('Parking' if self.stage == 'ReturnPark' else 'Start')
            else:
                self.tracker.start(self.legs[self.leg_index])
                self._change(self.stage)
        return v, w

    def _travel(self, m, index=None):
        pose = (m.x, m.y, m.yaw, m.gamma)
        if self.local:
            if index is None:
                index = int(self.stage in ('EnterDock', 'EnterBay'))
            tracks = [(o.x,o.y,o.vx,o.vy,o.radius) for o in m.obstacles]
            decision = self.local.update(m.tick, m.obstacle_tick, pose, m.speed, index, tracks)
            self.legs = self.local.active
            if decision.waiting:
                self.tracker.hold()
                return 0., 0., False
            if decision.replace is not None:
                self.tracker.start(decision.replace)
        through = 0.
        if self.stage == 'EnterDock':
            if not self._room(m):
                raise RuntimeError('Insufficient headroom')
            target = self.coordination.prepare_dock(m)
            if target and m.x < 6.97:
                self._move_axes(m, *target)
            # A slow actuator must still be able to stop short of the gate.
            if m.x < 6.75 or (self.coordination.can_enter(m) and
                              (m.x < 6.93 or self._aligned(m))):
                through = self.coordination.gate_speed
        elif self.stage == 'EnterBay':
            if min(m.lip_height, m.heel_height) < .004:
                raise RuntimeError('Ground clearance on bay return')
            target = self.coordination.prepare_bay(m, self.lanes[self.cycle])
            if target:
                self._move_axes(m, *target)
            through = self.coordination.gate_speed
        return self.tracker.step(pose, m.speed, through=through)

    def _aligned(self, m):
        # Test the rear-axle line at the lift point AND its projection at
        # discharge. A small heading can already point back towards the line.
        lateral = m.y - self.dock_y
        predicted = lateral + (8.70-m.x)*sin(m.yaw)
        # Keep a small convergence margin for the learned fill law's altered
        # payload. The route tracker still enforces lateral, yaw, and gamma
        # limits before this projection is accepted.
        lateral_limit = .15 if self.obf_fill_law else .09
        predicted_limit = .085 if self.obf_fill_law else .065
        yaw_limit = .05 if self.obf_fill_law else .03
        return (abs(m.x-7.) <= .08 and abs(lateral) <= lateral_limit and
                abs(predicted) <= predicted_limit
                and abs(m.yaw) <= yaw_limit and abs(m.gamma) <= .01)

    def _dock(self, m, forward):
        v = w = 0.
        corridor_lateral = .28 if self.obf_fill_law else .18
        corridor_yaw = .25 if self.obf_fill_law else .09
        if abs(m.y-self.dock_y) > corridor_lateral or abs(m.yaw) > corridor_yaw or abs(m.gamma) > .07:
            raise RuntimeError(f'{self.receiver} corridor error')
        limit, taper = .49, 1.6
        if forward:
            dist = 8.70-m.x
            self.coordination.check_over_rim(m)
            self._move_axes(m, *self.coordination.raised)
            if m.x > 8.25 and m.lift < .375:
                raise RuntimeError('Lift lag on approach')
        elif self.stage == 'BackClear':
            self._move_axes(m, *self.coordination.withdrawal(m, self.withdraw_x))
            # Keep the raised floor through the first fresh depth frame.
            if self.coordination.clear_of_rim(m):
                self._change('LowerClear')
            # Keep traction until the corner clears. Retain a short braking
            # reference to the original stop if the bucket still protrudes.
            dist, taper = 7.-m.x, 3.4
            if self.stage == 'LowerClear':
                dist, limit = self.coordination.weigh_x-m.x, .26
        else:
            if not self.coordination.clear_of_rim(m):
                raise RuntimeError('Bucket not clear of rim')
            dist = self.coordination.weigh_x-m.x
            limit = .26
            self._move_axes(m, *CARRY)
        if dist * (1 if forward else -1) > .025:
            v, w = self.tracker.straight(dist, limit, taper, .105, m.y-self.dock_y, m.yaw, m.gamma,
                                         self.ticks == 1 and self.v == 0., precision=True)
            self.dock_rest.reset()
        elif self.dock_rest.update((m.x,m.y,m.yaw), m.speed):
            if forward:
                discharge_yaw = .09 if self.obf_fill_law else pi/60
                if abs(m.y-self.dock_y) > .10 or abs(m.yaw) > discharge_yaw or not self._room(m):
                    raise RuntimeError(f'{self.receiver} alignment or remaining capacity')
                if abs(m.lift-.40) > .0015 or abs(m.curl-.095) > .002:
                    raise RuntimeError(f'{self.receiver} discharge posture')
                self.base = m.hopper_kg
                self._change('Tip')
            elif self.stage == 'BackClear':
                raise RuntimeError('Bucket not clear of rim')
            elif abs(m.lift-CARRY[0]) < .0015 and abs(m.curl-CARRY[1]) < .002:
                self._change('Verify')
        return move(self.v, v, .85), w

    def update(self, m, c):
        self.ticks += 1
        if self.stage in ('Complete','Full'):
            c.hold = c.done = True
            c.stage, c.delivered, c.cycle = self.stage, self.delivered, self.cycle
            c.success = self.stage == 'Complete'
            c.capacity_stop = self.capacity_stop
            return
        self._check(m)
        v = w = 0.
        if self.steps and (m.hopper_kg < -25. or m.free_height < 0.):
            raise RuntimeError('Invalid receiver measurement')
        if self.steps and self.stage == 'Start' and not self._room(m):
            self.capacity_stop = True
            self._change('Prepare')
        if self.stage == 'Start':
            self.entry = None
            if not self._room(m):
                raise RuntimeError(f'{self.receiver} full')
            if abs(m.x-self.lanes[self.cycle-1]) > .20 or abs(m.y+5.58) > .30 or abs(m.yaw-pi/2) > .07:
                raise RuntimeError('Bay scan pose')
            if self.steps:
                self.coordination.dock_y = self.dock_y
            self.fill = self.scoop_factory(self._scoop_lane, m.lift, m.curl)
            self.fill.speed = self.v
            if self.indoor and self.cycle > 1:
                self.fill.follow_grade = True
            self.gain = 0.
            self._change('Scoop')
        if self.stage == 'Prepare':
            # Wait for the suspension and the bucket to settle before moving.
            if self._axes(m, *CARRY) and self.ticks >= 80:
                self.capacity_stop |= not self._room(m)
                choice = None
                if self.skills and not self.capacity_stop:
                    choice = self.skills.authorize(m, self.lanes)
                    self.capacity_stop |= choice == 'FULL'
                if self.capacity_stop or not self.skills or choice == 'HAUL_ONE':
                    self._empty_route(m, self.capacity_stop)
        elif self.stage == 'Review':
            # No work command while waiting. Continue all interlocks and observations.
            if (abs(m.speed) >= .025 or abs(m.lift-CARRY[0]) > .002 or abs(m.curl-CARRY[1]) > .002
                    or abs(m.x-self.coordination.weigh_x) > .10 or abs(m.y-self.dock_y) > .10
                    or abs(m.yaw) > .06 or abs(m.gamma) > .015):
                raise RuntimeError('Lost stationary review pose')
            self._move_axes(m, *CARRY)
            if not self._room(m) and self.delivered < len(self.steps):
                self.capacity_stop = True
                self._empty_route(m, True)
            else:
                skill = self.skills.authorize(m, self.lanes)
                if skill in ('FULL','RETURN_PARK'):
                    self.capacity_stop = skill == 'FULL'
                    self._empty_route(m, True)
                elif skill == 'HAUL_ONE':
                    self._navigate(m, False)
        elif self.stage in ('ToBay', 'ReturnPark'):
            v, w = self._empty_step(m)
        elif self.stage == 'Parking':
            x, y, yaw = PARK
            if (hypot(m.x-x, m.y-y) > .14 or abs(remainder(m.yaw-yaw, tau)) > .06
                    or abs(m.gamma) > .015):
                raise RuntimeError('Parking pose outside tolerance')
            if self.park_rest.update((m.x, m.y, m.yaw), m.speed):
                self._change('Full' if self.capacity_stop else 'Complete')
        elif self.stage == 'Scoop':
            if self.fill.stage == 'Scan' and not self._room(m):
                raise RuntimeError(f'{self.receiver} unavailable before approach')
            if self.steps and self.fill.stage == 'Scan':
                source = self.steps[self.cycle-1]['source']
                toe = m.y + (m.reach + toe_range(m.scan))*sin(m.yaw)
                self.entry = self.planner.refine(m, source, self.lanes[self.cycle-1],
                                                 -12.3 if source == 'S01' else 0., toe)
                factory = self.bite_controls.get(self.steps[self.cycle-1]['material'])
                if factory is None:
                    self.fill.set_entry(self.entry.curl, self.entry.slope)
                else:
                    self.fill.set_entry(self.entry.curl, self.entry.slope, factory(self.entry.slope))
            if self.steps and self.fill.stage == 'Approach' and m.tick % 20 == 0:
                self.planner.monitor(m, self.steps[self.cycle-1]['source'], self.entry)
            v, w, self.lift, self.curl = self.fill.step(m)
            if self.fill.done:
                self.load = self.fill.estimate
                if not self._room(m):
                    raise RuntimeError(f'{self.receiver} unavailable after weighing')
                self._change('Seal')
        elif self.stage == 'Seal':
            if self.steps and self.ticks == 1:
                self.planner.survey(m, self.steps[self.cycle-1]['source'], self.lanes[self.cycle-1])
            if self._axes(m, .070, .112):
                self._navigate(m, True)
        elif self.stage in ('ExitBay','EnterDock','ExitDock','EnterBay'):
            v, w, done = self._travel(m)
            if done:
                if self.stage in ('ExitBay', 'ExitDock'):
                    self.tracker.start(self.legs[1])
                    self._change('EnterDock' if self.stage == 'ExitBay' else 'EnterBay')
                elif self.stage == 'EnterDock':
                    if not self._aligned(m):
                        raise RuntimeError(f'{self.receiver} unstable pre-lift alignment')
                    self._change('Raise')
                else:
                    self.cycle += 1
                    self._change('Start')
        elif self.stage == 'Raise':
            if not self._room(m):
                raise RuntimeError('Insufficient headroom')
            if not self._aligned(m):
                raise RuntimeError(f'{self.receiver} alignment lost during lift')
            rolling = self.v > 0. and 0. < m.speed <= .60
            if self.coordination.can_enter(m) and (rolling or abs(m.speed) < .025):
                self._change('Dock')
                v, w = self._dock(m, True)
            else:
                self._move_axes(m, *self.coordination.raised)
        elif self.stage in ('Dock', 'BackClear', 'LowerClear'):
            v, w = self._dock(m, self.stage == 'Dock')
        elif self.stage == 'Tip':
            self.coordination.check_over_rim(m)
            if abs(m.speed) > .04 or m.free_height < .07:
                raise RuntimeError('Unsafe discharge')
            if self._axes(m, .40, -.14) and self.dwell >= 165:
                self._change('RollBack')
        elif self.stage == 'RollBack':
            self._move_axes(m, *self.coordination.raised)
            if self.coordination.can_withdraw(m):
                self.withdraw_x = m.x
                self._change('BackClear')
        elif self.stage == 'Verify':
            if abs(m.speed) > .025 or abs(m.lift-CARRY[0]) > .002 or abs(m.curl-CARRY[1]) > .002:
                self.window.clear()
            else:
                self.window.append((m.hopper_kg, m.left_n + m.right_n))
            if len(self.window) == 100:
                weights, forces = zip(*self.window)
                self.gain = fmean(weights) - self.base
                if max(weights)-min(weights) < 25.:
                    residual = estimate_kg(fmean(forces))
                    if self.gain < .90*self.load or residual > .05*self.load:
                        raise RuntimeError(f'Unload check: gain {self.gain:.1f}, residual {residual:.1f}')
                    self.delivered += 1
                    if self.skills:
                        self.skills.receipt(self.cycle, self.gain)
                        if self.delivered < len(self.lanes) and not self._room(m):
                            self.capacity_stop = True
                            self._empty_route(m, True)
                        else:
                            self._change('Review')
                    elif self.delivered == len(self.lanes):
                        if self.steps:
                            self._empty_route(m, True)
                        else:
                            self._change('Complete')
                    elif self._room(m):
                        self._navigate(m, False)
                    elif self.steps:
                        self.capacity_stop = True
                        self._empty_route(m, True)
                    else:
                        self._change('Full')
        if not (abs(v) <= 2. and abs(w) <= .30 and -.05 <= self.lift <= .52 and -.15 <= self.curl <= .115):
            raise RuntimeError('Command limits')
        self.v = float(v)
        c.speed, c.rate, c.lift, c.curl = self.v, float(w), float(self.lift), float(self.curl)
        c.cycle, c.delivered = self.cycle, self.delivered
        c.stage = self.fill.stage if self.stage == 'Scoop' else self.stage
        c.done = c.hold = self.stage in ('Complete','Full')
        c.success = self.stage == 'Complete'
        c.capacity_stop = self.capacity_stop
        if self.entry is not None:
            e = self.entry
            c.entry_x, c.entry_y, c.entry_yaw, c.entry_curl = e.x, e.y, e.yaw, e.curl
            c.face_slope, c.face_tick = e.slope, e.tick
        c.request_scan = c.stage == 'Scan'
        c.hopper_gain = float(self.gain)
        if self.fill is not None:
            c.estimate = float(self.fill.estimate)
            c.slip, c.advance = float(self.fill.slip), float(self.fill.advance)
        c.solves, c.error = self.tracker.solves, float(self.tracker.error)
        if self.local:
            c.detour = self.local.detour and self.stage in ('ExitBay','ExitDock','EnterBay','EnterDock')
            c.waiting = self.local.waiting
            c.replans = self.local.replans
        c.ref_x, c.ref_y = map(float, self.tracker.reference[:2])
