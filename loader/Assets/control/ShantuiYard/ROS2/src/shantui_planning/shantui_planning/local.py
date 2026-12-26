"""Short-range V-cycle replanning in the surveyed transfer aisle, in SI.

The global legs never change. A back-up and its forward approach are one local
manoeuvre: they must share a pose at zero speed and end on the original line.
This module only consumes tracks, poses and paths. No ROS or simulator imports.
"""
from dataclasses import dataclass

import numpy as np

from . import ACCEL, APPROACH_BRAKE, BRAKE, CRUISE, GATE_RUN, Leg, plan


@dataclass(frozen=True)
class Decision:
    replace: Leg | None = None
    waiting: bool = False


def nearest(leg, pose):
    d = leg.states[:, :2] - pose[:2]
    return int(np.argmin(d[:, 0]**2 + d[:, 1]**2))


def tail(leg, i):
    return Leg(leg.s[i:] - leg.s[i], leg.states[i:], leg.forward, leg.speed_limit)


def arrival(s, length, speed, forward=False, through=0., speed_limit=CRUISE):
    """Estimate time along the sampled manoeuvre, stopping only at a cusp or hold."""
    v, a, b = speed_limit, ACCEL, APPROACH_BRAKE if forward else BRAKE
    if forward and through:
        # Integrate the same approach envelope used by LPV on the 10 cm grid.
        distance = np.r_[0., s]
        cap = np.sqrt(through**2+2*b*np.maximum(0., length-distance-GATE_RUN))
        velocity = np.minimum(v, np.minimum(cap, np.sqrt(speed**2+2*a*distance)))
        return np.cumsum(2*np.diff(distance)/np.maximum(.01, velocity[:-1]+velocity[1:]))
    # At the final few centimetres measured speed can exceed the reference
    # braking envelope. Keep predicted times nonnegative even at the last pose.
    speed = min(abs(speed), v, np.sqrt(2.*b*length))
    peak = min(v, np.sqrt((2.*length+speed**2/a)/(1/a+1/b)))
    up = max(0., (peak**2-speed**2)/(2*a))
    down = min(length, peak**2/(2*b))
    end = (peak-speed)/a + max(0., length-up-down)/max(.01, peak) + peak/b
    return np.where(s < up, (np.sqrt(speed**2+2*a*s)-speed)/a,
                    np.where(s >= length-down, end-np.sqrt(2*np.maximum(0., length-s)/b),
                             (peak-speed)/a+(s-up)/max(.01, peak)))


def margin(poses, time, tracks, velocity=None):
    """Signed clearance of predicted circles from both articulated boxes."""
    x, y, yaw, g = poses.T
    c, s, cg, sg = np.cos(yaw), np.sin(yaw), np.cos(g), np.sin(g)
    # Include sampling, tracking uncertainty and growing extrapolation error.
    pad = .23 + .035*time
    # A stopped machine needs a braking corridor before it accelerates again.
    # Mirror the raw point-cloud guard at each predicted speed and articulation.
    back = ahead = back_side = front_side = 0.
    if velocity is not None:
        stop = .20*abs(velocity) + velocity**2/1.8
        turn = np.minimum(.65, abs(sg)*(.65+stop))
        ahead, back = stop*(velocity > 0), stop*(velocity < 0)
        front_side, back_side = turn*(velocity >= 0), turn*(velocity < 0)
    best = float('inf')
    for ox, oy, vx, vy, radius in tracks:
        dx = ox+vx*time-x
        dy = oy+vy*time-y
        f, l = c*dx+s*dy, c*dy-s*dx
        u, w = cg*(f-1.48)+sg*l, cg*l-sg*(f-1.48)
        rear = np.hypot(np.maximum(0., np.abs(f+.17+back*.5)-1.93-back*.5),
                        np.maximum(0., abs(l)-1.48-back_side))
        front = np.hypot(np.maximum(0., np.abs(u-1.74-ahead*.5)-2.02-ahead*.5),
                         np.maximum(0., abs(w)-1.48-front_side))
        best = min(best, float(np.min(np.minimum(rear, front)-radius-pad)))
    return best


def predict(legs, index, start, speed, tracks, through=0., *, restarting=False):
    """Sample the remaining path to 11 s ahead, including the reversing dwell."""
    offset = 0.
    best = float('inf')
    for leg in legs[index:]:
        length = leg.s[-1] - leg.s[start]
        idx = np.r_[np.arange(start, len(leg.s)-1, 10), len(leg.s)-1]
        t = offset + arrival(leg.s[idx]-leg.s[start], length, speed, leg.forward, through, leg.speed_limit)
        valid = t <= 11.
        if not valid.any():
            break
        velocity = None
        if restarting:
            d = leg.s[idx[valid]]-leg.s[start]
            brake = APPROACH_BRAKE if leg.forward else BRAKE
            end = through if leg.forward else 0.
            v = np.minimum(leg.speed_limit, np.sqrt(speed**2 + 2*ACCEL*d))
            velocity = (1 if leg.forward else -1)*np.minimum(v, np.sqrt(end**2+2*brake*(length-d)))
        best = min(best, margin(leg.states[idx[valid]], t[valid], tracks, velocity))
        offset = t[-1]+.25
        speed = start = 0
    return best


def lattice(outbound, entry_z, lane, dock_y=-7.8):
    """Vary both the reversing angle and radius. Endpoints are fixed."""
    for peak in (.35, .31, .27):
        for split in np.arange(.30, 1.11, .04):
            try:
                pair = plan(outbound, entry_z, lane, dock_y=dock_y, split=split, peak=peak)
            except ValueError:
                continue  # infeasible runway or yard boundary
            yield pair


def compatible(a, b):
    # Only branch from a common kinematic prefix or merge onto a common suffix.
    return (np.linalg.norm(a[:2]-b[:2]) < .023 and
            abs(a[2]-b[2]) < .007 and abs(a[3]-b[3]) < .008)


def straight_run(leg):
    """Actual length available to align both frames after steering unwinds."""
    bent = np.flatnonzero(np.abs(leg.states[:, 3]) > .001)
    if not len(bent):
        return leg.s[-1]
    return leg.s[-1] - leg.s[min(len(leg.s)-1, bent[-1]+1)]


def speed_hypotheses(tracks):
    """Bound the effect of velocity-filter lag when ranking a new branch."""
    samples = list(tracks)
    for x, y, vx, vy, radius in tracks:
        speed = np.hypot(vx, vy)
        if speed > .065:
            change = min(.12/speed, 1.)
            for factor in (1.-change, 1.+change):
                samples.append((x, y, factor*vx, factor*vy, radius))
    return samples


class LocalPlanner:
    """Keep a safe branch until it rejoins the global approach. Retry when blocked."""
    def __init__(self, generate=lattice, *, through=0.):
        self.generate = generate
        self.through = through
        self.replans = 0
        self.detour = self.waiting = False

    def start_transit(self, reference):
        """Arbitrary stopped legs use prediction and yield, never a V-cycle splice."""
        self.reference = self.active = reference
        self.params = None
        self.detour = self.waiting = False
        self.last = self.blocked = None
        self.safe_frames = 0

    def start(self, reference, outbound, entry_z, lane):
        self.reference = self.active = reference
        self.candidates = None
        self.params = outbound, entry_z, lane
        # Replan to/from the same hopper even on a cross-bay return.
        dock = reference[1].states[-1] if outbound else reference[0].states[0]
        if dock[1] != -7.8:
            self.params += (dock[1],)
        self.detour = self.waiting = False
        self.last = self.blocked = None
        self.safe_frames = 0

    def _alternative(self, pose, speed, tracks, anchor):
        if self.candidates is None:
            self.candidates = list(self.generate(*self.params))
        best = None
        scenarios = speed_hypotheses(tracks)
        for pair in [self.reference] + self.candidates:
            i = nearest(pair[0], pose)
            if not compatible(anchor, pair[0].states[i]):
                continue
            gap = predict(pair, 0, i, speed, tracks, self.through, restarting=self.waiting)
            if gap < .16:
                continue
            # Leave room for the rear axle to settle after the turn. Never
            # trade the minimum predicted gap for a longer final straight.
            runway = straight_run(pair[1])
            if runway < 1.10:
                continue
            if len(scenarios) > len(tracks):
                gap = min(gap, predict(pair, 0, i, speed, scenarios[len(tracks):], self.through))
            delta = pair[0].states[-1,:2]-self.reference[0].states[-1,:2]
            cost = (.12*np.linalg.norm(delta) + .04*sum(l.s[-1] for l in pair)
                    + .24*max(0., 2.4-runway)
                    # Reserve room for a moving pallet's velocity estimate
                    # to converge before the last common branch is passed.
                    - min(1.60, gap))
            if best is None or cost < best[0]:
                best = cost, pair, i
        return best

    def update(self, tick, stamp, pose, speed, leg_index, obstacles):
        if not 0 <= tick-stamp <= 15 or (self.last is not None and stamp < self.last):
            raise RuntimeError('Stale obstacle tracks')
        if stamp == self.last:
            return Decision(waiting=self.waiting)
        self.last = stamp
        tracks = np.asarray(obstacles, dtype=float).reshape(-1,5)
        if not np.isfinite(tracks).all() or np.any(tracks[:,4] <= 0.):
            raise RuntimeError('Invalid obstacle tracks')
        # A change of travel stage can fall between two lidar exposures.
        if tick != stamp:
            tracks = tracks.copy()
            tracks[:, :2] += tracks[:, 2:4]*((tick-stamp)*.01)
        leg = self.active[leg_index]
        i = nearest(leg, pose)
        anchor = leg.states[i]
        replace = None
        if self.detour and leg_index == 1:
            target = self.reference[1]
            j = nearest(target, anchor)
            if (target.s[-1]-target.s[j] > .25 and compatible(anchor, target.states[j])
                    and np.linalg.norm(pose[:2]-target.states[j,:2]) < .09
                    and abs(pose[2]-target.states[j,2]) < .035 and abs(pose[3]) < .045
                    and abs(anchor[3]) < .001 and abs(target.states[j,3]) < .001):
                self.active = self.reference
                self.detour = False
                replace = tail(target, j)
                i, leg = j, target

        gate = self.through if self.params is not None else 0.
        gap = (predict(self.active, leg_index, i, speed, tracks, gate, restarting=self.waiting)
               if len(tracks) else np.inf)
        # Before steering, a detour can still switch to a wider common branch.
        # Reconsider it while velocity estimates settle after leaving the pile.
        early = self.detour and leg_index == 0 and abs(anchor[3]) < .001
        if gap < (.14 if self.waiting else .10 if early else 0.):
            alt = self._alternative(pose, speed, tracks, anchor) if leg_index == 0 and self.params else None
            if alt is not None:
                _, self.active, i = alt
                self.detour = self.active is not self.reference
                self.replans += 1
                leg = self.active[0]
                replace = tail(leg, i)
            elif self.waiting or gap < 0.:
                if not self.waiting:
                    self.blocked = tick
                self.safe_frames = 0
                self.waiting = True
                if tick-self.blocked > 800:
                    raise RuntimeError('Transfer corridor blocked')
                return Decision(waiting=True)

        if self.waiting:
            self.safe_frames += 1
            if self.safe_frames < 3 or abs(speed) >= .025:
                return Decision(waiting=True)
            self.waiting = False
            replace = tail(leg, i)
        return Decision(replace)
