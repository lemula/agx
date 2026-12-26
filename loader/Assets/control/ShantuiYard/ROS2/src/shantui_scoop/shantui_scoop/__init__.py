"""One 100 Hz loading cycle, from blade lowering to stationary weighing."""
from collections import deque
from math import isfinite
from statistics import median
from shantui_perception import SandSensor, estimate_kg, toe_range
from .coordination import Coordination

DT = .01
CUT = (-.048, -.035)
CARRY = (.070, .095)


def clip(x, low=0., high=1.):
    return max(low, min(x, high))


def move(x, target, rate):
    return x + clip(target - x, -rate * DT, rate * DT)


def admittance(advance, resistance, slip, stalled, filling):
    """Return engagement flag and feed, lift and curl speeds (m/s)."""
    engage = (filling or (advance > .30 and resistance > .12) or advance > .43
              or resistance > .55 or slip > .25 or stalled)
    gate = clip((advance - .18) / .25)
    lift = .015 + .027 * clip(1.35 * (resistance - .12))
    curl = .022 + .044 * clip(1.40 * (resistance - .16))
    if slip > .25 or stalled:
        lift, gate = .052, 1.
    feed = .42 * clip(1. - .42 * max(0., resistance - .67) - 1.65 * max(0., slip - .09))
    return engage, feed, lift, curl * gate


class Scoop:
    """Compose a travel tracker and interchangeable force-feedback policy."""

    def __init__(self, travel, lift=0., curl=0., law=admittance, sensor=None, *,
                 max_advance=1.39, coordination=None):
        if not 0.80 <= max_advance <= 1.39:
            raise ValueError("Invalid bite depth limit")
        self.max_advance = max_advance
        self.coordination = coordination or Coordination()
        self.travel, self.law = travel, law
        if hasattr(self.law, 'reset'):
            self.law.reset()
        self.sensor = sensor if sensor is not None else SandSensor()
        self.lift, self.curl = lift, curl
        self.stage, self.done = 'Lower', False
        self.follow_grade = False
        self.entry_curl = self.control = None
        self.recut = False
        self.elapsed = self.ticks = self.dwell = self.overload = self.stall = 0
        self.advance = self.estimate = self.slip = self.force = self.resistance = 0.
        self.speed = self.position = self.tare = self.weight_sum = 0.
        self.samples = 0
        self.tare_window = deque(maxlen=55)

    def _change(self, stage):
        self.stage = stage
        self.ticks = self.dwell = self.stall = 0

    def _stable(self, ok, samples):
        self.dwell = self.dwell + 1 if ok else 0
        return self.dwell >= samples

    def _axes(self, m, posture, lift_rate=.09, curl_rate=.14):
        # Avoid integrating further ahead when the cylinders hit their force limit.
        self.lift = move(clip(self.lift, m.lift-.009, m.lift+.009), posture[0], lift_rate)
        self.curl = move(clip(self.curl, m.curl-.015, m.curl+.015), posture[1], curl_rate)

    @staticmethod
    def _at(m, posture):
        return abs(m.lift-posture[0]) < .001 and abs(m.curl-posture[1]) < .0015

    def _track(self, m, remaining, limit, taper, minimum):
        # Lower -> Scan -> Approach is one lane. Reset the slew limiter only
        # on an initial start from rest or when actually reversing.
        start = self.ticks == 1 and (self.stage == 'Reverse' or
                                    (self.stage == 'Lower' and self.speed == 0.))
        v, w = self.travel(m, remaining, limit, taper, minimum, start)
        if not isfinite(v+w) or v * remaining < 0.:
            raise RuntimeError("Unsafe travel command")
        cap = min(limit, max(minimum, abs(remaining) * taper))
        return clip(v, -cap, cap), clip(w, -.08, .08)

    def _observe(self, m):
        self.elapsed += 1
        self.ticks += 1
        self.force, self.slip = self.sensor.update(m)
        self.position += m.speed * DT
        self.lip = self.position + m.reach
        fraction = clip((m.lift - CUT[0]) / (CARRY[0] - CUT[0]))
        unloaded = self.tare + fraction * (46780. - self.tare)
        self.resistance = clip((self.force - unloaded) / 110000.)
        hard = max(abs(m.left_n), abs(m.right_n)) > 105000. or abs(m.curl_n) > 109000.
        self.overload = self.overload + 1 if hard else 0
        overload_limit = getattr(self.law, 'overload_limit', 25)
        if self.overload > overload_limit or abs(m.split) > .005:
            raise RuntimeError("Cylinder overload or lift mismatch")
        if abs(m.gamma) > .09:
            raise RuntimeError("Lost straight-line alignment")
        if self.ticks > 1700:
            raise RuntimeError("Time limit in " + self.stage)
        if (self.elapsed > 100 or abs(m.speed) > .025) and min(m.lip_height, m.heel_height) < .004:
            raise RuntimeError("Ground clearance")

    def _fill(self, m):
        self.advance = max(self.advance, self.lip - self.contact_lip)
        if self.elapsed - self.progress_time > 40:
            self.stall = self.stall + self.elapsed - self.progress_time if (
                self.position - self.progress_at < .025) else 0
            self.progress_time, self.progress_at = self.elapsed, self.position
        if self.stall > 125:
            raise RuntimeError("Stalled during loading")
        if hasattr(self.law, 'observe'):
            self.law.observe(m, self)
        engage, feed, lift, curl = self.law(self.advance, self.resistance, self.slip,
                                            self.stall > 0, self.stage == 'Fill')
        if self.control:
            engage, feed, lift, curl = self.control.limit(self.advance, (engage, feed, lift, curl))
        elif self.recut and self.law is admittance:
            # A steep recessed face engages the wheels later in the bite.
            # Relieve horizontal thrust before the tyres reach the old toe.
            engage |= self.advance >= .12
            if self.advance < .60 and self.slip < .16:
                feed = min(.62, feed+.20*clip((.60-self.advance)/.20))
                lift = max(.032, lift)
                curl = max(.028, curl)
        if not isfinite(feed + lift + curl):
            raise RuntimeError("Invalid fill rates")
        if self.stage == 'Cut' and engage:
            self._change('Fill')
        if (getattr(self.law, 'request_breakout', False) or
                self.coordination.end_flat_cut(m, self.advance, self.resistance)):
            self._change('Breakout')
            return 0.
        if self.stage == 'Cut' and self.advance > .80:
            raise RuntimeError("Fill not engaged")
        if self.stage == 'Fill':
            self._axes(m, CARRY, clip(lift, 0., .09), clip(curl, 0., .14))
            if self.advance > self.max_advance or self.position - self.contact_rear > 1.33 or m.curl > .089:
                self._change('Breakout')
                return 0.
        return clip(feed, 0., .62 if self.recut else .45)

    def set_entry(self, stroke, slope=.66, control=None):
        if self.stage != 'Scan' or not -.0365 <= stroke <= -.032:
            raise RuntimeError('Invalid tilt stroke for pile entry')
        self.entry_curl, self.control = stroke, control
        self.recut = slope >= .74

    def _clearance(self, m, gap):
        # A rear tyre crossing a loose grain pitches the lip down. Raise
        # during transfer and follow measured height back to the low cut.
        target = .047 + .103 * clip((gap-.27)/.75)
        error = target - min(m.lip_height, m.heel_height)
        correction = clip(error * 1.45, -.055, .085)
        self.lift = clip(self.lift + DT * correction, CUT[0], -.018)

    def step(self, m):
        if self.done:
            return (0., 0., *CARRY)
        self._observe(m)
        if self.control and self.stage in ('Probe', 'Cut', 'Fill'):
            self.control.observe(m, self.slip)
        v, w = 0., clip(-2. * m.gamma, -.08, .08)
        if self.stage == 'Lower':
            self._axes(m, CUT)
            # The first 0.8 m of the entry lane is reserved for blade setup.
            # Brake inside it if the cylinders lag, never probe without a scan.
            remaining = .80-self.position
            if remaining > .025:
                v, w = self._track(m, remaining, self.coordination.gate_speed, 2., .08)
            # Discard transient wheel slip instead of restarting the entire
            # tare interval on every disturbed wheel-speed sample.
            if not self._at(m, CUT):
                self.tare_window.clear()
            else:
                steady = abs(m.speed-self.speed) < .06 and self.slip < .20
                self.tare_window.append(self.force if steady else None)
            valid = [f for f in self.tare_window if f is not None]
            if len(self.tare_window) == self.tare_window.maxlen and len(valid) >= 30:
                if m.lip_height > .11 or abs(m.heel_height - m.lip_height) > .04:
                    raise RuntimeError("Cutting posture out of tolerance")
                self.tare = median(valid)
                self._change('Scan')
        elif self.stage == 'Scan':
            self.scan_distance = toe_range(m.scan)
            self.toe = self.lip + self.scan_distance
            v, w = self._track(m, self.scan_distance, .83, .7, .41)
            self._change('Approach')
        elif self.stage == 'Approach':
            if self.entry_curl is not None:
                self.curl = move(self.curl, self.entry_curl, .035)
            gap = self.toe - self.lip
            if self.follow_grade:
                self._clearance(m, gap)
            v, w = self._track(m, gap, .83, .7, .41)
            if self.recut and gap < 1.1:
                v = max(v, self.control.probe_speed if self.control else .62)
            if gap < .78:
                self._change('Probe')
        elif self.stage == 'Probe':
            if self.follow_grade:
                self._clearance(m, self.toe-self.lip)
            v = self.control.probe(self.lip-self.toe) if self.control else (.62 if self.recut else .41)
            # A wheel crossing spilled grains can produce an early load spike.
            # Require both the lidar toe band and sustained contact, with
            # a separate stop for large resistance before the expected face.
            early = self.lip < self.toe - .11
            if early and (self.force > self.tare + 42000. or self.slip > .65):
                raise RuntimeError("Unexpected resistance before the measured pile")
            at_face = not early if self.entry_curl is None else self.lip >= self.toe
            if self._stable(at_face and (self.force > self.tare + 4400. or self.slip > .2), 8):
                if abs(self.lip - self.toe) > .82:
                    raise RuntimeError("Contact outside scanned face")
                if self.control:
                    self.control.contact(self.lip-self.toe)
                self.contact_lip, self.contact_rear = self.lip, self.position
                self.progress_time, self.progress_at = self.elapsed, self.position
                self._change('Cut')
            elif self.lip > self.toe + .86:
                raise RuntimeError("No contact after probe")
        elif self.stage in ('Cut', 'Fill'):
            v = self._fill(m)
        elif self.stage == 'Breakout':
            self.advance = max(self.advance, self.lip - self.contact_lip)
            self._axes(m, CARRY, .046, .075)
            if self._stable(self.coordination.can_reverse(m) and abs(self.speed) < .03, 4):
                self.pullout = self.position
                self.pullout_lift = self.lift
                self._change('Reverse')
        elif self.stage == 'Reverse':
            target, cap = self.coordination.extraction(m, self.pullout-self.position, self.pullout_lift)
            self._axes(m, (target, CARRY[1]), .029, .075)
            remaining = self.contact_rear - self.position - 1.75
            if remaining < 0:
                v, w = self._track(m, remaining, cap, 1.9, .16)
            elif self._stable(self._at(m, CARRY) and abs(m.speed) < .025
                              and abs(m.wheel_speed) < .045, 12):
                self._change('Weigh')
        elif self.stage == 'Weigh':
            if not self._at(m, CARRY) or abs(m.speed) > .025:
                self.dwell = self.samples = 0
                self.weight_sum = self.estimate = 0.
            elif self._stable(True, 49):
                self.weight_sum += self.force
                self.samples += 1
                self.estimate = estimate_kg(self.weight_sum / self.samples)
                if self.samples >= 100:
                    if self.estimate < 600.:
                        raise RuntimeError("Insufficient load from lift-force estimate")
                    self.done = True
        else:
            raise RuntimeError("Unknown scoop state")
        self.speed = move(self.speed, v, 1.2)
        return self.speed, w, self.lift, self.curl
