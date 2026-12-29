"""Empty-bucket excitation in the isolated simulator. Never imported by a live driver."""
from math import pi, remainder


# IDs, profiles and delays are fixed before observing errors. All samples from
# a trajectory stay on one side of the fit / scale / test boundary.
def experiments():
    cases = {}
    for i, role in enumerate(['fit']*8 + ['scale']*3 + ['test']*3):
        cases[f'e{i:02}'] = (role, i, 0)
    # Matched held-out controls use the same seed, excitation and initial pose.
    for index in (11, 12):
        for delay in (5, 10):
            cases[f'd{index:02}t{delay:02}'] = ('delay', index, delay)
    return cases


def program(index):
    """Continuous, absolute SI setpoints. No phases are driven by future feedback."""
    if not 0 <= index < 14:
        raise ValueError('Unknown excitation')
    # Vary acceleration, signed turn, implement velocities, and the depth
    # and height of the two quasi-static support poses across full sessions.
    u = ((index * 5) % 13) / 12.
    z = ((index * 7 + 2) % 13) / 12.
    sign = (-1. if index % 2 else 1.)
    cruise = .88 + .47*u
    turn = .13 + .135*z
    low = (-.048 + .016 * (index % 4) / 3., -.035 + .013 * (index % 4) / 3.)
    carry = (.070, .095)
    high = (.40 - .048 * (index % 3) / 2., .095)
    tip = (high[0], -.14 + .025*z)
    target = (0., 0., 0., 0.)
    rows = []

    def segment(duration, speed, rate, pose):
        nonlocal target
        end = (speed, rate, *pose)
        ticks = int(round(duration * 100))
        for k in range(1, ticks+1):
            rows.append(tuple(a + (b-a)*(k/ticks) for a, b in zip(target, end)))
        target = end

    # Initial suspension settling, then an empty analogue of approach and scoop.
    segment(.65, 0., 0., (0., 0.))
    segment(1.0 + .35*z, 0., 0., carry)
    segment(.55, 0., 0., carry)
    segment(1.50 + .48*u, 0., 0., low)
    segment(.60, 0., 0., low)
    v = .34 + .18*z
    segment(.50 + .35*u, v, 0., low)
    segment(1.50, v, 0., low)
    segment(1.3 + .4*u, v, 0., (.004, .042))
    segment(.72, 0., 0., (.030, .078))
    segment(.77, 0., 0., carry)
    segment(.55, 0., 0., carry)

    def turn_leg(direction, side):
        omega = side * turn
        velocity = direction * cruise
        # Integrate a trapezoidal angular rate to a modest articulated pose
        # then recenter. Come to a full stop before every direction reversal.
        segment(.25, .15*velocity, omega, carry)
        segment(.85, .75*velocity, omega, carry)
        segment(.25, .85*velocity, 0., carry)
        segment(.40 + .40*z, velocity, 0., carry)
        segment(.25, velocity, -omega, carry)
        segment(.85, .47*velocity, -omega, carry)
        segment(.25, .33*velocity, 0., carry)
        segment(.70, 0., 0., carry)
        segment(.65, 0., 0., carry)

    turn_leg(-1., sign)
    turn_leg(1., sign)
    segment(.75, .40, 0., carry)
    segment(1.60 + .5*u, .40, 0., (.20, .095))
    segment(1.20, .40, 0., (.29, .095))
    segment(.70, 0., 0., (.337, .095))
    segment(.90 + .5*z, 0., 0., high)
    segment(.60, 0., 0., high)
    segment(2.10 + .60*u, 0., 0., tip)
    segment(1.0, 0., 0., tip)
    segment(2.10 + .60*z, 0., 0., high)
    segment(.60, 0., 0., high)
    segment(.62, -.41, 0., high)
    segment(1.75 + .4*z, -.41, 0., (.26, .095))
    segment(1.40, -.41, 0., (.15, .095))
    segment(.53, 0., 0., (.114, .095))
    segment(1.0, 0., 0., carry)
    segment(1.5, 0., 0., carry)
    return rows


class EmptyMotion:
    """ROS simulation callback with its own bounded envelope. Cannot credit a delivery."""
    def __init__(self, base, name):
        _, index, delay = experiments()[name]
        self.profile = program(index)
        self.offset = delay
        self.base = base
        self.skills = self.entry = None
        self.cycle, self.delivered = 1, 0
        self.lanes, self.dock_y = base.lanes, base.dock_y
        self.receiver = base.receiver
        self.request = None
        self.rest = 0

    def update(self, m, c):
        # Retain ordinary actuator/permission checks. Both first and last
        # commands are at rest. No traction until the bucket is near its setpoint.
        self.base._check(m)
        if not (-17 < m.x < -2 and -18 < m.y < -8 and
                abs(remainder(m.yaw, 2*pi)) < .65 and abs(m.gamma) < .39 and
                min(m.lip_height, m.heel_height) > .012 and
                abs(m.speed) < 1.60 and abs(m.wheel_speed) < 1.80):
            raise RuntimeError('Empty calibration outside aisle, speed or clearance guard')
        if abs(m.speed) < .025 and abs(m.wheel_speed) < .035:
            self.rest += 1
        else:
            self.rest = 0
        c.cycle = 1
        t = m.tick
        if t == len(self.profile):
            if self.rest < 50:
                raise RuntimeError('Empty calibration did not settle')
            c.stage, c.done, c.hold = 'EmptyComplete', True, True
            self.request = None
            return
        self.request = self.profile[t]
        v, w, lift, curl = self.profile[max(0, t-self.offset)]
        if (abs(m.lift-lift) > .009 or abs(m.curl-curl) > .014 or
                (abs(v) > .06 and (v*m.speed < -.01 or v*m.wheel_speed < -.01))):
            raise RuntimeError('Empty calibration servo lag or illegal reversal')
        c.speed, c.rate, c.lift, c.curl = v, w, lift, curl
        c.hold, c.stage = False, 'EmptyMotion'
