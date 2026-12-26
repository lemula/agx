"""Measured travel/implement coordination for the Shantui loader (SI units)."""
from math import pi, sin


class Coordination:
    """Stateless policy. The mission owns transitions and the MPC owns steering."""
    dock_y = -7.8
    rim = 1.45
    face = 12.80
    raised = (.40, .095)
    intermediate = .255
    gate_speed = .45
    rim_exit_x = 7.12
    weigh_x = 6.45
    flat_cut_limit = .71

    def end_flat_cut(self, m, advance, resistance):
        # A loaded, level blade keeps pushing a heap ahead of the bucket.
        # Reserve space for material picked up during braking and rollback.
        return (advance >= self.flat_cut_limit and resistance >= .35
                and m.lift < -.040 and m.curl < -.023)

    def prepare_dock(self, m):
        """Pre-lift on the last bend. Save full extension for verified H03."""
        if (m.x < 4.35 or abs(m.y-self.dock_y) > .50 or abs(m.yaw) > .26 or
                abs(m.gamma) > .34):
            return None
        progress = min(1., (m.x-4.35)/2.65)
        return .070+.216*progress, .112-.017*min(1., 1.6*progress)

    def prepare_bay(self, m, lane):
        """Uncurl and lower together. Keep the blade off the floor on the bend."""
        if (m.y < -7.48 or abs(m.x-lane) > .50 or abs(m.yaw-pi/2) > .26 or
                abs(m.gamma) > .34):
            return None
        progress = min(1., (m.y+7.48)/1.90)
        return .070-.106*progress, .095-.130*progress

    def can_reverse(self, m):
        # Do not pull on a buried blade or shift while the wheels are still driving in.
        return (abs(m.speed) < .035 and abs(m.wheel_speed) < .045 and m.lift >= .028
                and m.curl >= .082 and m.lip_height >= .82 and m.heel_height >= .53)

    def extraction(self, m, distance, start_lift):
        """Keep raising during pull-out. Limit departure speed if the lift lags."""
        if m.heel_height < .46 or m.lip_height < .72 or m.curl < .074:
            raise RuntimeError('Lost breakout clearance')
        # Spread the remaining stroke over the first 1.45 m of actual travel.
        # Use the measured stroke to limit speed, including under heavy load.
        start = max(.036, start_lift)
        progress = min(1., max(0., distance/1.45))
        target = start+(.070-start)*progress
        if distance > .25 and (target-m.lift > .010 or m.curl < .088):
            raise RuntimeError('Lift lag during extraction')
        cap = min(.68, .375+max(0., m.lift-.036)*9.)
        return target, cap

    def can_enter(self, m):
        return (m.lift >= self.intermediate and abs(m.curl-.095) < .004
                and min(m.heel_height, m.lip_height) >= self.rim+.40)

    def check_over_rim(self, m):
        if min(m.lip_height, m.heel_height) < self.rim+.30 or m.lift < .24:
            raise RuntimeError('Insufficient H03 rim clearance')

    def can_withdraw(self, m):
        self.check_over_rim(m)
        # Once the teeth are rotating back above the rim the remaining
        # rollback can overlap withdrawal. Actual emptying is still stationary.
        return m.curl >= -.055 and abs(m.speed) < .025 and m.lip_height > self.rim+.95

    def withdrawal(self, m, start_x):
        self.check_over_rim(m)
        retreat = max(0., start_x-m.x)
        if retreat > .70 and m.curl < .045:
            raise RuntimeError('Rollback lag at H03')
        # Limit descent by actual retreat, not by elapsed time. Hold a raised
        # floor until the bucket, teeth and outside corner have all passed.
        span = max(.01, start_x-self.rim_exit_x)
        drop = (self.raised[0]-self.intermediate)*min(1., retreat/span)
        return self.raised[0]-drop, self.raised[1]

    def clear_of_rim(self, m):
        # Maximum reach through the lowering arc, tooth length and half width.
        corner = m.x+max(5.36, m.reach)+.24+1.20*abs(sin(m.yaw+m.gamma))
        return m.x <= self.rim_exit_x and corner <= self.face-.08 and m.curl >= .09
