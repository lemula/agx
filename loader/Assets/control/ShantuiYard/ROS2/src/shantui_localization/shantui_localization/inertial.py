"""Continuous odometry and independent travel disagreement monitor."""
import math
import numpy as np


class SlipMonitor:
    def __init__(self):
        self.distance = self.bias = self.innovation = 0.
        self.active = False
        self.events = self.samples = self._clean = 0

    def observe(self, advance, interval, digging):
        """Compare wheel travel and displacement along the mid-heading."""
        self.innovation = (self.distance-advance)/interval
        speed = self.distance/interval
        self.distance = 0.
        limit = max(.055 if digging else .10, .14*abs(speed))
        spinning = self.innovation*speed > 0 and abs(self.innovation) > limit
        if spinning:
            self.events += int(not self.active)
            self.active = True
            self._clean = 0
        else:
            self._clean += 1
            if self._clean >= 2:
                self.active = False
        self.samples += int(self.active)
        self.bias = self.innovation if self.innovation*speed > 0 and abs(self.innovation) > .025 else 0.

    def correct(self, wheel):
        if self.bias*wheel <= 0:
            return wheel
        return math.copysign(max(0., abs(wheel)-abs(self.bias)), wheel)


class WheelImuEkf:
    """100 Hz error propagation for (x,y,heading,v) in a continuous odom frame."""
    dt = .01

    def __init__(self):
        self.state = np.zeros(4)
        self.cov = np.diag([1e-6,1e-6,1e-7,.01])
        self.slip = SlipMonitor()
        self.yaws = [0.]

    def step(self, speed, gyro, acceleration):
        if (not all(map(math.isfinite, (speed,gyro,acceleration))) or abs(speed)>=10 or
                abs(gyro)>=3 or abs(acceleration)>120):
            raise RuntimeError('Invalid inertial or wheel input')
        self.slip.distance += speed*self.dt
        self.yaws.append(self.yaws[-1]+gyro*self.dt)
        x,y,a,v = self.state
        mid = a+.5*gyro*self.dt
        c, s = math.cos(mid), math.sin(mid)
        travel = (v+.5*acceleration*self.dt)*self.dt
        self.state[:] = x+c*travel, y+s*travel, a+gyro*self.dt, v+acceleration*self.dt
        f = np.eye(4)
        f[0,2], f[1,2] = -s*travel, c*travel
        f[0,3], f[1,3] = self.dt*c, self.dt*s
        self.cov = f @ self.cov @ f.T + np.diag([1e-7,1e-7,1e-9,.018**2])
        # A spinning wheel is a much noisier forward-speed measurement.
        self.speed_update(self.slip.correct(speed), .13 if self.slip.active else .006)

    def speed_update(self, value, std):
        gain = self.cov[:,3]/(self.cov[3,3]+std**2)
        self.state += gain*(value-self.state[3])
        self.cov -= np.outer(gain,self.cov[3])

    def finish_scan(self, motion, digging, wheel):
        du,dv,turn = motion
        dt = self.dt*(len(self.yaws)-1)
        if dt:
            advance = du*math.cos(turn/2)+dv*math.sin(turn/2)
            was_slipping = self.slip.active
            self.slip.observe(advance,dt,digging)
            if self.slip.active:
                # Undo overconfidence from the just-invalidated wheel samples.
                if not was_slipping:
                    self.cov[3,3] += self.slip.innovation**2
                self.speed_update(self.slip.correct(wheel), .009)
        self.yaws = [0.]
