"""Lockstep orchestration. The estimator has no access to Unity transforms."""
import csv
import math
import time

import numpy as np

from .inertial import WheelImuEkf
from .ndt import Ndt, deskew
from .placards import inspect
from .recovery import acquire
from .survey import Survey, compose, relative
from .transport import POINT


class Pipeline:
    def __init__(self, ns, mode, prior=None, *, output=None, survey=None, backend=None):
        self.mode = mode
        self.survey = survey or Survey()
        self.ekf = WheelImuEkf()
        self.lio = None
        self.anchor = (0., -5.5, math.pi/2) if prior is None else tuple(prior)
        if len(self.anchor)!=3 or not all(map(math.isfinite,self.anchor)):
            raise ValueError('Invalid map pose prior')
        if mode == 'lio_ndt':
            from .fastlio import FastLio
            self.matcher = Ndt(self.survey)
            self.lio = backend or FastLio(ns)
        elif mode == 'amcl':
            from .amcl import Amcl
            self.matcher = Amcl(self.survey.xy, self.anchor)
        else:
            raise ValueError('Unsupported localizer '+mode)
        self.x, self.y, self.yaw = self.anchor
        self.last_tick = self.last_scan = self.last_lio = None
        self.origin = np.zeros(3)
        self.speed = self.rmse = 0.
        self.inliers = self.recoveries = self.scans = 0
        self.covariance = np.eye(3)
        self.file = None
        if output:
            self.file = open(str(output)+'.localization.csv', 'w', newline='', buffering=1)
            self.log = csv.writer(self.file)
            self.log.writerow('tick,mode,stage,odom_dx,odom_dy,odom_dyaw,wheel_speed,slip_mps,slipping,'
                              'landmarks,coverage,tag_px,recoveries,rmse,inliers,ms'.split(','))

    def close(self):
        if self.lio:
            self.lio.close()
        if self.file:
            self.file.close()

    def _fix(self, seed, motion, xyz, ring, targets, pixels, recovering):
        if self.lio:
            pose = self.matcher.match(xyz, seed, recovering or self.last_scan is None)
        else:
            if recovering:
                self.matcher.reset(seed)
                motion = (0.,0.,0.)
            pose = self.matcher.step(motion, ring)
        count, fraction = self.survey.evidence(targets, pose)
        tag = inspect(pixels, pose) if pixels is not None else None
        if tag and tag[1] > 18:
            raise RuntimeError('Visual landmark contradicts estimate')
        if self.last_scan is None or recovering:
            if count < 2 or fraction < .65:
                raise RuntimeError('Landmarks cannot confirm acquisition')
        elif len(targets)>=12 and fraction<.5:
            raise RuntimeError('Reflector geometry contradicts estimate')
        return tuple(map(float,pose)), count, fraction, tag[1] if tag else -1.

    def update(self, tick, wheel, imu, ring, sweep, pixels, stage):
        started = time.monotonic()
        if tick != (0 if self.last_tick is None else self.last_tick+1):
            raise RuntimeError('Localization tick sequence gap')
        if (tick%10==0) != (sweep is not None) or (sweep is not None and ring is None):
            raise RuntimeError('Missing synchronized localization sweep')
        if (imu.linear_acceleration_covariance[0]<0 or imu.angular_velocity_covariance[0]<0 or
                not all(math.isfinite(v) for v in (imu.angular_velocity.z,imu.linear_acceleration.x,wheel))):
            raise RuntimeError('Missing or invalid wheel/IMU observation')
        gyro = imu.angular_velocity.z
        if self.last_tick is not None:
            self.ekf.step(wheel, gyro, imu.linear_acceleration.x)
        self.last_tick = tick
        native = self.lio.update(tick, imu, sweep) if self.lio else None
        wheel_motion = motion = relative(self.origin, self.ekf.state)
        pose = compose(self.anchor, motion)
        if sweep is not None:
            if self.lio:
                if native is None:
                    raise RuntimeError('Missing FAST-LIO2 odometry')
                motion = relative(self.last_lio, native) if self.last_lio is not None else (0.,0.,0.)
                self.last_lio = native
                pose = compose(self.anchor, motion)
            if (sweep.is_bigendian or sweep.height!=1 or sweep.point_step!=POINT.itemsize or
                    len(sweep.data)!=sweep.width*POINT.itemsize or
                    {f.name:f.offset for f in sweep.fields} !=
                    {k:POINT.fields[k][1] for k in POINT.names[:-1]}):
                raise RuntimeError('Unexpected spinning lidar layout')
            points = np.frombuffer(sweep.data, dtype=POINT)
            xyz = deskew(points, motion, self.ekf.yaws)
            reflectors = xyz[points['intensity']>100.]
            try:
                result = self._fix(pose,motion,xyz,ring,reflectors,pixels,False)
            except RuntimeError:
                # Search independently of a bad prior. Do not let a distant
                # mode silently teleport a moving controller to another bay.
                if self.lio and self.last_scan is not None:
                    # A local odometry discontinuity corrupts both the seed
                    # and scan deskew. Use wheel/gyro timing for this retry.
                    xyz = deskew(points, wheel_motion, self.ekf.yaws)
                    reflectors = xyz[points['intensity']>100.]
                initial = acquire(self.survey,ring,reflectors)
                result = self._fix(initial,motion,xyz,ring,reflectors,pixels,True)
                recovered = True
            else:
                recovered = False
            pose, count, fraction, tag = result
            if self.last_scan is not None:
                delta = relative(self.anchor,pose)
                if math.hypot(*delta[:2]) > .32 or abs(delta[2])>.12:
                    raise RuntimeError('Discontinuous global pose, stop and replan')
                self.ekf.finish_scan(delta,stage in ('Probe','Cut','Fill','Breakout'),wheel)
            self.recoveries += int(recovered)
            self.anchor = pose
            self.origin = self.ekf.state[:3].copy()
            self.rmse, self.inliers = self.matcher.rmse, self.matcher.inliers
            self.covariance = self.matcher.covariance.copy()
            self.last_scan = tick
            self.scans += 1
            if self.file:
                slip = self.ekf.slip
                self.log.writerow((tick,self.mode,stage,*motion,wheel,slip.innovation,int(slip.active),
                                   count,fraction,tag,self.recoveries,self.rmse,self.inliers,
                                   (time.monotonic()-started)*1000))
        self.speed = float(self.ekf.state[3])
        self.x, self.y, self.yaw = map(float,pose)
        return self.x, self.y, self.yaw
