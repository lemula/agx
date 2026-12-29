"""Fault injection without Unity or odometry ground-truth feedback."""
import base64
from math import pi

import numpy as np
import pytest
from sensor_msgs.msg import Imu

from shantui_localization.inertial import WheelImuEkf
from shantui_localization.ndt import Ndt
from shantui_localization.pipeline import Pipeline
from shantui_localization.recovery import acquire
from shantui_localization.survey import Survey, relative
from shantui_localization.transport import cloud_message


def frame(survey, pose):
    """Raycast the survey at mast height with an independent range calculation."""
    x, y, yaw = pose
    a = np.arange(720)*pi/360
    distance = np.full_like(a, 90.)
    power = np.zeros_like(a)
    direction = np.array([np.cos(yaw+a), np.sin(yaw+a)])
    for axis, edge, lo, hi, _, _, tag in survey.faces:
        with np.errstate(divide='ignore',invalid='ignore'):
            s = (edge-pose[axis])/direction[axis]
            u = pose[1-axis]+s*direction[1-axis]
        valid = (s>0)&(s<distance)&(u>=lo)&(u<=hi)
        distance[valid] = s[valid]
        power[valid] = 180. if tag else 20.
    distance += np.random.default_rng(11).normal(0., .004, len(a))
    points = np.column_stack((distance*np.cos(a), distance*np.sin(a),
                              np.zeros_like(a), np.linspace(0.,.1,len(a)),
                              np.zeros_like(a), power)).astype('<f4')
    return distance, points


class Stationary:
    def update(self, tick, imu, sweep):
        return (0.,0.,0.) if sweep is not None else None


@pytest.mark.parametrize('pose', [(0.05,-5.58,pi/2), (-4.2,-12.,.78), (8.,-7.8,.001),
                                   (-12.,-5.,-1.54), (2.5,-3.2,2.5)])
def test_global_without_prior(pose):
    survey = Survey()
    ring, raw = frame(survey,pose)
    seed = acquire(survey,ring,raw[raw[:,5]>100.,:3])
    actual = Ndt(survey).match(raw[:,:3],seed,True)
    np.testing.assert_allclose(relative(actual,pose),np.zeros(3),atol=.002)
    with pytest.raises(RuntimeError,match='landmark'):
        acquire(survey,ring,np.empty((0,3)))


@pytest.mark.parametrize('mode', ['lio_ndt','amcl'])
def test_wrong_prior_and_wheel_spin(mode):
    pose = (.05,-5.58,pi/2)
    wrong = (36.-pose[0],-16.-pose[1],pose[2]-pi)
    survey = Survey()
    ring, raw = frame(survey,pose)
    sweep = cloud_message(base64.b64encode(raw.tobytes()))
    imu = Imu()
    imu.linear_acceleration.z = 9.81
    pipe = Pipeline('/test',mode,wrong,survey=survey,backend=Stationary())
    for tick in range(51):
        spin = .9 if 0 < tick <= 20 else 0.
        scan, msg = (ring,sweep) if tick%10==0 else (None,None)
        estimated = pipe.update(tick,spin,imu,scan,msg,None,'Fill')
        if tick%10==0:
            assert np.linalg.norm(relative(pose,estimated)) < .004
        if tick==10:
            assert pipe.ekf.slip.active and abs(pipe.speed)<.05
    assert pipe.recoveries == 1
    assert pipe.ekf.slip.events==1 and not pipe.ekf.slip.active
    with pytest.raises(RuntimeError,match='sequence'):
        pipe.update(52,0.,imu,None,None,None,'Reverse')


def test_degenerate_geometry_and_timing():
    survey = Survey()
    ring,raw = frame(survey,(0.,-5.5,pi/2))
    with pytest.raises(RuntimeError):
        acquire(survey,ring[:80],raw[:0,:3])
    with pytest.raises(RuntimeError):
        Ndt(survey).match(raw[:25,:3],(0.,-5.5,pi/2))
    raw[-1,3]=0.
    with pytest.raises(RuntimeError,match='packet'):
        cloud_message(base64.b64encode(raw.tobytes()))


def test_reverse_wheel_spin_and_change_direction():
    ekf = WheelImuEkf()
    for _ in range(10):
        ekf.step(-.8,.01,0.)
    ekf.finish_scan((-.03,0.,.001),True,-.8)
    assert ekf.slip.active and ekf.slip.correct(-.8)==pytest.approx(-.30)
    assert ekf.slip.correct(.2)==.2 and ekf.slip.correct(0.)==0.
    assert np.linalg.eigvalsh(ekf.cov).min() > 0.


def test_midcycle_odometry_reset_and_ambiguous_map():
    class Reset:
        def update(self,tick,imu,sweep):
            if sweep is not None:
                return (0.,0.,0.) if not tick else (8.,5.,.4)

    pose = (.05,-5.58,pi/2)
    survey = Survey()
    ring, raw = frame(survey,pose)
    msg = cloud_message(base64.b64encode(raw.tobytes()))
    pipe = Pipeline('/test','lio_ndt',pose,survey=survey,backend=Reset())
    imu = Imu()
    for tick in range(21):
        scan, cloud = (ring,msg) if tick%10==0 else (None,None)
        estimate = pipe.update(tick,0.,imu,scan,cloud,None,'Weigh')
        assert np.linalg.norm(relative(pose,estimate)) < .003
    assert pipe.recoveries==1
    # No unique landmark evidence at startup must never release the controller.
    raw[:,5]=20.
    empty = cloud_message(base64.b64encode(raw.tobytes()))
    pipe = Pipeline('/test','lio_ndt',pose,survey=survey,backend=Reset())
    with pytest.raises(RuntimeError,match='landmark'):
        pipe.update(0,0.,imu,ring,empty,None,'Start')
    assert pipe.last_scan is None


def test_clock_and_imu_faults():
    pipe = Pipeline('/test','amcl')
    with pytest.raises(RuntimeError,match='synchronized'):
        pipe.update(0,0.,Imu(),None,None,None,'Start')
    imu = Imu()
    imu.linear_acceleration_covariance[0] = -1.
    with pytest.raises(RuntimeError,match='IMU'):
        pipe.update(0,0.,imu,[],object(),None,'Start')
