"""Exercise the external perception entry with synthetic ROS sensor messages."""
import base64
import math
import os
import cv2
import numpy as np
import pytest
import rclpy
from shantui_interfaces.msg import YardState
from shantui_yard.indoor_bridge import unpack
from shantui_yard.perception_node import DriverPerception


def packet():
    a = np.arange(720)*math.pi/360+math.pi/2
    dx, dy = np.cos(a), np.sin(a)
    with np.errstate(divide='ignore'):
        walls = np.minimum(np.where(dx>0,56.95,-21.05)/dx, np.where(dy>0,21.58,-26.42)/dy)
    def packed(v):
        return base64.b64encode(np.asarray(v,'<f4').tobytes())
    _, image = cv2.imencode('.jpg',np.zeros((320,480,3),np.uint8))
    return dict(tick=0, enabled=True, valid=True, stop=False, wheel_speed=0., gyro=0.,
                gamma=0.,lift=0.,curl=0.,split=0.,left_n=0.,right_n=0.,curl_n=0.,
                lip_height=.2, heel_height=.1,reach=4.9,hopper_kg=0.,
                x=500.,y=-100.,yaw=0.,speed=88.,hopper_id='H03',scan=[.8]*5,clear=True,
                laser=packed(walls),cloud=packed([[6.,1.,.01],[-4.,1.,.01]]),
                rgb=base64.b64encode(image),depth=packed(np.full((82,62), 7.26)))


@pytest.mark.parametrize('fault', ['', 'missing', 'stale', 'future', 'obstacle', 'occlusion',
                                   'xyz_layout', 'bgr', 'depth_units', 'scan_origin',
                                   'gyro_invalid', 'wrong_frame', 'replay'])
def test_external_inputs_ignore_sim_truth_and_latch_faults(fault):
    rclpy.init(args=[])
    node = DriverPerception('/simulation/test_'+str(os.getpid()))
    try:
        m, messages = unpack(packet())
        assert not m.hopper_id and not m.clear and m.x == m.y == m.yaw == m.speed == 0.
        assert m.scan.tolist() == [0.]*5
        assert messages['points'].header.frame_id == 'rear_ground'
        assert messages['camera/image_raw'].encoding == 'rgb8'
        if fault == 'missing':
            del messages['scan']
        elif fault == 'obstacle':
            messages['points'].data.frombytes(np.array([5.1,0.,1.3],'<f4').tobytes())
            messages['points'].width += 1
            messages['points'].row_step += 12
        elif fault == 'occlusion':
            node.last_stage = 'BackClear'
            from shantui_interfaces.msg import YardCommand
            node.command = YardCommand(stage='LowerClear')
        elif fault == 'xyz_layout':
            messages['points'].fields[0].offset = 4
        elif fault == 'bgr':
            messages['camera/image_raw'].encoding = 'bgr8'
        elif fault == 'depth_units':
            messages['hopper/depth'].encoding = '16UC1'
        elif fault == 'scan_origin':
            messages['scan'].angle_min = -math.pi
        elif fault == 'gyro_invalid':
            messages['imu'].angular_velocity_covariance[0] = -1.
        elif fault == 'wrong_frame':
            messages['points'].header.frame_id = 'map'
        m.clear=True
        m.x, m.y, m.yaw, m.hopper_id, m.free_height = 100., 200., 0., 'H09', .02
        t = node.get_clock().now().nanoseconds
        def stamp(ns):
            return rclpy.time.Time(nanoseconds=ns).to_msg()
        m.stamp = stamp(t)
        for k,msg in messages.items():
            shift = (-170000000 if fault == 'stale' and k == 'scan' else
                     10000000 if fault == 'future' and k == 'imu' else
                     -10000000 if fault == 'occlusion' and k == 'hopper/depth' else 0)
            msg.header.stamp = stamp(t+shift)
            node.receive(k,msg)
        if fault == 'replay':
            node.receive('points', messages['points'])
        node.commit(m)
        if fault:
            assert node.failed
            why = node.failed
            node.commit(m)
            assert node.failed == why
        else:
            assert not node.failed
            assert node.loc.x == pytest.approx(.05,abs=.001)
            assert node.loc.y == pytest.approx(-5.58,abs=.001)
            assert node.loc.yaw == pytest.approx(math.pi/2,abs=.001)
            assert node.depth == pytest.approx(1.21)
            assert not node.destination
    finally:
        node.destroy_node()
        rclpy.try_shutdown()
