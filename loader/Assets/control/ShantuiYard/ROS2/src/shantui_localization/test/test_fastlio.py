"""Run with the optional fast_lio ROS package built and local DDS enabled."""
import os

from ament_index_python.packages import get_packages_with_prefixes
import numpy as np
import pytest
import rclpy
from sensor_msgs.msg import Imu, PointCloud2, PointField

from shantui_localization.fastlio import FastLio, _end_offset


def sweep(tick):
    """Raycast a rolling sweep inside a fixed 20 × 24 × 8 m box."""
    az = np.repeat(np.arange(360), 12)
    ring = np.tile(np.arange(12), 360)
    el = np.radians((ring - 5.5) * 5)
    t = az / 3590.
    # Accelerate at 1 m/s² along x for one second, then coast.
    sim = np.maximum(0., (tick-10)/100 + t)
    x = .5 * np.minimum(1., sim)**2 + np.maximum(0., sim - 1)
    dx = np.cos(el) * np.cos(np.radians(az))
    dy = np.cos(el) * np.sin(np.radians(az))
    dz = np.sin(el)
    distance = np.minimum.reduce([(10 - np.sign(dx)*x) / np.maximum(1e-9, abs(dx)),
                                  12 / np.maximum(1e-9, abs(dy)), 4 / abs(dz)])
    data = np.zeros((len(t), 6), '<f4')
    data[:, :3] = np.stack((dx, dy, dz), axis=1) * distance[:, None]
    data[:, 3] = t
    data.view('<u2')[:, 8] = ring
    fields = [PointField(name=k, offset=i*4, count=1,
                         datatype=PointField.UINT16 if k == 'ring' else PointField.FLOAT32)
              for i, k in enumerate(('x', 'y', 'z', 'time', 'ring', 'intensity'))]
    return PointCloud2(width=len(t), height=1, fields=fields, data=data.tobytes(),
                       row_step=data.nbytes, point_step=24, is_dense=True)


def test_bad_field():
    msg = sweep(0)
    msg.fields[3].name = 'missing'
    with pytest.raises(RuntimeError, match='time'):
        _end_offset(msg)


def test_invalid_point_and_time():
    msg = sweep(0)
    floats = np.frombuffer(msg.data, '<f4').reshape(-1, 6)
    floats[0, 1] = np.nan
    with pytest.raises(RuntimeError, match='Nonfinite'):
        _end_offset(msg)
    floats[0, 1] = 0.
    floats[0, 3] = .08
    with pytest.raises(RuntimeError, match='timing'):
        _end_offset(msg)


@pytest.mark.skipif('fast_lio' not in get_packages_with_prefixes(), reason='optional ROS backend')
def test_real_mapper():
    rclpy.init()
    engine = None
    try:
        engine = FastLio('/yard_lio_test_' + str(os.getpid()))
        imu = Imu()
        imu.linear_acceleration.z = 9.81
        poses = []
        for tick in range(201):
            imu.linear_acceleration.x = float(0 < tick <= 100)
            cloud = sweep(tick) if tick % 10 == 0 else None
            value = engine.update(tick, imu, cloud)
            if cloud is None:
                assert value is None
            else:
                assert cloud.header.stamp.sec == 0 and imu.header.stamp.sec == 0
                poses.append(value)
        assert len(poses) == 21
        np.testing.assert_allclose(poses[-1], [1.5, 0., 0.], atol=.04)
    finally:
        if engine is not None:
            engine.close()
        rclpy.shutdown()
