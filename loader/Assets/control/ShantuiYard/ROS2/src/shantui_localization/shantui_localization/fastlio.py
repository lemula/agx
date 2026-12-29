"""Lockstep ROS 2 transport for a dedicated, external FAST-LIO2 process.

Only simulation repeats the stationary first sweep. The backend receives its
own private time axis, shifted by one second so startup times stay positive.
The caller's sensor messages and ROS executor remain untouched.
"""
import atexit
from copy import deepcopy
import math
from pathlib import Path
import subprocess
import tempfile
import time

from ament_index_python.packages import get_package_prefix, PackageNotFoundError
from nav_msgs.msg import Odometry
import numpy as np
import rclpy
from rclpy.executors import SingleThreadedExecutor
from sensor_msgs.msg import Imu, PointCloud2, PointField


# Velodyne convention, seconds from sweep start. IMU and lidar are co-located.
_PARAMS = {
    'common.lid_topic': 'points', 'common.imu_topic': 'imu',
    'preprocess.lidar_type': 2, 'preprocess.scan_line': 16,
    'preprocess.timestamp_unit': 0, 'preprocess.scan_rate': 10,
    'preprocess.blind': 0.25, 'point_filter_num': 1, 'max_iteration': 3,
    'filter_size_surf': 0.35, 'filter_size_map': 0.35, 'cube_side_length': 500.0,
    'mapping.det_range': 90.0, 'mapping.fov_degree': 360.0,
    'mapping.extrinsic_est_en': 'false', 'mapping.extrinsic_T': '[0.0,0.0,0.0]',
    'mapping.extrinsic_R': '[1.0,0.0,0.0,0.0,1.0,0.0,0.0,0.0,1.0]',
    'publish.path_en': 'false', 'publish.scan_publish_en': 'false',
    'publish.scan_bodyframe_pub_en': 'false', 'pcd_save.pcd_save_en': 'false',
}


def _stamp(msg, tick, *, imu=False):
    # Upstream converts double seconds to integer nanoseconds by truncation.
    # Cover the last point even when that conversion rounds the IMU time down.
    ns = (tick + 100) * 10_000_000 + (100 if imu else 0)
    msg.header.stamp.sec, msg.header.stamp.nanosec = divmod(ns, 1_000_000_000)


def _end_offset(cloud):
    fields = {f.name: f for f in cloud.fields}
    for key in ('x', 'y', 'z', 'intensity', 'time', 'ring'):
        expected = PointField.UINT16 if key == 'ring' else PointField.FLOAT32
        if (key not in fields or fields[key].datatype != expected or fields[key].count != 1
                or fields[key].offset + (2 if key == 'ring' else 4) > cloud.point_step):
            raise RuntimeError('Invalid FAST-LIO2 field ' + key)
    if (cloud.is_bigendian or cloud.height != 1 or cloud.width < 30 or
            cloud.width >= 100000 or len(cloud.data) != cloud.width * cloud.point_step):
        raise RuntimeError('Invalid FAST-LIO2 unorganized scan')
    # Reject invalid samples before they reach the native kd-tree.
    def samples(name, dtype='<f4'):
        return np.ndarray((cloud.width,), dtype, cloud.data, fields[name].offset,
                          (cloud.point_step,))

    for name in ('x', 'y', 'z', 'intensity'):
        if not np.isfinite(samples(name)).all():
            raise RuntimeError('Nonfinite FAST-LIO2 field ' + name)
    if samples('ring', '<u2').max() >= _PARAMS['preprocess.scan_line']:
        raise RuntimeError('Invalid FAST-LIO2 ring number')
    timing = samples('time')
    end = float(timing[-1])
    if (not .085 <= end <= .10000001 or timing[0] < 0 or not np.isfinite(timing).all()
            or np.any(np.diff(timing) < 0)):
        raise RuntimeError('Incomplete FAST-LIO2 sweep or invalid point timing')
    return end


class FastLio:
    """One isolated ROS process per simulation, never a dead reckoning fallback."""

    def __init__(self, ns):
        try:
            exe = Path(get_package_prefix('fast_lio')) / 'lib/fast_lio/fastlio_mapping'
        except PackageNotFoundError as exc:
            raise RuntimeError('Build FAST-LIO2 with bash ROS2/build_fastlio.sh first') from exc
        self.odom = self._received = self._process = None
        self._tick = -1
        self._work = tempfile.TemporaryDirectory(prefix='yard-lio-')
        root = Path(self._work.name)
        (root / 'Log').mkdir()
        self._log = root / 'mapper.log'
        namespace = ns.rstrip('/') + '/fastlio'
        self._node = rclpy.create_node('lio_adapter', namespace=namespace)
        self._executor = SingleThreadedExecutor()
        self._executor.add_node(self._node)
        try:
            self._imu = self._node.create_publisher(Imu, 'imu', 100)
            self._points = self._node.create_publisher(PointCloud2, 'points', 10)
            self._rx = self._node.create_subscription(Odometry, 'odom', self._receive, 10)
            # A Unity forced stop can kill the Python driver without a finally.
            # Linux parent-death notification prevents orphaned mapping nodes.
            command = ['setpriv', '--pdeathsig', 'TERM', str(exe), '--ros-args',
                       '-r', '__ns:=' + namespace, '-r', '/Odometry:=odom',
                       '-r', '/tf:=tf', '--log-level', 'info']
            for key, value in _PARAMS.items():
                command.extend(('-p', f'{key}:={value}'))
            with self._log.open('wb') as stream:
                self._process = subprocess.Popen(command, cwd=root, stdin=subprocess.DEVNULL,
                                                 stdout=stream, stderr=subprocess.STDOUT)
            self._wait(lambda: self._imu.get_subscription_count() and
                       self._points.get_subscription_count() and self._rx.get_publisher_count(),
                       8., 'ROS discovery')
            # Discovery can precede the C++ subscriber's first usable
            # best-effort lidar packet. Allow endpoints to finish matching.
            time.sleep(.25)
            atexit.register(self.close)
        except BaseException:
            self.close()
            raise

    def _receive(self, msg):
        self._received = msg

    def _wait(self, ready, timeout, what):
        deadline = time.monotonic() + timeout
        while not ready():
            if self._process.poll() is not None or time.monotonic() > deadline:
                with self._log.open('rb') as stream:
                    stream.seek(max(0, self._log.stat().st_size - 420))
                    detail = stream.read().decode(errors='replace').strip()
                last = self._received.header.stamp if self._received else None
                raise RuntimeError(f'FAST-LIO2 failed at {what} (last {last}): {detail}')
            self._executor.spin_once(timeout_sec=.02)

    def update(self, tick, imu, cloud=None):
        """Return (x, y, yaw) in the FAST-LIO2 initial frame on each sweep."""
        if tick != self._tick + 1:
            raise RuntimeError('FAST-LIO2 IMU sequence gap')
        if tick == 0 and cloud is None:
            raise RuntimeError('FAST-LIO2 needs a stationary first sweep')
        if self._process.poll() is not None:
            raise RuntimeError('FAST-LIO2 process exited')
        if (imu.linear_acceleration_covariance[0] < 0 or imu.angular_velocity_covariance[0] < 0
                or not all(math.isfinite(v) for axis in (imu.linear_acceleration, imu.angular_velocity)
                           for v in (axis.x, axis.y, axis.z))):
            raise RuntimeError('FAST-LIO2 needs a six-axis IMU')
        self._tick = tick
        sample = deepcopy(imu)
        if cloud is not None:
            end = _end_offset(cloud)
            scan = deepcopy(cloud)
        if tick == 0:
            # Allow initialization, gravity/bias estimation and building the
            # first ikd-Tree before the vehicle moves. No truth pose is read.
            for i in range(-69, 0):
                _stamp(sample, i, imu=True)
                self._imu.publish(sample)
                if i % 10 == 0:
                    _stamp(scan, i - 10)
                    self._points.publish(scan)
                    time.sleep(.015)
        _stamp(sample, tick, imu=True)
        self._imu.publish(sample)
        if cloud is None:
            return None
        _stamp(scan, tick - 10)
        self._points.publish(scan)
        expected = (tick + 90) * .01 + end

        def ready():
            if self._received is None:
                return False
            stamp = self._received.header.stamp
            return stamp.sec + stamp.nanosec * 1e-9 >= expected - .00001

        self._wait(ready, 2., f'odometry tick {tick}')
        self.odom = self._received
        self._received = None
        stamp = self.odom.header.stamp
        if abs(stamp.sec + stamp.nanosec * 1e-9 - expected) > .00001:
            raise RuntimeError('FAST-LIO2 odometry time mismatch')
        stamp.sec -= 1
        pose = self.odom.pose.pose
        q = pose.orientation
        yaw = math.atan2(2*(q.w*q.z + q.x*q.y), 1 - 2*(q.y*q.y + q.z*q.z))
        result = (pose.position.x, pose.position.y, yaw)
        if not all(math.isfinite(x) for x in result):
            raise RuntimeError('Nonfinite FAST-LIO2 pose')
        return result

    def close(self):
        if self._work is None:
            return
        atexit.unregister(self.close)
        if self._process is not None and self._process.poll() is None:
            self._process.terminate()
            try:
                self._process.wait(timeout=.5)
            except subprocess.TimeoutExpired:
                self._process.kill()
                self._process.wait()
        self._executor.shutdown()
        self._node.destroy_node()
        self._work.cleanup()
        self._work = None
