"""Non-Unity adapter for a time-synchronised driver or bag replay. No actuator publisher."""
import math
import rclpy
from sensor_msgs.msg import PointField
from shantui_interfaces.msg import YardCommand, YardState
from .fusion import Fusion, IMAGE, DEPTH


def ns(stamp):
    return stamp.sec*1_000_000_000 + stamp.nanosec


def compatible(channel, msg):
    # Reject uncalibrated frames and layouts before viewing raw buffers as arrays.
    if channel == 'points':
        fields = [(f.name, f.offset, f.datatype, f.count) for f in msg.fields]
        return (msg.header.frame_id == 'rear_ground' and not msg.is_bigendian and
                fields == [(c, 4*i, PointField.FLOAT32, 1) for i, c in enumerate('xyz')] and
                msg.height == 1 and msg.point_step == 12 and
                len(msg.data) == msg.row_step == 12*msg.width > 0)
    if channel == 'scan':
        return (msg.header.frame_id == 'lidar_level' and len(msg.ranges) == 720 and
                abs(msg.angle_min) < 1e-6 and abs(msg.angle_increment-math.pi/360) < 1e-7 and
                abs(msg.angle_max-719*math.pi/360) < 1e-6)
    if channel == 'imu':
        return msg.header.frame_id == 'imu_link' and msg.angular_velocity_covariance[0] != -1.
    formats = {IMAGE: ('front_optical', 'rgb8', 480, 320, 1440),
               DEPTH: ('hopper_optical', '32FC1', 62, 82, 248)}
    return (not msg.is_bigendian and len(msg.data) == msg.height*msg.step and
            (msg.header.frame_id, msg.encoding, msg.width, msg.height, msg.step) == formats[channel])


class DriverPerception(Fusion):
    """The device adapter commits each synchronized sensor cycle with feedback."""
    def __init__(self, namespace='/shantui'):
        super().__init__(namespace)
        self.command = None
        self.failed = ''
        self.create_subscription(YardCommand, 'command', self.phase, 1)
        self.create_subscription(YardState, 'feedback', self.commit, 1)

    def phase(self, message):
        self.command = message

    def receive(self, channel, msg):
        if self.failed:
            return
        if not compatible(channel, msg):
            self.failed = 'Unexpected sensor frame or format on ' + channel
        elif channel in self.frames and ns(msg.header.stamp) <= ns(self.frames[channel].header.stamp):
            self.failed = 'Non-increasing sensor timestamp on ' + channel
        if self.failed:
            self.get_logger().error(self.failed)
            return
        super().receive(channel, msg)

    def commit(self, feedback):
        m = YardState(stamp=feedback.stamp, tick=feedback.tick, enabled=feedback.enabled,
                      valid=feedback.valid, stop=feedback.stop)
        # Whitelist only proprioception and the weighbridge. Ignore any supplied
        # absolute pose, speed, label, toe distance, or fill-level estimate.
        for k in ('wheel_speed','gamma','lift','curl','split','left_n','right_n',
                  'curl_n','lip_height','heel_height','reach','hopper_kg'):
            setattr(m, k, getattr(feedback,k))
        if not self.failed:
            try:
                if not feedback.clear or not m.valid or m.stop:
                    raise RuntimeError('No external permit or invalid feedback')
                if not -2_000_000 <= self.get_clock().now().nanoseconds - ns(m.stamp) <= 50_000_000:
                    raise RuntimeError('Stale feedback')
                for k, frame in self.frames.items():
                    age = ns(m.stamp)-ns(frame.header.stamp)
                    if age < 0:
                        raise RuntimeError('Sensor frame from future cycle')
                    self.times[k] = m.tick - (age+9_999_999)//10_000_000
                cmd = self.command
                if m.enabled and m.tick > 0 and (cmd is None or cmd.tick+1 != m.tick or
                                                 not cmd.stage or cmd.hold):
                    raise RuntimeError('Missing previous control phase')
                self.process(m, cmd.stage if cmd and cmd.stage else 'Start')
                return
            except Exception as exc:
                self.failed = str(exc) or type(exc).__name__
                self.get_logger().error(self.failed)
        m.valid = m.clear = False
        m.stop = True
        self.state.publish(m)


def main():
    rclpy.init()
    node = DriverPerception()
    try:
        rclpy.spin(node)
    finally:
        node.destroy_node()
        rclpy.try_shutdown()
