"""Sole ROS 2 command publisher. Live input is disarmed unless explicitly enabled."""
import time
import rclpy
from rclpy.node import Node
from shantui_interfaces.msg import YardState, YardCommand
from .mission import Mission


class Controller(Node):
    def __init__(self, namespace='/shantui', simulation=False, indoor=False):
        super().__init__('yard_controller', namespace=namespace)
        self.sim = simulation
        self.armed = simulation or self.declare_parameter('armed', False).value
        self.mission = Mission(indoor=indoor or self.declare_parameter('indoor', False).value)
        self.tx = self.create_publisher(YardCommand, 'command', 1)
        self.create_subscription(YardState, 'state', self.update, 1)
        self.last_tick = self.last_ns = self.last_rx = None
        self.fault = ''
        if not simulation:
            self.create_timer(.01, self.watchdog)

    def watchdog(self):
        if self.last_rx is None or time.monotonic() - self.last_rx > .10:
            if self.last_rx is not None:
                self.fault = 'Feedback timeout'
            self.tx.publish(YardCommand(tick=self.last_tick or 0, stamp=self.get_clock().now().to_msg(),
                                        hold=True, reason=self.fault or 'Waiting for state'))

    def update(self, m):
        now = time.monotonic()
        ns = m.stamp.sec * 10**9 + m.stamp.nanosec
        cmd = YardCommand(tick=m.tick, stamp=m.stamp, hold=True)
        if not self.armed:
            cmd.reason = 'Disarmed'
            self.tx.publish(cmd)
            return
        if not self.sim and not -2_000_000 <= self.get_clock().now().nanoseconds - ns <= 50_000_000:
            self.fault = 'Feedback timestamp'
        if self.last_tick is not None and (
                m.tick != self.last_tick + 1 or not 5_000_000 <= ns - self.last_ns <= 15_000_000):
            self.fault = 'State sequence or period'
        self.last_tick, self.last_ns, self.last_rx = m.tick, ns, now
        if not self.fault:
            try:
                self.mission.update(m, cmd)
                if time.monotonic() - now > (.35 if self.sim else .05):
                    self.fault = 'Controller timeout'
            except Exception as exc:
                self.fault = str(exc) or type(exc).__name__
        if self.fault:
            cmd = YardCommand(tick=m.tick, stamp=m.stamp, stage='Fault', hold=True,
                              done=True, reason=self.fault, cycle=self.mission.cycle,
                              delivered=self.mission.delivered)
        self.tx.publish(cmd)


def main():
    rclpy.init()
    node = Controller()
    try:
        rclpy.spin(node)
    finally:
        node.tx.publish(YardCommand(hold=True, done=True, reason='Shutdown'))
        node.destroy_node()
        rclpy.try_shutdown()
