#!/usr/bin/env python3
"""Standalone ROS 2 OBF inference node for the Loading phase."""
import rclpy
from rclpy.node import Node
from shantui_interfaces.msg import YardCommand, YardState

from shantui_obf.config import OBFConfig
from shantui_obf.policy import load_law


class OBFNode(Node):
    """Publish loading commands without owning Mission phase transitions."""

    def __init__(self):
        super().__init__('shantui_obf_controller')
        path = self.declare_parameter('model_path', '').value
        if not path:
            raise RuntimeError('model_path must point to a Stable-Baselines3 PPO policy')
        self.law = load_law(path, config=OBFConfig())
        self.tx = self.create_publisher(YardCommand, 'obf_command', 1)
        self.create_subscription(YardState, 'state', self.update, 1)

    def update(self, state):
        command = YardCommand(tick=state.tick, stamp=state.stamp, stage='OBFLoading')
        try:
            self.law.observe(state)
            _, speed, lift_rate, curl_rate = self.law(0., 0., 0., False, True)
            command.speed = speed
            command.lift = state.lift + .01 * lift_rate
            command.curl = state.curl + .01 * curl_rate
            command.hold = False
            command.reason = 'LSTM-MDN PPO loading action'
        except Exception as exc:
            command.hold = True
            command.reason = str(exc) or type(exc).__name__
        self.tx.publish(command)


def main(args=None):
    rclpy.init(args=args)
    node = OBFNode()
    try:
        rclpy.spin(node)
    finally:
        node.destroy_node()
        rclpy.try_shutdown()


if __name__ == '__main__':
    main()
