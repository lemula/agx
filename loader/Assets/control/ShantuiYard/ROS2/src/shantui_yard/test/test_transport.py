"""Real DDS topics, synthetic data and a private test namespace. No hardware."""
import os
import time

import pytest
import rclpy
from rclpy.executors import SingleThreadedExecutor
from shantui_interfaces.msg import YardCommand, YardState
from shantui_yard.node import Controller


@pytest.mark.parametrize('case', ['disarmed', 'stale', 'gap', 'estop', 'timeout'])
def test_live_input_guard(case):
    ns = '/simulation/check_' + str(os.getpid())
    rclpy.init(args=[])
    controller = Controller(ns)
    driver = rclpy.create_node('synthetic_driver', namespace=ns)
    executor = SingleThreadedExecutor()
    executor.add_node(controller)
    executor.add_node(driver)
    responses = []
    pub = driver.create_publisher(YardState, 'state', 1)
    sub = driver.create_subscription(YardCommand, 'command', responses.append, 1)

    def wait(predicate):
        end = time.monotonic()+3.
        while not predicate():
            assert time.monotonic() < end
            executor.spin_once(timeout_sec=.005)

    try:
        wait(lambda: pub.get_subscription_count() and sub.get_publisher_count())
        if case != 'disarmed':
            controller.armed = True
        m = YardState(tick=10, x=.05, y=-5.58, yaw=1.5708, free_height=1.2,
                      clear=True, enabled=True, valid=True, hopper_id='H03')
        if case != 'stale':
            m.stamp = driver.get_clock().now().to_msg()
        m.stop = case == 'estop'
        pub.publish(m)
        wait(lambda: any(c.tick == m.tick for c in responses))
        current = next(c for c in responses if c.tick == m.tick)
        if case in ('disarmed','stale','estop'):
            assert current.hold and current.speed == current.rate == 0.
            assert current.reason
            return
        assert not current.hold and current.stage == 'Lower'
        if case == 'gap':
            m.tick += 2
            pub.publish(m)
            wait(lambda: any(c.tick == m.tick for c in responses))
            assert responses[-1].hold and 'sequence' in responses[-1].reason
        else:
            wait(lambda: any(c.reason == 'Feedback timeout' for c in responses))
            assert responses[-1].hold
    finally:
        executor.shutdown()
        driver.destroy_node()
        controller.destroy_node()
        rclpy.shutdown()
