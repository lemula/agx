"""Lockstep Unity adapter. All commands go through typed ROS 2 topics."""
import json
import os
import sys
import time
import rclpy
from rclpy.executors import SingleThreadedExecutor
from shantui_interfaces.msg import YardState, YardCommand
from .node import Controller


def main():
    rclpy.init(args=[])
    ns = '/simulation/yard_' + str(os.getpid())
    driver = rclpy.create_node('unity', namespace=ns)
    ctrl = Controller(ns, simulation=True)
    executor = SingleThreadedExecutor()
    executor.add_node(ctrl)
    executor.add_node(driver)
    replies = []
    tx = driver.create_publisher(YardState, 'state', 1)
    rx = driver.create_subscription(YardCommand, 'command', replies.append, 1)
    try:
        until = time.monotonic() + 5.
        while not (tx.get_subscription_count() and rx.get_publisher_count()):
            executor.spin_once(timeout_sec=.01)
            if time.monotonic() > until:
                raise TimeoutError('ROS endpoints did not match')
        print('ready', flush=True)
        fields = [k for k in YardCommand.get_fields_and_field_types() if k != 'stamp']
        for raw in sys.stdin:
            packet = json.loads(raw)
            m = YardState()
            for field in packet:
                value = packet[field]
                if field == 'scan':
                    value = [float(x) for x in value]
                elif YardState.get_fields_and_field_types()[field] == 'double':
                    value = float(value)
                setattr(m, field, value)
            m.stamp.sec, part = divmod(m.tick, 100)
            m.stamp.nanosec = part * 10000000
            tx.publish(m)
            until = time.monotonic() + .45
            while not replies:
                executor.spin_once(timeout_sec=.05)
                if time.monotonic() > until:
                    raise TimeoutError('No command for measurement')
            cmd = replies.pop()
            if cmd.tick != m.tick or replies:
                raise RuntimeError('Mismatched command sequence')
            print(json.dumps({k: getattr(cmd, k) for k in fields}, allow_nan=False), flush=True)
            if cmd.done:
                break
    finally:
        executor.shutdown()
        driver.destroy_node()
        ctrl.destroy_node()
        rclpy.shutdown()


if __name__ == '__main__':
    main()
