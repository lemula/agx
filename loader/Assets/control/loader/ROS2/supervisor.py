#!/usr/bin/env python3
"""Supervise the Unity loader on the local host using ROS 2 Jazzy."""

import json
import math
import socket
import time

import rclpy
from geometry_msgs.msg import Quaternion
from nav_msgs.msg import Odometry
from rclpy.clock import Clock, ClockType
from rclpy.node import Node
from rosgraph_msgs.msg import Clock as ClockMessage
from sensor_msgs.msg import JointState
from std_msgs.msg import String
from std_srvs.srv import SetBool, Trigger


class LoaderSupervisor(Node):
    def __init__(self):
        super().__init__("loader_work_supervisor")
        self.declare_parameter("command_port", 15110)
        self.declare_parameter("feedback_port", 15111)
        self.declare_parameter("publish_clock", False)
        self.address = ("127.0.0.1", self.get_parameter("command_port").value)
        self.connection = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        self.connection.bind(("127.0.0.1", self.get_parameter("feedback_port").value))
        self.connection.setblocking(False)
        self.state = None
        self.sequence = time.monotonic_ns() // 1000
        self.last_feedback = 0.0
        self.granted = False
        self.paused = False
        self.acknowledge_until = 0.0
        self.state_pub = self.create_publisher(String, "/loader/work/state", 1)
        self.odom_pub = self.create_publisher(Odometry, "/loader/ground_truth/odometry", 1)
        self.joints_pub = self.create_publisher(JointState, "/loader/joint_states", 1)
        self.clock_pub = (self.create_publisher(ClockMessage, "/clock", 1)
                          if self.get_parameter("publish_clock").value else None)
        self.create_service(SetBool, "/loader/work/reserve", self.reserve)
        self.create_service(SetBool, "/loader/work/pause", self.pause)
        self.create_service(Trigger, "/loader/work/acknowledge_link", self.acknowledge)
        self.timer = self.create_timer(0.05, self.tick, clock=Clock(clock_type=ClockType.STEADY_TIME))

    def fresh(self):
        return self.state is not None and time.monotonic() - self.last_feedback < 0.3

    def reserve(self, request, response):
        if not self.fresh():
            response.message = "AGX feedback unavailable"
            return response
        if self.state["busy"] and not request.data:
            response.message = "Occupied region may only be released after the loader leaves"
            return response
        self.granted = request.data
        response.success = True
        response.message = "Reservation updated"
        return response

    def pause(self, request, response):
        self.paused = request.data
        response.success = True
        return response

    def acknowledge(self, _, response):
        if not self.fresh() or not self.granted or self.state["fault"]:
            response.message = "Current task and area must be revalidated first"
            return response
        if not self.state["brake"] or abs(self.state["speed"]) >= 0.02:
            response.message = "The loader must be stopped with the brake engaged"
            return response
        self.acknowledge_until = time.monotonic() + 0.25
        response.success = True
        return response

    def tick(self):
        for _ in range(32):
            try:
                data, _ = self.connection.recvfrom(8192)
            except BlockingIOError:
                break
            try:
                state = json.loads(data)
                if self.state and state["session"] != self.state["session"]:
                    self.granted = False
                    self.paused = True
                elif self.state and state["frame"] <= self.state["frame"]:
                    continue
                self.state = state
                self.last_feedback = time.monotonic()
                self.publish(state)
            except (ValueError, KeyError, TypeError) as error:
                self.get_logger().warning(f"Invalid loader feedback: {error}")

        if not self.fresh():
            return
        self.sequence += 1
        packet = dict(session=self.state["session"], sequence=self.sequence, granted=self.granted,
                      paused=self.paused, reset_hold=time.monotonic() < self.acknowledge_until)
        self.connection.sendto(json.dumps(packet).encode(), self.address)

    def publish(self, state):
        self.state_pub.publish(String(data=json.dumps(state)))
        ns = round(state["time"] * 1e9)
        odom = Odometry()
        odom.header.frame_id = "map"
        odom.header.stamp.sec, odom.header.stamp.nanosec = divmod(ns, 10**9)
        odom.child_frame_id = "loader/base_footprint"
        p = odom.pose.pose.position
        p.x, p.y, p.z = state["x"], state["y"], state["z"]
        half = state["yaw"] * 0.5
        odom.pose.pose.orientation = Quaternion(z=math.sin(half), w=math.cos(half))
        odom.twist.twist.linear.x = state["speed"]
        self.odom_pub.publish(odom)
        joints = JointState()
        joints.header.stamp = odom.header.stamp
        joints.name = ["front_joint", "lift_left_cylinder", "lift_right_cylinder", "tilt_cylinder"]
        joints.position = [-state["articulation"], state["lift_left"], state["lift_right"], state["tilt"]]
        self.joints_pub.publish(joints)
        if self.clock_pub:
            self.clock_pub.publish(ClockMessage(clock=odom.header.stamp))


def main():
    rclpy.init()
    node = LoaderSupervisor()
    try:
        rclpy.spin(node)
    except (KeyboardInterrupt, rclpy.executors.ExternalShutdownException):
        pass
    finally:
        node.connection.close()
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == "__main__":
    main()
