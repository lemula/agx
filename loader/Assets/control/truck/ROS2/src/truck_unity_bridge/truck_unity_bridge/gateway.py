"""The socket thread exchanges immutable JSON; ROS publishers run on the executor."""
import json
import math
import queue
import socket
import threading
import time

import rclpy
from geometry_msgs.msg import TransformStamped
from nav_msgs.msg import Odometry
from rclpy.clock import Clock as RclClock, ClockType
from rclpy.node import Node
from rosgraph_msgs.msg import Clock
from std_msgs.msg import String
from tf2_ros import TransformBroadcaster
from truck_interfaces.msg import EquipmentStatus, TruckCommand, TruckState


def stamp(seconds):
    from builtin_interfaces.msg import Time
    ns = round(seconds * 1e9)
    return Time(sec=ns // 1000000000, nanosec=ns % 1000000000)


class Gateway(Node):
    def __init__(self):
        super().__init__('truck_unity_gateway')
        self.declare_parameter('port', 15100)
        self.port = self.get_parameter('port').value
        self.latest = None
        self.pending = {}
        self.last_sent = -1
        self.sequence = 0
        self.connection_generation = -1
        self.received = queue.Queue(maxsize=2)
        self.outgoing = queue.Queue(maxsize=2)
        self.stop_event = threading.Event()
        self.clock_pub = self.create_publisher(Clock, '/clock', 10)
        self.scene_pub = self.create_publisher(String, '/truck_scene', 1)
        self.equipment_pub = self.create_publisher(EquipmentStatus, '/equipment/status', 10)
        self.tf = TransformBroadcaster(self)
        self.states, self.odometry = {}, {}
        for id_ in ('truck_1', 'truck_2'):
            self.states[id_] = self.create_publisher(TruckState, f'/{id_}/state', 1)
            self.odometry[id_] = self.create_publisher(Odometry, f'/{id_}/odometry', 1)
            self.create_subscription(TruckCommand, f'/{id_}/command', self.on_command, 10)
        self.create_timer(0.002, self.poll, clock=RclClock(clock_type=ClockType.STEADY_TIME))
        self.thread = threading.Thread(target=self.network, daemon=True)
        self.thread.start()

    @staticmethod
    def put_latest(q, item):
        try:
            q.put_nowait(item)
        except queue.Full:
            try:
                q.get_nowait()
            except queue.Empty:
                pass
            q.put_nowait(item)

    def network(self):
        generation = 0
        while not self.stop_event.is_set():
            try:
                with socket.create_connection(('127.0.0.1', self.port), timeout=1) as connection:
                    generation += 1
                    while not self.outgoing.empty():
                        try:
                            self.outgoing.get_nowait()
                        except queue.Empty:
                            break
                    connection.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
                    connection.settimeout(0.003)
                    buffer = b''
                    while not self.stop_event.is_set():
                        try:
                            data = connection.recv(65536)
                            if not data:
                                break
                            buffer += data
                            if len(buffer) > 262144:
                                raise ValueError('oversized Unity frame')
                            while b'\n' in buffer:
                                line, buffer = buffer.split(b'\n', 1)
                                value = json.loads(line)
                                if value.get('type') == 'state':
                                    self.put_latest(self.received, (generation, value))
                        except socket.timeout:
                            pass
                        try:
                            packet = self.outgoing.get_nowait()
                            connection.sendall((json.dumps(packet, allow_nan=False) + '\n').encode())
                        except queue.Empty:
                            pass
            except (OSError, ValueError) as e:
                self.get_logger().debug(str(e))
            self.stop_event.wait(0.2)

    def poll(self):
        try:
            generation, frame = self.received.get_nowait()
        except queue.Empty:
            return
        if generation != self.connection_generation or self.latest is None or self.latest['session'] != frame['session']:
            self.pending.clear()
            self.last_sent = -1
            self.get_logger().info('Unity session: ' + frame['session'])
        self.connection_generation = generation
        self.latest = frame
        ts = stamp(frame['time'])
        self.clock_pub.publish(Clock(clock=ts))
        for value in frame['trucks']:
            id_ = value['id']
            msg = TruckState()
            msg.header.stamp, msg.header.frame_id = ts, 'map'
            for field in ('id', 'task', 'speed', 'steering', 'gear', 'bed_angle', 'payload_mass',
                          'payload_valid', 'brake', 'watchdog', 'interlock', 'obstacle_contacts', 'contact_observed','automatic'):
                setattr(msg, field, value[field])
            msg.pose.x, msg.pose.y, msg.pose.theta = value['x'], value['y'], value['yaw']
            self.states[id_].publish(msg)
            odom = Odometry()
            odom.header, odom.child_frame_id = msg.header, id_ + '/base_link'
            odom.pose.pose.position.x, odom.pose.pose.position.y = value['x'], value['y']
            odom.pose.pose.orientation.z = math.sin(value['yaw'] / 2)
            odom.pose.pose.orientation.w = math.cos(value['yaw'] / 2)
            odom.twist.twist.linear.x = value['speed']
            odom.twist.twist.angular.z = value['speed'] * math.tan(value['steering']) / 0.5082
            self.odometry[id_].publish(odom)
            tf = TransformStamped()
            tf.header, tf.child_frame_id = msg.header, odom.child_frame_id
            tf.transform.translation.x, tf.transform.translation.y = value['x'], value['y']
            tf.transform.rotation = odom.pose.pose.orientation
            self.tf.sendTransform(tf)
        self.scene_pub.publish(String(data=json.dumps(frame)))
        for value in frame.get('equipment', []):
            equipment = EquipmentStatus()
            equipment.header.stamp = ts
            for key, data in value.items():
                setattr(equipment, key, data)
            self.equipment_pub.publish(equipment)

    def on_command(self, msg):
        if self.latest is None:
            return
        ref = int(msg.state_sequence)
        if self.latest['manual_stepping'] and ref != self.latest['sequence']:
            return
        if ref <= self.last_sent:
            return
        self.pending[msg.id] = msg
        ids = [v['id'] for v in self.latest['trucks']]
        if not all(id_ in self.pending and self.pending[id_].state_sequence == ref for id_ in ids):
            return
        self.sequence = max(self.sequence, self.latest.get('last_command_sequence',0)) + 1
        commands = []
        fixture_id, fixture_task = '', ''
        for id_ in ids:
            command = self.pending[id_]
            issued = command.header.stamp.sec + command.header.stamp.nanosec * 1e-9
            commands.append(dict(id=id_, task=command.task, speed=command.speed, steering=command.steering,
                                 phase=command.phase, fault=command.fault,
                                 brake=command.brake, bed_angle=command.bed_angle,
                                 dump_authorized=command.dump_authorized, issued_at=issued,
                                 valid_until=command.valid_until))
            state = next(v for v in self.latest['trucks'] if v['id'] == id_)
            if command.fixture_load and not fixture_id and state['payload_mass'] < .5:
                fixture_id, fixture_task = id_, command.task
        packet = dict(type='command', session=self.latest['session'], sequence=self.sequence,
                      state_sequence=ref, commands=commands,
                      advance_steps=5 if self.latest['manual_stepping'] else 0,
                      fixture_load_id=fixture_id, fixture_task=fixture_task,
                      fixture_clear_dump=any(self.pending[id_].fixture_clear_dump for id_ in ids))
        self.put_latest(self.outgoing, packet)
        self.last_sent = ref

    def destroy_node(self):
        self.stop_event.set()
        self.thread.join(timeout=2)
        return super().destroy_node()


def main():
    rclpy.init()
    node = Gateway()
    try:
        rclpy.spin(node)
    except (KeyboardInterrupt, rclpy.executors.ExternalShutdownException):
        pass
    finally:
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()
