"""Two independent behavior trees with a shared resource scheduler and motion executor."""
from collections import deque
import csv
import json
import math
from pathlib import Path
import time

import numpy as np
import py_trees as bt
import rclpy
from geometry_msgs.msg import PoseStamped
from lifecycle_msgs.srv import ChangeState
from nav2_msgs.action import ComputePathToPose
from nav_msgs.msg import OccupancyGrid, Path as RosPath
from rclpy.action import ActionClient
from rclpy.clock import Clock, ClockType
from rclpy.node import Node
from rclpy.qos import QoSProfile, DurabilityPolicy, ReliabilityPolicy
from std_msgs.msg import String
from std_srvs.srv import Trigger
from truck_interfaces.msg import EquipmentStatus, TruckCommand, Trajectory, TrajectoryPoint
from truck_unity_bridge.gateway import stamp
from .core import Follower, ResourceManager, Segment, clearance, dense_path, footprint, split_path, straight_dock, wrap


def pose_message(pose, seconds):
    msg = PoseStamped()
    msg.header.frame_id, msg.header.stamp = 'map', stamp(seconds)
    msg.pose.position.x, msg.pose.position.y = float(pose[0]), float(pose[1])
    msg.pose.orientation.z, msg.pose.orientation.w = math.sin(pose[2] / 2), math.cos(pose[2] / 2)
    return msg


class Leaf(bt.behaviour.Behaviour):
    def __init__(self, name, vehicle, callback):
        super().__init__(name)
        self.vehicle, self.callback = vehicle, callback

    def initialise(self):
        self.vehicle.enter(self.name)

    def update(self):
        result = self.callback()
        self.feedback_message = self.vehicle.phase
        return result


class Vehicle:
    def __init__(self, node, id_):
        self.node, self.id = node, id_
        self.cycle, self.completed = 1, 0
        self.phase, self.fault = 'initializing', ''
        self.state = None
        self.command = None
        self.phase_start = 0.
        self.goal = None
        self.future = None
        self.plan_handle = None
        self.segments = deque()
        self.follower = None
        self.motion_status = 'idle'
        self.next_plan_time = 0.
        self.planning_attempts = 0
        self.dump_mass = 0.
        self.empty_for = 0.
        self.blocked_since = None
        self.last_progress = None
        self.errors = []
        self.optimize_times = []
        self.completed_records = []
        self.stops = []
        self.requested_goal = None
        self.retry_station = None
        self.docking_retries = 0
        self.force_maneuver = False
        self.command_pub = node.create_publisher(TruckCommand, f'/{id_}/command', 10)
        self.global_pub = node.create_publisher(RosPath, f'/{id_}/planning/global_path', 1)
        self.local_pub = node.create_publisher(RosPath, f'/{id_}/planning/local_path', 1)
        self.trajectory_pub = node.create_publisher(Trajectory, f'/{id_}/trajectory', 1)
        mission = bt.composites.Sequence('TransportCycle', memory=True)
        mission.add_children([
            Leaf('WaitLoadingComplete', self, self.wait_loading),
            Leaf('ReserveRouteAndDump', self, self.reserve),
            Leaf('DriveToDumpWaiting', self, lambda: self.navigate('dump_wait')),
            Leaf('DriveToDumpApproach', self, lambda: self.navigate('dump_approach')),
            Leaf('ReverseDockDump', self, lambda: self.navigate('dump', reverse=True)),
            Leaf('RaiseAndEmptyBed', self, self.dump),
            Leaf('LowerBed', self, self.lower),
            Leaf('ForwardExitDump', self, lambda: self.navigate('dump_exit')),
            Leaf('ReleaseDumpArea', self, self.release_dump),
            Leaf('ReturnToLoadingApproach', self, lambda: self.navigate(self.id + '/load_approach')),
            Leaf('ReverseDockLoading', self, lambda: self.navigate(self.id + '/load', reverse=True)),
            Leaf('CompleteCycle', self, self.complete),
        ])
        repeat = bt.decorators.Repeat('RepeatTransport', mission, num_success=-1)
        root = bt.composites.Selector('TruckReactiveRoot', memory=False)
        root.add_children([Leaf('SafetyHold', self, self.safety_hold), repeat])
        self.tree = bt.trees.BehaviourTree(root)

    @property
    def task(self):
        return f'{self.id}:{self.node.session}:{self.cycle}'

    @property
    def vector(self):
        s = self.state
        return np.array([s['x'], s['y'], s['yaw'], s['speed'], s['steering']])

    def enter(self, phase):
        # The reactive guard is checked every tick; it must not replace mission phase.
        if phase == 'SafetyHold':
            return
        if self.phase != phase:
            self.phase, self.phase_start = phase, self.node.now
            self.node.event(self, 'phase', phase)

    def make_command(self):
        msg = TruckCommand()
        msg.header.frame_id, msg.header.stamp = 'map', stamp(self.node.now)
        msg.id, msg.task = self.id, self.task
        msg.state_sequence = self.node.frame['sequence']
        msg.valid_until = self.node.now + .3
        msg.brake = True
        msg.bed_angle = self.state['bed_angle']
        msg.fixture_clear_dump = (self.node.fixture and self.node.frame['fixture_enabled'] and
                                  'dump_station' not in self.node.resources.owners)
        return msg

    def equipment(self):
        if self.node.fixture and self.node.frame['fixture_enabled'] and self.node.fixture_auto_equipment:
            valid = self.state['payload_valid'] and self.state['payload_mass'] > .5
            return dict(load_complete=valid, arm_clear=True, departure_permit=True,
                        zone_clear=self.node.fixture_zone_clear, capacity_available=True)
        status = self.node.equipment.get(self.id)
        if status is None or status.task_id != self.task:
            return None
        age = self.node.now - status.header.stamp.sec - status.header.stamp.nanosec * 1e-9
        if age < -.1 or age > .5:
            return None
        return {field: getattr(status, field) for field in
                ('load_complete', 'arm_clear', 'departure_permit', 'zone_clear', 'capacity_available')}

    def safety_hold(self):
        if (self.fault or self.node.paused or self.node.finished or
                (self.node.target_cycles > 0 and self.completed >= self.node.target_cycles)):
            self.cancel_motion()
            self.command.brake = True
            return bt.common.Status.RUNNING
        if self.state['obstacle_contacts'] > 0:
            self.fail('physical_obstacle_contact')
            return bt.common.Status.RUNNING
        return bt.common.Status.FAILURE

    def fail(self, reason):
        if not self.fault:
            self.fault = reason
            self.node.event(self, 'fault', reason)
        self.cancel_motion()

    def wait_loading(self):
        goal = self.node.stations[self.id + '/load']
        if np.linalg.norm(self.vector[:2] - goal[:2]) > .05 or abs(float(wrap(self.vector[2] - goal[2]))) > math.radians(3):
            self.fail('not_at_loading_pose')
            return bt.common.Status.RUNNING
        self.command.bed_angle = 0.
        if not self.node.resources.acquire(self.id, ('excavator', self.id + '/load_station')):
            return bt.common.Status.RUNNING
        self.command.fixture_load = self.node.fixture and self.node.frame['fixture_enabled']
        equipment = self.equipment()
        if (equipment and all(equipment[k] for k in ('load_complete', 'arm_clear', 'departure_permit'))
                and self.state['payload_valid'] and self.state['payload_mass'] > .5
                and abs(self.state['speed']) < .02 and self.state['bed_angle'] < math.radians(2)):
            self.dump_mass = self.state['payload_mass']
            self.node.resources.release_resources(self.id, ('excavator', self.id + '/load_station'))
            return bt.common.Status.SUCCESS
        return bt.common.Status.RUNNING

    def reserve(self):
        status = self.equipment()
        if not status or not status['zone_clear'] or not status['capacity_available']:
            return bt.common.Status.RUNNING
        if self.node.resources.acquire(self.id, ('main_corridor', 'dump_corridor', 'dump_station')):
            return bt.common.Status.SUCCESS
        return bt.common.Status.RUNNING

    def cancel_motion(self):
        if self.plan_handle is not None:
            self.plan_handle.cancel_goal_async()
        self.plan_handle, self.future = None, None
        self.segments.clear()
        self.follower = None
        self.goal = None
        self.motion_status = 'idle'

    def navigate(self, station, reverse=False):
        if self.requested_goal != (station, reverse):
            self.requested_goal = (station, reverse)
            self.retry_station, self.docking_retries, self.force_maneuver = None, 0, False
        if self.retry_station is not None:
            result = self._navigate(self.retry_station, False)
            if result == bt.common.Status.SUCCESS:
                self.retry_station = None
                return bt.common.Status.RUNNING if reverse else result
        else:
            result = self._navigate(station, reverse)
        if result == bt.common.Status.FAILURE:
            self.cancel_motion()
            self.docking_retries += 1
            if self.docking_retries > 2:
                self.fail('terminal_alignment_failed:' + station)
            else:
                self.force_maneuver = True
                self.retry_station = ('dump_approach' if station == 'dump' else self.id + '/load_approach') if reverse else station
                self.node.event(self, 'redock', {'station': station, 'attempt': self.docking_retries})
            return bt.common.Status.RUNNING
        return result

    def _navigate(self, station, reverse=False):
        self.command.bed_angle = 0.
        if self.state['bed_angle'] > math.radians(2):
            return bt.common.Status.RUNNING
        if self.node.resources.owners.get('main_corridor') != self.id:
            self.fail('route_reservation_lost')
            return bt.common.Status.RUNNING
        equipment = self.equipment()
        if equipment is None or not equipment['zone_clear']:
            self.cancel_motion()
            return bt.common.Status.RUNNING
        key = (station, reverse)
        if self.goal != key:
            self.cancel_motion()
            self.goal, self.motion_status = key, 'planning'
            self.planning_attempts = 0
        if self.motion_status == 'terminal_alignment_failed':
            return bt.common.Status.FAILURE
        if self.motion_status == 'complete':
            target = self.node.stations[station]
            record = dict(station=station, task=self.task, time=self.node.now,
                          position_error=float(np.linalg.norm(self.vector[:2]-target[:2])),
                          yaw_error=abs(float(wrap(self.vector[2]-target[2]))), speed=self.state['speed'])
            self.stops.append(record)
            self.node.event(self, 'station_reached', record)
            self.cancel_motion()
            return bt.common.Status.SUCCESS
        if self.node.now - self.phase_start > 300:
            self.fail('navigation_timeout:' + station)
            return bt.common.Status.RUNNING
        if self.follower is None and not self.segments and self.future is None:
            target = self.node.stations[station]
            if reverse:
                try:
                    segment = straight_dock(self.vector, target)
                    if np.min(clearance(dense_path(segment.points), self.node.obstacles(self.id), self.node.bounds)) < .098:
                        raise ValueError('docking swept volume is occupied')
                    self.segments.append(segment)
                    self.publish_global(segment.points)
                except ValueError as e:
                    self.fail(str(e))
            elif self.node.planner_active and self.node.now >= self.next_plan_time:
                self.node.publish_map(self.id)
                # Give the static costmap two update periods to consume the new vehicle exclusion.
                self.future = ('map_wait', self.node.now + .25)
        if isinstance(self.future, tuple):
            if self.node.now >= self.future[1]:
                goal = ComputePathToPose.Goal()
                goal.start = pose_message(self.vector, self.node.now)
                target = self.node.stations[station]
                anchor = target.copy()
                anchor[:2] -= 1.2 * np.array([math.cos(target[2]), math.sin(target[2])])
                goal.goal = pose_message(anchor, self.node.now)
                goal.use_start = True
                goal.planner_id = 'Maneuver' if '/load_approach' in station or self.planning_attempts > 0 or self.force_maneuver else 'Forward'
                self.future = self.node.planner.send_goal_async(goal)
            return bt.common.Status.RUNNING
        if self.future is not None and self.future.done():
            try:
                value = self.future.result()
                if hasattr(value, 'accepted'):
                    if not value.accepted:
                        raise ValueError('planner rejected goal')
                    self.plan_handle = value
                    self.future = value.get_result_async()
                else:
                    result = value.result
                    if result.error_code != 0:
                        raise ValueError('Smac error ' + str(result.error_code))
                    points = []
                    for pose in result.path.poses:
                        p, q = pose.pose.position, pose.pose.orientation
                        yaw = math.atan2(2 * (q.w * q.z + q.x * q.y), 1 - 2 * (q.y*q.y + q.z*q.z))
                        points.append([p.x, p.y, yaw])
                    target = self.node.stations[station]
                    final = np.asarray(points[-1])
                    if abs(float(wrap(final[2]-target[2]))) > math.radians(3):
                        raise ValueError('global terminal heading mismatch')
                    tail = np.column_stack([np.linspace(final[0],target[0],49),
                                            np.linspace(final[1],target[1],49),np.full(49,target[2])])
                    points = np.vstack([points,tail[1:]])
                    segments = split_path(points)
                    if np.min(clearance(dense_path(np.asarray(points)), self.node.obstacles(self.id), self.node.bounds)) < .075:
                        raise ValueError('global footprint validation failed')
                    self.segments.extend(segments)
                    self.future, self.plan_handle = None, None
                    self.publish_global(np.asarray(points))
            except Exception as e:
                self.future, self.plan_handle = None, None
                self.planning_attempts += 1
                self.next_plan_time = self.node.now + 1.
                self.node.event(self, 'planning_retry', str(e))
                if self.planning_attempts >= 3:
                    self.fail('global_planning_failed:' + str(e))
        return bt.common.Status.RUNNING

    def track(self, dt):
        if self.fault or self.node.paused or self.node.auto_hold or self.node.manual_hold or self.node.finished:
            return
        if self.follower is None and self.segments:
            segment=self.segments.popleft()
            self.follower = Follower(segment, terminal=not self.segments)
            self.motion_status = 'tracking'
            self.blocked_since = None
        if self.follower is None:
            return
        equipment = self.equipment()
        if not equipment or not equipment['zone_clear']:
            self.cancel_motion()
            return
        vmax = .15 if self.follower.segment.direction < 0 else (.3 if self.state['payload_mass'] > .5 else .4)
        speed, steering, status = self.follower.update(self.vector, self.node.now, dt,
                                                      self.node.obstacles(self.id), self.node.bounds, vmax)
        self.motion_status = status
        self.command.speed, self.command.steering = speed, steering
        self.command.brake = abs(speed) < .001
        self.errors.append(self.follower.error)
        self.optimize_times.append(self.follower.local.elapsed)
        if self.follower.reference is not None:
            self.publish_local(self.follower.reference)
        if status == 'arrived':
            self.follower = None
            if not self.segments:
                self.motion_status = 'complete'
        elif status == 'terminal_alignment_failed':
            self.command.speed = 0.
            self.command.brake = True
        elif status in ('local_plan_invalid', 'collision_prediction'):
            if self.blocked_since is None:
                self.blocked_since = self.node.now
            if self.node.now - self.blocked_since > 3:
                self.node.event(self, 'blocked', status)
                goal = self.goal
                self.cancel_motion()
                self.goal = goal
                self.next_plan_time = self.node.now + 1
        else:
            self.blocked_since = None

    def publish_global(self, points):
        path = RosPath()
        path.header.frame_id, path.header.stamp = 'map', stamp(self.node.now)
        path.poses = [pose_message(p, self.node.now) for p in points]
        self.global_pub.publish(path)
        self.node.event(self, 'path', {'station': self.goal[0], 'points': len(points)})

    def publish_local(self, points):
        path = RosPath()
        path.header.frame_id, path.header.stamp = 'map', stamp(self.node.now)
        path.poses = [pose_message(p, self.node.now) for p in points]
        self.local_pub.publish(path)
        trajectory = Trajectory()
        trajectory.header = path.header
        trajectory.plan_id = self.task + ':' + self.phase
        trajectory.direction = self.follower.segment.direction
        for i, p in enumerate(points):
            point = TrajectoryPoint()
            point.x, point.y, point.yaw, point.speed, point.steering = map(float, p)
            point.time_from_start = i * .15
            trajectory.points.append(point)
        self.trajectory_pub.publish(trajectory)

    def dump(self):
        self.command.bed_angle = self.dump_target()
        equipment = self.equipment()
        if self.node.resources.owners.get('dump_station') != self.id or not equipment or not equipment['zone_clear']:
            self.command.bed_angle = self.state['bed_angle']
            return bt.common.Status.RUNNING
        self.command.dump_authorized = True
        pose = self.node.stations['dump']
        if np.linalg.norm(self.vector[:2] - pose[:2]) > .05 or abs(self.state['speed']) > .02:
            self.fail('dump_pose_or_brake_invalid')
            return bt.common.Status.RUNNING
        if not self.state['payload_valid']:
            self.fail('payload_sensor_invalid')
            return bt.common.Status.RUNNING
        if self.state['bed_angle'] >= math.radians(49) and self.state['payload_mass'] < max(.5, .02 * self.dump_mass):
            self.empty_for += .1
        else:
            self.empty_for = 0.
        if self.empty_for >= 1.:
            self.node.event(self, 'unloaded', {'before': self.dump_mass, 'remaining': self.state['payload_mass']})
            return bt.common.Status.SUCCESS
        if self.node.now - self.phase_start > 30:
            self.fail('unloading_timeout')
        return bt.common.Status.RUNNING

    def dump_target(self):
        # Give retained grains a second gravity-assisted discharge angle, below the 55-degree stop.
        return math.radians(54.5 if self.node.now-self.phase_start > 10 else 50)

    def lower(self):
        self.command.bed_angle = 0.
        if self.state['bed_angle'] < math.radians(2):
            return bt.common.Status.SUCCESS
        if self.node.now - self.phase_start > 20:
            self.fail('lowering_timeout')
        return bt.common.Status.RUNNING

    def complete(self):
        goal = self.node.stations[self.id + '/load']
        position = float(np.linalg.norm(self.vector[:2] - goal[:2]))
        yaw = abs(float(wrap(self.vector[2] - goal[2])))
        self.completed += 1
        self.completed_records.append(dict(task=self.task, time=self.node.now, position_error=position, yaw_error=yaw))
        self.node.resources.release(self.id)
        self.node.event(self, 'cycle_complete', self.completed_records[-1])
        self.cycle += 1
        self.empty_for, self.dump_mass = 0., 0.
        return bt.common.Status.SUCCESS

    def release_dump(self):
        self.node.resources.release_resources(self.id, ('dump_station', 'dump_corridor'))
        return bt.common.Status.SUCCESS


class Fleet(Node):
    def __init__(self):
        super().__init__('truck_fleet')
        self.declare_parameter('fixture', False)
        self.declare_parameter('fixture_auto_equipment', True)
        self.declare_parameter('cycles', 10)
        self.declare_parameter('autostart', True)
        self.declare_parameter('output_dir', '/tmp/truck_control')
        self.fixture = self.get_parameter('fixture').value
        self.fixture_auto_equipment = self.get_parameter('fixture_auto_equipment').value
        self.target_cycles = self.get_parameter('cycles').value
        self.paused = not self.get_parameter('autostart').value
        self.output = Path(self.get_parameter('output_dir').value)
        self.output.mkdir(parents=True, exist_ok=True)
        self.events = (self.output / 'events.jsonl').open('w')
        self.csv_file = (self.output / 'odometry.csv').open('w')
        self.csv = csv.writer(self.csv_file)
        self.csv.writerow(['time', 'id', 'phase', 'x', 'y', 'yaw', 'speed', 'steering', 'bed_angle',
                           'payload_mass', 'watchdog', 'clearance', 'tracking_error', 'obstacle_contacts'])
        self.resources = ResourceManager()
        self.vehicles = {id_: Vehicle(self, id_) for id_ in ('truck_1', 'truck_2')}
        self.equipment = {}
        self.session = ''
        self.now, self.last_tick, self.last_tree = 0., -1., -1.
        self.next_control_tick = 0.
        self.frame = None
        self.stations, self.bounds = {}, None
        self.last_received = time.monotonic()
        self.finished = False
        self.operator_sequence = 0
        self.auto_hold = False
        self.recovery_frames = 0
        self.recovery_start = None
        self.manual_hold = False
        self.fixture_zone_clear = True
        self.min_clearance = math.inf
        self.planner = ActionClient(self, ComputePathToPose, '/compute_path_to_pose')
        self.lifecycle = self.create_client(ChangeState, '/planner_server/change_state')
        self.lifecycle_future, self.lifecycle_stage = None, 0
        self.planner_active = False
        self.map_owner = 'truck_1'
        qos = QoSProfile(depth=1, durability=DurabilityPolicy.TRANSIENT_LOCAL, reliability=ReliabilityPolicy.RELIABLE)
        self.map_pub = self.create_publisher(OccupancyGrid, '/truck_map', qos)
        self.status_pub = self.create_publisher(String, '/truck_fleet/status', 1)
        self.create_subscription(String, '/truck_scene', self.on_scene, 1)
        self.create_subscription(EquipmentStatus, '/equipment/status', self.on_equipment, 10)
        self.create_service(Trigger, '/truck_fleet/pause', self.pause)
        self.create_service(Trigger, '/truck_fleet/resume', self.resume)
        self.create_service(Trigger, '/truck_fleet/acknowledge_fault', self.acknowledge_fault)
        self.create_timer(.05, self.wall_watchdog, clock=Clock(clock_type=ClockType.STEADY_TIME))

    def event(self, vehicle, kind, value):
        record = dict(time=self.now, vehicle=vehicle.id, task=vehicle.task, event=kind, value=value)
        self.events.write(json.dumps(record, ensure_ascii=False) + '\n')
        self.events.flush()
        if kind in ('phase', 'fault', 'cycle_complete', 'planning_retry', 'blocked'):
            self.get_logger().info(json.dumps(record, ensure_ascii=False))

    def on_equipment(self, msg):
        if msg.truck_id in self.vehicles:
            self.equipment[msg.truck_id] = msg

    def obstacles(self, exclude):
        obstacles = [[o[k] for k in ('xmin', 'ymin', 'xmax', 'ymax')] for o in self.frame['obstacles']]
        for id_, vehicle in self.vehicles.items():
            if id_ != exclude and vehicle.state is not None:
                corners = footprint(vehicle.vector)
                obstacles.append([*corners.min(axis=0), *corners.max(axis=0)])
        return obstacles

    def publish_map(self, exclude):
        self.map_owner = exclude
        grid = OccupancyGrid()
        grid.header.frame_id, grid.header.stamp = 'map', stamp(self.now)
        xmin, ymin, xmax, ymax = self.bounds
        resolution = .05
        width, height = math.ceil((xmax-xmin)/resolution), math.ceil((ymax-ymin)/resolution)
        grid.info.resolution, grid.info.width, grid.info.height = resolution, width, height
        grid.info.origin.position.x, grid.info.origin.position.y = xmin, ymin
        grid.info.origin.orientation.w = 1.
        values = np.zeros((height, width), dtype=np.int8)
        # Boundary cells form physical walls. Outside the known floor is never traversable.
        values[[0, -1], :] = 100
        values[:, [0, -1]] = 100
        for a, b, c, d in self.obstacles(exclude):
            x0, x1 = max(0, math.floor((a-xmin)/resolution)), min(width, math.ceil((c-xmin)/resolution))
            y0, y1 = max(0, math.floor((b-ymin)/resolution)), min(height, math.ceil((d-ymin)/resolution))
            values[y0:y1, x0:x1] = 100
        grid.data = values.ravel().tolist()
        self.map_pub.publish(grid)

    def activate_planner(self):
        if self.planner_active or self.lifecycle_stage < 0 or not self.lifecycle.service_is_ready():
            return
        if self.lifecycle_future is None:
            request = ChangeState.Request()
            request.transition.id = 1 if self.lifecycle_stage == 0 else 3
            self.lifecycle_future = self.lifecycle.call_async(request)
        elif self.lifecycle_future.done():
            if not self.lifecycle_future.result().success:
                self.get_logger().error('Planner lifecycle transition failed')
                self.paused = True
                self.lifecycle_stage = -1
                return
            self.lifecycle_stage += 1
            self.lifecycle_future = None
            if self.lifecycle_stage == 2:
                self.planner_active = True
                self.get_logger().info('Smac planner activated')

    def on_scene(self, msg):
        frame = json.loads(msg.data)
        self.last_received = time.monotonic()
        if self.session and frame['session'] != self.session:
            self.paused = True
            for vehicle in self.vehicles.values():
                vehicle.fail('unity_session_changed')
        self.session = frame['session']
        self.frame, self.now = frame, frame['time']
        if frame.get('operator_sequence', 0) > self.operator_sequence:
            self.operator_sequence = frame['operator_sequence']
            if frame['operator_paused'] or self.clear_recoverable_faults():
                self.paused = frame['operator_paused']
        self.bounds = frame['bounds']
        self.stations = {s['id']: np.array([s['x'], s['y'], s['yaw']]) for s in frame['stations']}
        for state in frame['trucks']:
            self.vehicles[state['id']].state = state
        self.manual_hold=any(not v.state.get('automatic',True) for v in self.vehicles.values())
        if self.auto_hold:
            if self.recovery_start is None:
                self.recovery_start = self.now
            self.recovery_frames += 1
            confirmed = all(abs(v.state['speed'])<.02 and v.state['brake'] and
                            v.state['task']==v.task and v.state['obstacle_contacts']==0
                            for v in self.vehicles.values())
            if self.recovery_frames >= 3 and self.now-self.recovery_start>=.15 and confirmed:
                self.auto_hold = False
                for vehicle in self.vehicles.values():
                    self.event(vehicle,'pose_revalidated','Stopped, same task/session, resources retained.')
        if self.last_tick >= 0 and self.now+1e-5 < self.next_control_tick and not frame['manual_stepping']:
            return
        if not frame['manual_stepping']:
            while self.next_control_tick <= self.now+1e-5:
                self.next_control_tick += .05
        dt = .05 if self.last_tick < 0 else min(.1, max(.001, self.now - self.last_tick))
        self.last_tick = self.now
        if self.lifecycle_stage == 0:
            self.publish_map(self.map_owner)
        self.activate_planner()
        for vehicle in self.vehicles.values():
            vehicle.command = vehicle.make_command()
        if self.paused or self.auto_hold or self.manual_hold:
            for vehicle in self.vehicles.values():
                vehicle.cancel_motion()
                vehicle.phase_start += dt
        elif self.now - self.last_tree >= .099 or self.last_tree < 0:
            for vehicle in self.vehicles.values():
                if vehicle.fault:
                    vehicle.cancel_motion()
                else:
                    vehicle.tree.tick()
            self.last_tree = self.now
        else:
            # Discrete bed/loading actions persist between behavior-tree ticks.
            for vehicle in self.vehicles.values():
                if vehicle.phase == 'RaiseAndEmptyBed' and not vehicle.fault and not self.finished:
                    vehicle.command.bed_angle = vehicle.dump_target()
                    vehicle.command.dump_authorized = True
                elif vehicle.phase in ('LowerBed', 'WaitLoadingComplete'):
                    vehicle.command.bed_angle = 0.
                    vehicle.command.fixture_load = self.fixture and frame['fixture_enabled'] and vehicle.phase == 'WaitLoadingComplete'
        for vehicle in self.vehicles.values():
            vehicle.track(dt)
            vehicle.command.phase,vehicle.command.fault=vehicle.phase,vehicle.fault
            vehicle.command_pub.publish(vehicle.command)
            margin = float(clearance(vehicle.vector, self.obstacles(vehicle.id), self.bounds)[0])
            self.min_clearance = min(self.min_clearance, margin)
            error = vehicle.errors[-1] if vehicle.errors else 0.
            s = vehicle.state
            self.csv.writerow([self.now, vehicle.id, vehicle.phase, s['x'], s['y'], s['yaw'], s['speed'],
                               s['steering'], s['bed_angle'], s['payload_mass'], s['watchdog'], margin, error,
                               s['obstacle_contacts']])
        self.csv_file.flush()
        if self.target_cycles > 0 and all(v.completed >= self.target_cycles for v in self.vehicles.values()):
            self.finished = True
        status = dict(time=self.now, paused=self.paused, automatic_hold=self.auto_hold, manual_hold=self.manual_hold, finished=self.finished,
                      resources=self.resources.owners,
                      vehicles={k: dict(task=v.task, phase=v.phase, fault=v.fault,
                                        completed=v.completed, motion=v.motion_status,
                                        optimizer_reason=v.follower.local.reason if v.follower else '',
                                        optimizer_seconds=v.follower.local.elapsed if v.follower else 0.) for k, v in self.vehicles.items()})
        self.status_pub.publish(String(data=json.dumps(status)))
        (self.output / 'status.json').write_text(json.dumps(status, indent=2))
        if self.finished or any(v.fault for v in self.vehicles.values()):
            self.write_summary()

    def write_summary(self):
        summary = dict(finished=self.finished, simulation_time=self.now, fixture=self.fixture,
                       minimum_clearance=self.min_clearance, vehicles={})
        if self.frame:
            summary['stations'] = self.frame['stations']
            summary['bounds'] = self.frame['bounds']
            summary['obstacles'] = self.frame['obstacles']
            summary['material_profile'] = self.frame.get('material_profile', 'scene_original')
            summary['fixture_added_mass'] = self.frame.get('fixture_added_mass', 0)
            summary['fixture_cleared_mass'] = self.frame.get('fixture_cleared_mass', 0)
            summary['dynamic_soil_mass'] = self.frame.get('dynamic_soil_mass', 0)
            summary['solid_cargo_mass'] = self.frame.get('solid_cargo_mass', 0)
        for id_, v in self.vehicles.items():
            summary['vehicles'][id_] = dict(completed=v.completed, fault=v.fault, phase=v.phase,
                contact_observed=bool(v.state and v.state['contact_observed']),
                obstacle_contacts=v.state['obstacle_contacts'] if v.state else None,
                tracking_rmse=float(np.sqrt(np.mean(np.square(v.errors)))) if v.errors else None,
                optimization_p95=float(np.percentile(v.optimize_times, 95)) if v.optimize_times else None,
                material={k:v.state.get(k) if v.state else None for k in
                          ('particle_cohesion','terrain_cohesion','particle_size_scaling')},
                cycles=v.completed_records, stops=v.stops)
        (self.output / 'summary.json').write_text(json.dumps(summary, indent=2))

    def wall_watchdog(self):
        if self.frame is not None and not self.finished and time.monotonic() - self.last_received > .2:
            self.auto_hold = True
            self.recovery_frames = 0
            self.recovery_start = None

    def pause(self, request, response):
        self.paused = True
        response.success, response.message = True, 'Paused; occupied resources remain reserved.'
        return response

    def resume(self, request, response):
        if any(v.fault for v in self.vehicles.values()):
            response.success, response.message = False, 'Resolve the latched fault and restart the mission.'
        else:
            self.paused = False
            response.success, response.message = True, 'Resumed; motion is replanned from measured state.'
        return response

    def clear_recoverable_faults(self):
        for vehicle in self.vehicles.values():
            if not vehicle.fault:
                continue
            state=vehicle.state
            if (state is None or abs(state['speed'])>=.02 or not state['brake'] or
                    state['obstacle_contacts']>0 or vehicle.fault=='unity_session_changed'):
                return False
            if vehicle.fault=='unloading_timeout' and (not state['payload_valid'] or
                    state['payload_mass']>=max(.5,.02*vehicle.dump_mass)):
                return False
        for vehicle in self.vehicles.values():
            if vehicle.fault:
                self.event(vehicle,'fault_acknowledged',vehicle.fault)
                vehicle.fault=''
                vehicle.phase_start=self.now
                vehicle.empty_for=0.
                vehicle.docking_retries=0
                vehicle.cancel_motion()
        return True

    def acknowledge_fault(self, request, response):
        response.success=self.clear_recoverable_faults()
        response.message=('Fault acknowledged; task checkpoint and occupied resources retained.' if response.success
                          else 'Fault conditions persist; vehicle remains stopped.')
        return response

    def destroy_node(self):
        self.write_summary()
        self.events.close()
        self.csv_file.close()
        return super().destroy_node()


def main():
    rclpy.init()
    node = Fleet()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()
