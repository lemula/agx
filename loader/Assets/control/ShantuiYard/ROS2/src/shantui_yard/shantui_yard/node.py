"""Sole ROS 2 command publisher. Live input is disarmed unless explicitly enabled."""
import math
import os
import time
import rclpy
from geometry_msgs.msg import PoseStamped
from nav_msgs.msg import Path
from rclpy.node import Node
from shantui_interfaces.msg import YardState, YardCommand
from .mission import Mission


def path_message(pair, stamp):
    """Map-frame route for RViz, sampled at ~30 cm. Preserve both endpoints."""
    path = Path()
    path.header.frame_id, path.header.stamp = 'map', stamp
    for leg in pair:
        for state in (*leg.states[:-1:30], leg.states[-1]):
            pose = PoseStamped()
            pose.header = path.header
            pose.pose.position.x, pose.pose.position.y = map(float, state[:2])
            pose.pose.orientation.z = math.sin(state[2]/2)
            pose.pose.orientation.w = math.cos(state[2]/2)
            path.poses.append(pose)
    return path


class Controller(Node):
    def __init__(self, namespace='/shantui', simulation=False, indoor=False, steps=None):
        super().__init__('yard_controller', namespace=namespace)
        self.sim = simulation
        self.armed = simulation or self.declare_parameter('armed', False).value
        obf_world = self.declare_parameter('obf_world_model',
                                           os.environ.get('SHANTUI_OBF_WORLD', '')).value
        obf_policy = self.declare_parameter('obf_policy',
                                            os.environ.get('SHANTUI_OBF_POLICY', '')).value
        fill_law = None
        if steps and (obf_world or obf_policy or float(os.environ.get('SHANTUI_OBF_ACTION_NOISE') or 0)):
            raise RuntimeError('Dispatch requires the deterministic admittance backend')
        if obf_world or obf_policy:
            if not obf_world or not obf_policy:
                raise RuntimeError('obf_world_model and obf_policy must be provided together')
            from shantui_obf.policy import load_law
            fill_law = load_law(obf_world, obf_policy)
        else:
            noise = float(os.environ.get('SHANTUI_OBF_ACTION_NOISE', '0') or 0.)
            if noise > 0.:
                from shantui_obf.perturb import NoisyAdmittance
                seed = int(os.environ.get('SHANTUI_OBF_ACTION_SEED', '1173'))
                fill_law = NoisyAdmittance(noise, seed)
        self.mission = Mission(indoor=indoor or self.declare_parameter('indoor', False).value,
                               fill_law=fill_law, steps=steps)
        self.tx = self.create_publisher(YardCommand, 'command', 1)
        self.routes = {}
        if self.mission.indoor:
            self.routes = {key:self.create_publisher(Path, topic, 1)
                           for key,topic in [('reference','global_path'), ('active','local_path')]}
        self.route_state = None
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
        if self.mission.skills:
            self.mission.skills.observe(m, self.mission.receiver)
        if not self.fault:
            try:
                self.mission.update(m, cmd)
                if time.monotonic() - now > (.35 if self.sim else .05):
                    self.fault = 'Controller timeout'
                elif self.mission.skills:
                    self.mission.skills.feedback(cmd)
            except Exception as exc:
                self.fault = str(exc) or type(exc).__name__
        if self.fault:
            cmd = YardCommand(tick=m.tick, stamp=m.stamp, stage='Fault', hold=True,
                              done=True, reason=self.fault, cycle=self.mission.cycle,
                              delivered=self.mission.delivered)
        self.tx.publish(cmd)
        if self.fault and self.mission.skills:
            # A broken feedback channel must never suppress the hold command.
            try:
                self.mission.skills.feedback(cmd)
            except Exception as exc:
                self.get_logger().error(f'Skill feedback failed: {type(exc).__name__}')
        if self.routes:
            moving = cmd.stage in ('ToBay','ReturnPark','ExitBay','EnterDock','ExitDock','EnterBay') and not cmd.hold
            state = cmd.stage if moving else '', cmd.replans, cmd.detour, cmd.waiting
            if state != self.route_state or m.tick % 100 == 0:
                self.route_state = state
                for key, pub in self.routes.items():
                    if pub.get_subscription_count():
                        show = moving and not (cmd.waiting and key=='active')
                        legs = getattr(self.mission.local, key) if show else ()
                        pub.publish(path_message(legs, m.stamp))


def main():
    rclpy.init()
    node = Controller()
    try:
        rclpy.spin(node)
    finally:
        node.tx.publish(YardCommand(hold=True, done=True, reason='Shutdown'))
        node.destroy_node()
        rclpy.try_shutdown()
