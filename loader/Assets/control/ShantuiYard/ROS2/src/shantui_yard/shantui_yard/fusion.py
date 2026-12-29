"""ROS 2 perception. The algorithm consumes only driver messages, never Unity transforms."""
import math
import os
import numpy as np
from rclpy.node import Node
from sensor_msgs.msg import Image, PointCloud2, LaserScan, Imu
from nav_msgs.msg import Odometry
from shantui_interfaces.msg import YardState, ObstacleTrack, PileSlice
from shantui_perception.obstacles import Obstacles
from shantui_perception.localization import Localization
from shantui_perception.face import measure_face
from shantui_perception.cloud import hazard, sand_ranges, hopper
from shantui_perception.vision import placard, sand_color, headroom
from shantui_perception import toe_range

CHANNELS = {'scan': LaserScan, 'points': PointCloud2, 'camera/image_raw': Image,
            'hopper/depth': Image, 'imu': Imu, 'spinning': PointCloud2}
IMAGE = 'camera/image_raw'
DEPTH = 'hopper/depth'


class Fusion(Node):
    def __init__(self, ns, steps=None, *, prior=None):
        super().__init__('indoor_perception', namespace=ns)
        self.frames = {}
        self.times = {}
        for name, msg in CHANNELS.items():
            self.create_subscription(msg, name, lambda data, k=name: self.receive(k, data), 1)
        self.state = self.create_publisher(YardState, 'state', 1)
        self.odom = self.create_publisher(Odometry, 'localization', 1)
        self.steps, self.cycle = steps, 1
        self.mapper = None
        mode = os.environ.get('YARD_LOCALIZER') or 'walls'
        if mode == 'walls':
            self.loc = Localization(prior=prior) if prior is not None else Localization()
        else:
            from shantui_localization.pipeline import Pipeline
            from shantui_localization.outputs import Outputs
            self.outputs = Outputs(self)
            self.mapper = Pipeline(ns, mode, prior, output=os.environ.get('YARD_OUTPUT'))
            self.loc = self.mapper
        self.objects = Obstacles()
        self.tracks = []
        self.marker = -1
        self.clearance = 0.
        self.toe_x = self.toe_y = 0.
        self.toe = self.face = self.center = self.depth = 0.
        self.level_tick = -100
        self.destination = ''
        self.last_stage = ''

    def select(self, cycle):
        if cycle == self.cycle:
            return
        if cycle != self.cycle + 1 or cycle > len(self.steps):
            raise RuntimeError('Unexpected dispatch sequence')
        self.cycle = cycle
        self.toe = self.toe_x = self.toe_y = 0.
        self.destination = ''
        # A fresh overhead sample is compulsory at each change of channel.
        self.level_tick = -1000

    def receive(self, channel, msg):
        stamp = msg.header.stamp
        self.times[channel] = stamp.sec*100+stamp.nanosec//10_000_000
        self.frames[channel] = msg

    def diagnostics(self):
        l = self.loc
        obs = self.tracks[0] if self.tracks else (0.,)*5
        return dict(obs_x=obs[0], obs_y=obs[1], obs_vx=obs[2], obs_vy=obs[3], obs_r=obs[4],
                    est_x=l.x, est_y=l.y, est_yaw=l.yaw, est_speed=l.speed,
                    match_m=l.rmse if math.isfinite(l.rmse) else -1., inliers=l.inliers,
                    scan_tick=self.times.get('scan',-1), cloud_tick=self.times.get('points',-1),
                    image_tick=self.times.get(IMAGE,-1), marker=self.marker, toe_m=self.toe, toe_x=self.toe_x, toe_y=self.toe_y,
                    face_m=self.face, center_m=self.center, clearance_m=self.clearance, depth_m=self.depth)

    def process(self, m, stage):
        step = self.steps[self.cycle-1] if self.steps else None
        source, receiver = (step['source'], step['hopper']) if step else ('S02', 'H03')
        t = m.tick
        f, times = self.frames, self.times
        for k, age in [('scan',15), ('points',15), (IMAGE,55), (DEPTH,35), ('imu',0)]:
            if not 0 <= t-times.get(k,-100) <= age:
                raise RuntimeError(k+' expired')
        ring = f['scan'].ranges if times['scan'] == t else None
        if self.mapper:
            sweep = f['spinning'] if times.get('spinning') == t else None
            image = (np.frombuffer(f[IMAGE].data, np.uint8).reshape(320,480,3)
                     if times.get(IMAGE) == t else None)
            pose = self.mapper.update(t, m.wheel_speed, f['imu'], ring, sweep, image, stage)
        else:
            pose = self.loc.update(t, m.wheel_speed, f['imu'].angular_velocity.z, ring)
        # Keep scan matching continuous, but express outgoing headings in the
        # canonical map interval even after a U-turn across the branch cut.
        pose = pose[0], pose[1], math.remainder(pose[2], math.tau)
        m.x, m.y, m.yaw = pose
        m.speed = float(self.loc.speed)
        odom = Odometry()
        odom.header.stamp, odom.header.frame_id = m.stamp, 'map'
        odom.child_frame_id = 'rear_axle'
        odom.pose.pose.position.x, odom.pose.pose.position.y = m.x, m.y
        odom.pose.pose.orientation.z = math.sin(.5*m.yaw)
        odom.pose.pose.orientation.w = math.cos(.5*m.yaw)
        odom.twist.twist.linear.x = m.speed
        if self.mapper:
            self.outputs.publish(m, self.mapper)
            for i,a in enumerate((0,1,5)):
                for j,b in enumerate((0,1,5)):
                    odom.pose.covariance[a*6+b] = float(self.mapper.covariance[i,j])
            for i in (2,3,4):
                odom.pose.covariance[7*i] = 1.e6
        self.odom.publish(odom)

        # The bucket obscures the overhead camera on the final approach. Retain the
        # verified pre-lift capacity only for this single discharge and rescan on exit.
        occluded = stage in ('Dock', 'Tip', 'RollBack', 'BackClear')
        if times[DEPTH] == t and not occluded:
            self.depth = headroom(np.frombuffer(f[DEPTH].data, '<f4').reshape(82,62))
            self.level_tick = t
        # After clearing the rim, do not reuse the pre-tip value. The sensor
        # driver must trigger a fresh depth exposure before lowering starts.
        if stage == 'LowerClear' and self.last_stage == 'BackClear' and self.level_tick != t:
            raise RuntimeError('Missing post-discharge depth frame')
        if t-self.level_tick > (1800 if occluded else 100):
            raise RuntimeError(f'{receiver} level expired')
        m.free_height = self.depth

        scan = stage == 'Scan'
        docking = stage == 'Raise' and self.last_stage != 'Raise'
        if scan or docking:
            if times[IMAGE] != t or times['points'] != t:
                raise RuntimeError('Missing synchronized station observations')
        if times[IMAGE] == t:
            pixels = np.frombuffer(f[IMAGE].data, np.uint8).reshape(320,480,3)
            self.marker = placard(pixels, pile=scan)
        if times['points'] == t:
            p = np.frombuffer(f['points'].data, '<f4').reshape(-1,3)
            self.clearance = hazard(p, pose, m.speed, m.gamma, stage,
                                    bay_x=-12.3 if source == 'S01' else 0.,
                                    dock_y=step['dock_y'] if step else -7.8)
            if self.clearance <= 0.:
                raise RuntimeError(f'Obstacle in swept path: {self.clearance:.2f} m stopping margin')
            self.tracks = self.objects.update(t, p, pose)
            monitor = stage in ('Lower', 'Approach') and t % 20 == 0
            if step and (scan or monitor or (stage == 'Seal' and self.last_stage != 'Seal')):
                m.face_tick, m.face_source = t, source
                m.profile = [PileSlice(x=x, toe_y=y, slope=s, height=h)
                             for x,y,s,h in measure_face(p, pose, -12.3 if source == 'S01' else 0.)]
            if scan:
                self.destination = ''
                self.face = self.center = 0.
                if self.marker != int(source[1:]):
                    raise RuntimeError(f'{source}: invalid or ambiguous tag {self.marker}')
                color = sand_color(pixels)
                if source == 'S01':
                    if color > .18:
                        raise RuntimeError('S01: unexpected sand appearance')
                elif color < .04:
                    raise RuntimeError(f'S02: dry sand colour not confirmed ({color:.4f})')
                m.scan = sand_ranges(p,m.reach)
                self.toe = toe_range(m.scan)
                # Rear-axle map coordinates of this pass's measured contact line.
                self.toe_x = m.x + (m.reach+self.toe)*math.cos(m.yaw)
                self.toe_y = m.y + (m.reach+self.toe)*math.sin(m.yaw)
            if docking:
                if self.marker != 10 + int(receiver[1:]):
                    raise RuntimeError(f'{receiver}: invalid or ambiguous tag {self.marker}')
                self.face, self.center = hopper(p)
                if abs(self.face-5.8) > .22 or abs(self.center) > .20:
                    raise RuntimeError(f'{receiver} measured docking pose outside tolerance')
                self.destination = f'H{self.marker-10:02d}'
        m.clear = self.clearance > 0.
        m.obstacle_tick = times['points']
        m.obstacles = [ObstacleTrack(x=x,y=y,vx=vx,vy=vy,radius=r)
                       for x,y,vx,vy,r in self.tracks]
        m.hopper_id = self.destination
        self.last_stage = stage
        self.state.publish(m)
