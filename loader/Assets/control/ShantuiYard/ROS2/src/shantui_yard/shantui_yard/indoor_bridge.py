"""Unity transport, SI sensor simulation and lockstep ROS 2 executor."""
import base64
import json
import math
import os
import sys
import time
import cv2
import numpy as np
import rclpy
from rclpy.executors import SingleThreadedExecutor
from sensor_msgs.msg import Image, PointCloud2, PointField, LaserScan, Imu
from shantui_interfaces.msg import YardState, YardCommand
from .node import Controller
from .fusion import Fusion, CHANNELS, IMAGE, DEPTH
from .observation_log import ObservationLog, snapshot


def unpack(packet):
    """Decode compact wire frames into standard ROS messages."""
    t = packet['tick']
    m = YardState(tick=t, enabled=packet['enabled'], valid=packet['valid'], stop=packet['stop'])
    for name in ('wheel_speed','gamma','lift','curl','split','left_n','right_n',
                 'curl_n','lip_height','heel_height','reach','hopper_kg'):
        setattr(m, name, float(packet[name]))
    if 'scales_ready' in packet:
        m.scales_ready = packet['scales_ready']
        m.h03_kg, m.h04_kg = float(packet['h03_kg']), float(packet['h04_kg'])
    m.stamp.sec, part = divmod(t, 100)
    m.stamp.nanosec = part*10_000_000
    gyro = Imu()
    gyro.angular_velocity.z = float(packet['gyro'])
    gyro.orientation_covariance[0] = -1.
    gyro.linear_acceleration_covariance[0] = -1.
    frames = {'imu':gyro}
    if packet.get('imu6'):
        ax,ay,az,gx,gy,gz = map(float,packet['imu6'])
        gyro.linear_acceleration.x, gyro.linear_acceleration.y, gyro.linear_acceleration.z = ax,ay,az
        gyro.angular_velocity.x, gyro.angular_velocity.y, gyro.angular_velocity.z = gx,gy,gz
        for i in (0,4,8):
            gyro.linear_acceleration_covariance[i] = .006**2
            gyro.angular_velocity_covariance[i] = .0002**2
    if packet.get('lio'):
        from shantui_localization.transport import cloud_message
        frames['spinning'] = cloud_message(packet['lio'])
    decode = base64.b64decode
    if packet.get('laser'):
        r = LaserScan(angle_min=0.,angle_increment=math.pi/360, angle_max=719*math.pi/360,
                      range_min=.25,range_max=90.,scan_time=.1)
        r.ranges.frombytes(decode(packet['laser']))
        frames['scan'] = r
    if packet.get('cloud'):
        data = decode(packet['cloud'])
        fields = [PointField(name=name,offset=i*4,datatype=PointField.FLOAT32,count=1)
                  for i,name in enumerate('xyz')]
        points = PointCloud2(height=1,width=len(data)//12,fields=fields,point_step=12,
                             row_step=len(data),is_dense=True)
        points.data.frombytes(data)
        frames['points'] = points
    if packet.get('rgb'):
        bgr = cv2.imdecode(np.frombuffer(decode(packet['rgb']), np.uint8), cv2.IMREAD_COLOR)
        rgb = Image(width=480,height=320,step=1440,encoding='rgb8')
        rgb.data.frombytes(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB).tobytes())
        frames[IMAGE] = rgb
    if packet.get('depth'):
        depth = Image(width=62,height=82,step=248,encoding='32FC1')
        depth.data.frombytes(np.frombuffer(decode(packet['depth']),'<f4').reshape(82,62)[::-1].tobytes())
        frames[DEPTH] = depth
    for k, msg in frames.items():
        msg.header.stamp = m.stamp
        msg.header.frame_id = {IMAGE:'front_optical', DEPTH:'hopper_optical',
                               'scan':'lidar_level', 'spinning':'lidar_level',
                               'imu':'imu_link'}.get(k,'rear_ground')
    return m, frames


def main():
    rclpy.init(args=[])
    ns = '/simulation/yard_' + str(os.getpid())
    driver = rclpy.create_node('unity', namespace=ns)
    steps = prior = None
    # Optional startup estimate in the single-material simulator only.
    if '--dispatch' not in sys.argv and os.getenv('YARD_INITIAL_POSE'):
        prior = tuple(map(float,os.environ['YARD_INITIAL_POSE'].split(',')))
        if len(prior)!=3 or not all(map(math.isfinite,prior)):
            raise ValueError('Invalid initial pose (x,y,yaw)')
    if '--dispatch' in sys.argv:
        from .preflight import preflight
        from shantui_agent.contract import MAX_PLAN_BYTES
        if '--plan-stdin' in sys.argv:
            wire = sys.stdin.readline(4*((MAX_PLAN_BYTES+2)//3)+2)
            raw = base64.b64decode(wire.rstrip('\n'), validate=True).decode('utf-8')
        else:
            raw = os.environ.pop('YARD_APPROVED_PLAN')
        steps, prior, _, _ = preflight(raw, os.environ.pop('YARD_START_POSE'))
    fusion = Fusion(ns, steps=steps, prior=prior)
    ctrl = Controller(ns, simulation=True, indoor=True, steps=steps)
    nodes = [driver, fusion, ctrl]
    server = advisor = log = None
    mode = os.getenv('YARD_AGENT', 'off') if steps else 'off'
    if mode != 'off':
        if mode not in ('codex', 'rules'):
            raise ValueError('Unknown agent mode')
        from shantui_agent.contract import decode
        from shantui_agent.decision import validated_flexible
        from shantui_agent.runtime import Advisor
        from .skill_server import Journal, SkillServer
        flexible = validated_flexible(decode(raw)['instruction'])
        log = Journal(os.environ['YARD_OUTPUT']+'.agent.jsonl')
        server = SkillServer(ctrl, flexible, log)
        advisor = Advisor(ns, mode)
        nodes.append(advisor)
    executor = SingleThreadedExecutor()
    for node in nodes:
        executor.add_node(node)
    replies = []
    tx = {name:driver.create_publisher(msg,name,1) for name,msg in CHANNELS.items()}
    rx = driver.create_subscription(YardCommand, 'command', replies.append, 1)

    def wait(done, timeout):
        until = time.monotonic()+timeout
        while not done():
            executor.spin_once(timeout_sec=.02)
            if time.monotonic() > until:
                raise TimeoutError('ROS 2 sensor or control deadline')

    observations = None
    shadow = None
    try:
        observations = ObservationLog.from_environment()
        pilot = None
        if os.getenv('YARD_V3_PILOT') == '1':
            if not observations:
                raise ValueError('Enable the paired V3 recorder first')
            from .v3_pilot import Pilot
            pilot = Pilot(ctrl, mode)
            if os.getenv('YARD_V3_NOMINAL'):
                from .v3_shadow import Shadow
                shadow = Shadow(os.environ['YARD_OUTPUT'], os.environ['YARD_V3_NOMINAL'],
                                os.getenv('YARD_V3_BC'), travel=os.getenv('YARD_V3_RL'),
                                sample=os.getenv('YARD_V3_SAMPLE'))
        wait(lambda: rx.get_publisher_count() and fusion.state.get_subscription_count() and
             all(pub.get_subscription_count() for pub in tx.values()),5.)
        if advisor:
            wait(advisor.ready, 5.)
        fields = [k for k in YardCommand.get_fields_and_field_types() if k != 'stamp']
        print('ready', flush=True)
        stage = 'Prepare' if steps else 'Start'
        for raw in sys.stdin:
            packet = json.loads(raw)
            try:
                if log:
                    log.check()
                m, frames = unpack(packet)
                for k, msg in frames.items():
                    tx[k].publish(msg)
                wait(lambda: all(fusion.times.get(k) == m.tick for k in frames), 1.)
                if steps:
                    fusion.select(ctrl.mission.cycle)
                    if packet.get('scale_id') != ctrl.mission.receiver:
                        raise RuntimeError('Receiver scale channel mismatch')
                fusion.process(m, stage)
                if observations:
                    # Single-threaded executor: the controller cannot consume the
                    # published state or change the active leg until the next spin.
                    before = snapshot(m, stage, ctrl.mission, fusion)
                    if pilot:
                        pilot.capture(before, frames['imu'].angular_velocity.z)
                    if shadow:
                        ack = packet.get('v3_ack')
                        state, proposal = shadow.capture(before, ack)
                        if pilot.short:
                            pilot.short.observe(m.tick, ack, state, proposal)
                        if pilot.travel:
                            pilot.travel.observe(m.tick, ack, state, proposal)
                wait(lambda: replies,.75)
                cmd = replies.pop()
                if cmd.tick != m.tick or replies:
                    raise RuntimeError('Mismatched command sequence')
                if observations:
                    if pilot and pilot.teacher == 'empty-motion-v1':
                        before['request'] = ctrl.mission.request
                    if pilot and pilot.short:
                        before['short'] = pilot.short.log
                    if pilot and pilot.travel:
                        before['travel'] = pilot.travel.log
                    observations.write(before, cmd)
                    if shadow:
                        shadow.feedback(cmd)
                        if pilot.short:
                            shadow.corrected |= pilot.short.log.get('changed', False)
                        if pilot.travel:
                            shadow.corrected |= pilot.travel.log.get('changed', False)
            except Exception as e:
                cmd = YardCommand(tick=packet['tick'], stage='Fault', done=True, hold=True,
                                  reason=f'{type(e).__name__}: {e}', cycle=ctrl.mission.cycle,
                                  delivered=ctrl.mission.delivered)
            stage = cmd.stage
            result = {k:getattr(cmd,k) for k in fields}
            result.update(fusion.diagnostics())
            if server:
                if cmd.done and not server.session.terminal:
                    server.session.observe(YardState(tick=cmd.tick))
                    server.session.feedback(cmd)
                result.update(server.hud())
            print(json.dumps(result, allow_nan=False), flush=True)
            if cmd.done:
                break
    finally:
        if observations:
            observations.close()
        if fusion.mapper:
            fusion.mapper.close()
        executor.shutdown()
        for node in nodes:
            node.destroy_node()
        rclpy.shutdown()
        if log:
            log.close()
        if shadow:
            shadow.close()


if __name__ == '__main__':
    main()
