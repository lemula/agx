"""Exercise the external perception entry with synthetic ROS sensor messages."""
import base64
import io
import json
import math
import os
import sys
from types import SimpleNamespace
import cv2
import numpy as np
import pytest
import rclpy
from shantui_interfaces.msg import ObstacleTrack, PileSlice, YardCommand, YardState
from shantui_yard.indoor_bridge import unpack
from shantui_yard.observation_log import ObservationLog, snapshot
from shantui_yard.perception_node import DriverPerception


def packet():
    a = np.arange(720)*math.pi/360+math.pi/2
    dx, dy = np.cos(a), np.sin(a)
    with np.errstate(divide='ignore'):
        walls = np.minimum(np.where(dx>0,56.95,-21.05)/dx, np.where(dy>0,21.58,-26.42)/dy)
    def packed(v):
        return base64.b64encode(np.asarray(v,'<f4').tobytes())
    _, image = cv2.imencode('.jpg',np.zeros((320,480,3),np.uint8))
    return dict(tick=0, enabled=True, valid=True, stop=False, wheel_speed=0., gyro=0.,
                gamma=0.,lift=0.,curl=0.,split=0.,left_n=0.,right_n=0.,curl_n=0.,
                lip_height=.2, heel_height=.1,reach=4.9,hopper_kg=0.,
                x=500.,y=-100.,yaw=0.,speed=88.,hopper_id='H03',scan=[.8]*5,clear=True,
                laser=packed(walls),cloud=packed([[6.,1.,.01],[-4.,1.,.01]]),
                rgb=base64.b64encode(image),depth=packed(np.full((82,62), 7.26)))


@pytest.mark.parametrize('fault', ['', 'missing', 'stale', 'future', 'obstacle', 'occlusion',
                                   'xyz_layout', 'bgr', 'depth_units', 'scan_origin',
                                   'gyro_invalid', 'wrong_frame', 'replay'])
def test_external_inputs_ignore_sim_truth_and_latch_faults(fault):
    rclpy.init(args=[])
    node = DriverPerception('/simulation/test_'+str(os.getpid()))
    try:
        m, messages = unpack(packet())
        assert not m.hopper_id and not m.clear and m.x == m.y == m.yaw == m.speed == 0.
        assert m.scan.tolist() == [0.]*5
        assert messages['points'].header.frame_id == 'rear_ground'
        assert messages['camera/image_raw'].encoding == 'rgb8'
        if fault == 'missing':
            del messages['scan']
        elif fault == 'obstacle':
            messages['points'].data.frombytes(np.array([5.1,0.,1.3],'<f4').tobytes())
            messages['points'].width += 1
            messages['points'].row_step += 12
        elif fault == 'occlusion':
            node.last_stage = 'BackClear'
            node.command = YardCommand(stage='LowerClear')
        elif fault == 'xyz_layout':
            messages['points'].fields[0].offset = 4
        elif fault == 'bgr':
            messages['camera/image_raw'].encoding = 'bgr8'
        elif fault == 'depth_units':
            messages['hopper/depth'].encoding = '16UC1'
        elif fault == 'scan_origin':
            messages['scan'].angle_min = -math.pi
        elif fault == 'gyro_invalid':
            messages['imu'].angular_velocity_covariance[0] = -1.
        elif fault == 'wrong_frame':
            messages['points'].header.frame_id = 'map'
        m.clear=True
        m.x, m.y, m.yaw, m.hopper_id, m.free_height = 100., 200., 0., 'H09', .02
        t = node.get_clock().now().nanoseconds
        def stamp(ns):
            return rclpy.time.Time(nanoseconds=ns).to_msg()
        m.stamp = stamp(t)
        for k,msg in messages.items():
            shift = (-170000000 if fault == 'stale' and k == 'scan' else
                     10000000 if fault == 'future' and k == 'imu' else
                     -10000000 if fault == 'occlusion' and k == 'hopper/depth' else 0)
            msg.header.stamp = stamp(t+shift)
            node.receive(k,msg)
        if fault == 'replay':
            node.receive('points', messages['points'])
        node.commit(m)
        if fault:
            assert node.failed
            why = node.failed
            node.commit(m)
            assert node.failed == why
        else:
            assert not node.failed
            assert node.loc.x == pytest.approx(.05,abs=.001)
            assert node.loc.y == pytest.approx(-5.58,abs=.001)
            assert node.loc.yaw == pytest.approx(math.pi/2,abs=.001)
            assert node.depth == pytest.approx(1.21)
            assert not node.destination
    finally:
        node.destroy_node()
        rclpy.try_shutdown()


def test_v3_trace_is_opt_in_and_exclusive(tmp_path, monkeypatch):
    monkeypatch.delenv('YARD_V3_RECORD', raising=False)
    monkeypatch.delenv('YARD_OUTPUT', raising=False)
    assert ObservationLog.from_environment() is None
    monkeypatch.setenv('YARD_V3_RECORD', '1')
    with pytest.raises(ValueError):
        ObservationLog.from_environment()
    monkeypatch.setenv('YARD_OUTPUT', str(tmp_path/'trial'))
    log = ObservationLog.from_environment()
    try:
        m, _ = unpack(packet())
        m.x, m.speed = .013478516722163, .177
        fusion = SimpleNamespace(times={'points': 0, 'imu': 0}, level_tick=0)
        job = SimpleNamespace(cycle=1)
        before = snapshot(m, 'Start', job, fusion)
        # The controller may change state and advance the cycle before replying.
        m.x, job.cycle, fusion.times['points'] = 500., 2, 1
        command = YardCommand(tick=0, stage='Lower', lift=-.040000000001)
        log.write(before, command)
        dest = tmp_path/'trial.obs.jsonl'
        row = json.loads(dest.read_text())
        assert row['obs']['x'] == .013478516722163 and row['obs']['speed'] == .177
        assert row['obs']['scan'] is row['obs']['h04_kg'] is row['path_pre'] is None
        assert row['cycle_pre'] == 1 and row['sensor_ticks']['points'] == 0
        assert row['stage_pre'] == 'Start' and row['cmd']['stage'] == 'Lower'
        assert row['cmd']['lift'] == command.lift != row['obs']['lift']
        with pytest.raises(FileExistsError):
            ObservationLog.from_environment()
        with pytest.raises(ValueError):
            log.write(before, command)
        assert len(dest.read_text().splitlines()) == 1
    finally:
        log.close()


def test_v3_snapshot_copies_path_and_fresh_observations():
    m = YardState(tick=1, face_tick=1, face_source='S01', scales_ready=True, h03_kg=82.)
    m.stamp.nanosec = 10_000_000
    m.obstacles = [ObstacleTrack(x=3., radius=.5)]
    m.profile = [PileSlice(x=2., slope=.6)]
    m.scan = [1., 2., 3., 4., -1.]
    fusion = SimpleNamespace(times={'points': 0, 'imu': 1}, level_tick=0)
    leg = SimpleNamespace(forward=False, speed_limit=.65, s=[0., 1.],
                          states=np.array([[3., 1., 0., 0.], [2., 1., 0., 0.]]))
    job = SimpleNamespace(cycle=1, tracker=SimpleNamespace(_leg=leg, _index=0),
                          local=SimpleNamespace(waiting=False, detour=True, replans=1))
    before = snapshot(m, 'ExitBay', job, fusion)
    scan = snapshot(m, 'Scan', job, fusion)
    leg.states[0, 0], m.profile[0].slope, m.obstacles[0].x = 4., .2, 8.
    assert before['path_pre']['reference'][0] == 3. and not before['path_pre']['forward']
    assert before['path_pre']['speed_limit'] == .65 and before['path_pre']['detour']
    assert scan['obs']['scan'][-1] == -1. and scan['obs']['h03_kg'] == 82.
    assert scan['obs']['profile'][0]['slope'] == .6
    assert scan['obs']['obstacles'][0]['x'] == 3.
    fusion.times['imu'] = 2
    with pytest.raises(ValueError, match='timestamps'):
        snapshot(m, 'ExitBay', job, fusion)


def test_v3_trace_rejects_inconsistent_or_invalid_pairs(tmp_path):
    m, _ = unpack(packet())
    job = SimpleNamespace(cycle=1)
    fusion = SimpleNamespace(times={'points': 0}, level_tick=0)
    before = snapshot(m, 'Start', job, fusion)
    log = ObservationLog(str(tmp_path/'bad'))
    try:
        with pytest.raises(ValueError, match='tick'):
            log.write(before, YardCommand(tick=1))
        with pytest.raises(ValueError):
            log.write(before, YardCommand(speed=float('nan')))
        assert not (tmp_path/'bad.obs.jsonl').read_bytes()
        log.stream.close()
        with pytest.raises(ValueError, match='closed file'):
            log.write(before, YardCommand())
    finally:
        log.close()


def test_v3_bridge_pairs_fused_inputs_and_holds_on_log_failure(tmp_path, monkeypatch, capsys):
    from shantui_yard.indoor_bridge import main
    monkeypatch.setenv('YARD_V3_RECORD', '1')
    monkeypatch.setenv('YARD_OUTPUT', str(tmp_path/'run'))
    monkeypatch.setenv('YARD_LOCALIZER', 'walls')
    for name in ('YARD_INITIAL_POSE', 'SHANTUI_OBF_WORLD', 'SHANTUI_OBF_POLICY',
                 'SHANTUI_OBF_ACTION_NOISE'):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setattr(sys, 'argv', ['indoor_bridge'])
    data = packet()
    lines = [json.dumps(dict(data, tick=i), default=bytes.decode) for i in range(3)]
    monkeypatch.setattr(sys, 'stdin', io.StringIO('\n'.join(lines)))
    original = ObservationLog.write

    def interrupted(self, before, command):
        if command.tick == 2:
            raise OSError('Trace disk full')
        original(self, before, command)

    monkeypatch.setattr(ObservationLog, 'write', interrupted)
    main()
    replies = [json.loads(line) for line in capsys.readouterr().out.splitlines()
               if line.startswith('{')]
    rows = [json.loads(line) for line in (tmp_path/'run.obs.jsonl').read_text().splitlines()]
    assert [r['tick'] for r in rows] == [0, 1]
    assert rows[0]['stage_pre'] == 'Start' and rows[1]['stage_pre'] == 'Lower'
    assert rows[0]['obs']['x'] == pytest.approx(.05, abs=.001)  # not packet x=500
    for row, reply in zip(rows, replies):
        assert all(row['cmd'][field] == reply[field] for field in ('speed', 'rate', 'lift', 'curl'))
    assert replies[-1]['stage'] == 'Fault' and replies[-1]['hold'] and replies[-1]['done']
    assert 'Trace disk full' in replies[-1]['reason']


def test_dispatch_switch_requires_new_overhead_and_station():
    from shantui_agent.contract import POINTS
    from shantui_yard.fusion import Fusion, DEPTH
    rclpy.init(args=[])
    node = Fusion('/simulation/switch_'+str(os.getpid()),
                  steps=[POINTS[3], POINTS[4], POINTS[0], POINTS[1]])
    try:
        state, frames = unpack(packet())
        for key, frame in frames.items():
            node.receive(key, frame)
        node.process(state, 'Start')
        assert node.depth == pytest.approx(1.21)
        node.destination, node.toe = 'H03', 2.3
        with pytest.raises(RuntimeError, match='sequence'):
            node.select(3)
        node.select(2)
        node.select(3)
        assert not node.destination and node.toe == 0
        state.tick = 1
        frames['imu'].header.stamp.nanosec = 10_000_000
        node.receive('imu', frames['imu'])
        assert node.times[DEPTH] == 0
        with pytest.raises(RuntimeError, match='H04 level expired'):
            node.process(state, 'Start')
    finally:
        node.destroy_node()
        rclpy.try_shutdown()


@pytest.mark.parametrize('receiver,other', [(-7.8,-12.8),(-12.8,-7.8)])
def test_lidar_only_exempts_the_active_hopper(receiver, other):
    from shantui_perception.cloud import hazard
    # Local wall return at map X=12.8, inside the bucket sweep at the rim.
    cloud = [[4.1, 0., 1.38]]
    pose = (8.70, receiver, 0.)
    assert hazard(cloud, pose, 0., 0., 'Tip', dock_y=receiver) > 0
    assert hazard(cloud, pose, 0., 0., 'Tip', dock_y=other) < 0
    assert hazard(cloud, pose, 0., 0., 'ExitBay', dock_y=receiver) < 0


def test_preflight_shares_plan_validation_and_supports_repeat_visits():
    import json
    from shantui_agent.contract import POINTS, VERSION
    from shantui_yard.preflight import preflight, overview
    from shantui_planning.transit import PARK
    doc = dict(version=VERSION, instruction='先干砂一斗，再石头一斗，最后干砂一斗',
               steps=[POINTS[3], POINTS[0], POINTS[4]])
    raw = json.dumps(doc)
    steps, prior, entry, home = preflight(raw, '4,-15.5,0.45')
    assert steps == doc['steps'] and prior == (4., -15.5, .45)
    assert overview(entry)['xz'][-2:] == [.05, -5.58]
    assert overview(home)['xz'][-2:] == list(PARK[:2])
    for bad in ('-20,-19,0', '2,0,3.14', 'NaN,0,0', '0,0', '0,-16,90'):
        with pytest.raises(ValueError):
            preflight(raw, bad)
    doc['steps'].reverse()
    with pytest.raises(ValueError):
        preflight(json.dumps(doc), '4,-15.5,0.45')


@pytest.mark.parametrize("pose", [(4., -15.5, .453786), (-10., -12.8, 0.), (2., -14., -math.pi+.005)])
def test_prior_is_corrected_from_lidar_before_departure(pose):
    from shantui_agent.contract import POINTS
    from shantui_yard.fusion import Fusion
    x, y, yaw = pose
    a = np.arange(720)*math.pi/360+yaw
    dx, dy = np.cos(a), np.sin(a)
    with np.errstate(divide='ignore'):
        walls = np.minimum(np.where(dx>0, 57.-x, -21.-x)/dx, np.where(dy>0, 16.-y, -32.-y)/dy)
    data = packet()
    data['laser'] = base64.b64encode(np.asarray(walls, '<f4').tobytes())
    rclpy.init(args=[])
    node = Fusion('/simulation/acquire_'+str(os.getpid()), steps=[POINTS[0]],
                  prior=(x+.20, y-.20, yaw-.015))
    try:
        m, frames = unpack(data)
        for channel, frame in frames.items():
            node.receive(channel, frame)
        node.process(m, 'Prepare')
        assert (m.x, m.y, m.yaw) == pytest.approx(pose, abs=.001)
    finally:
        node.destroy_node()
        rclpy.try_shutdown()


def test_ros_preserves_profile_and_long_dispatch_counts():
    from shantui_interfaces.msg import PileSlice, YardCommand
    from rclpy.serialization import deserialize_message, serialize_message
    m = YardState(tick=1900, face_tick=1900, face_source='S02',
                  profile=[PileSlice(x=.2, toe_y=2.26, slope=.71, height=1.5)])
    c = YardCommand(cycle=302, delivered=301, entry_x=.25, entry_y=2.23,
                    entry_yaw=1.58, entry_curl=-.034, face_slope=.71, face_tick=1900,
                    capacity_stop=True)
    for msg in (m,c):
        assert deserialize_message(serialize_message(msg), type(msg)) == msg


def test_long_plan_preflight_reuses_station_pairs(monkeypatch):
    from shantui_agent.contract import compile_choices
    from shantui_yard import preflight
    import json
    doc = compile_choices('沙子八百斗', dict(groups=[dict(source='S02', hopper='H03', loads=800)],
                                            alternate=False))
    raw = json.dumps(doc)
    assert len(raw) > 131072
    checks = []
    monkeypatch.setattr(preflight, 'plan', lambda *args, **kw: checks.append(args))
    steps, _, _, _ = preflight.preflight(raw, '-10,-12.8,0')
    assert len(steps) == 800
    assert len(checks) == 6
