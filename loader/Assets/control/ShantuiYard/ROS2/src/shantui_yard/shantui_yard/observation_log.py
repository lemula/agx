"""Opt-in, simulation-only trace. Observation fields never come from Unity audit data."""
import json
import os


_STATE = ('x', 'y', 'yaw', 'gamma', 'speed', 'wheel_speed', 'lift', 'curl', 'split',
          'left_n', 'right_n', 'curl_n', 'lip_height', 'heel_height', 'reach',
          'hopper_kg', 'free_height', 'hopper_id', 'enabled', 'clear', 'valid',
          'stop', 'obstacle_tick', 'scales_ready')
_COMMAND = ('speed', 'rate', 'lift', 'curl', 'stage', 'hold', 'done', 'success',
            'cycle', 'delivered', 'waiting', 'detour', 'replans', 'reason')
_TRAVEL = ('ToBay', 'ReturnPark', 'ExitBay', 'EnterDock', 'ExitDock', 'EnterBay')


def _fields(message, names):
    return {name: getattr(message, name) for name in names}


def _path_before_step(mission, stage):
    # The tracker may retain an old leg while stationary or scooping. Log only
    # the active leg, before this tick's obstacle decision and projection.
    if stage not in _TRAVEL:
        return None
    tracker = mission.tracker
    leg, i = tracker._leg, tracker._index
    cursor = float(leg.s[i])
    end = float(leg.s[-1])
    return dict(forward=bool(leg.forward), speed_limit=float(leg.speed_limit),
                s=cursor, length=end, index=int(i), reference=leg.states[i].tolist(),
                goal=leg.states[-1].tolist(), waiting=mission.local.waiting,
                detour=mission.local.detour, replans=mission.local.replans)


def snapshot(m, stage, mission, fusion):
    """Freeze the published YardState and pre-control metadata in plain Python types."""
    t = m.tick
    ticks = dict(fusion.times, free_height=fusion.level_tick)
    if any(not 0 <= k <= t for k in ticks.values()) or m.obstacle_tick != ticks['points']:
        raise ValueError('Invalid observation timestamps')
    if m.stamp.sec * 1_000_000_000 + m.stamp.nanosec != t * 10_000_000:
        raise ValueError('Observation stamp does not match tick')
    obs = _fields(m, _STATE)
    obs['stamp'] = _fields(m.stamp, ('sec', 'nanosec'))
    # The ROS fixed-size array defaults to zeros even when no toe scan was taken.
    obs['scan'] = [float(v) for v in m.scan] if stage == 'Scan' else None
    obs['obstacles'] = [_fields(o, ('x', 'y', 'vx', 'vy', 'radius')) for o in m.obstacles]
    if m.face_source and m.face_tick != t:
        raise ValueError('Stale pile profile')
    obs['face_tick'] = m.face_tick if m.face_source else None
    obs['face_source'] = m.face_source or None
    obs['profile'] = ([_fields(p, ('x', 'toe_y', 'slope', 'height')) for p in m.profile]
                      if m.face_source else None)
    for name in ('h03_kg', 'h04_kg'):
        obs[name] = getattr(m, name) if m.scales_ready else None
    return dict(tick=t, stage_pre=stage, cycle_pre=mission.cycle, obs=obs,
                sensor_ticks=ticks, path_pre=_path_before_step(mission, stage))


class ObservationLog:
    """Flush each pair before forwarding its command. An incomplete trace is never resumed."""

    def __init__(self, prefix):
        if not prefix:
            raise ValueError('Set YARD_OUTPUT to a new run prefix for V3 recording')
        self.stream = open(prefix + '.obs.jsonl', 'x', encoding='utf-8')
        self.next_tick = 0

    @classmethod
    def from_environment(cls):
        if os.getenv('YARD_V3_RECORD') == '1':
            return cls(os.getenv('YARD_OUTPUT'))
        return None

    def write(self, before, command):
        if before['tick'] != self.next_tick or command.tick != self.next_tick:
            raise ValueError('Missing or mismatched observation/command tick')
        row = dict(before, cmd=_fields(command, _COMMAND))
        self.stream.write(json.dumps(row, allow_nan=False, separators=(',', ':')) + '\n')
        self.stream.flush()
        self.next_tick += 1

    def close(self):
        self.stream.close()
