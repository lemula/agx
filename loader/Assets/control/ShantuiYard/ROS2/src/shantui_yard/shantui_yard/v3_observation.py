"""V3 stateful policy interface. Call once per 10 ms observation, act every fifth tick.

The only inputs are a *pre-control* snapshot, the previously acknowledged
four setpoints and the previous guard flag. There is no access to Unity truth,
current commands, future observations, episode length or dispatch labels.
"""
from collections import deque
from dataclasses import dataclass
from math import cos, isfinite, pi, sin
from statistics import median

import numpy as np

from .v3_dynamics import ACTIONS, CHANNELS, DT, History
from .v3_geometry import (ENTRY, FACE_X, LOOKAHEAD, RIM, TRAVEL, Face, LegCursor,
                          band, lip_xy, local, path_vector)


VERSION = 'shantui-v3-160-v2'
GROUPS = {'preview': (0, 64), 'task': (64, 76), 'mechanism': (76, 100),
          'geometry': (100, 122), 'history': (122, 138), 'residual': (138, 150),
          'quality': (150, 160)}
POINT = ('x_m', 'y_m', 'sin_yaw', 'cos_yaw', 'hinge_rad', 'speed_limit_mps', 'gear', 'valid')
TASK = ('lateral_m', 'sin_heading_error', 'cos_heading_error', 'hinge_error_rad', 'remaining_m',
        'gear', 'speed_limit_mps', 'stop_required', 'lift_to_interval_m', 'curl_to_interval_m',
        'tip_permitted', 'path_valid')
PROPRIO = ('speed_mps', 'wheel_mps', 'hinge_rad', 'hinge_radps', 'yaw_radps', 'accel_mps2',
           'lift_m', 'curl_m', 'lift_mps', 'curl_mps', 'lift_split_m',
           'left_n', 'right_n', 'curl_n', 'lift_sum_nps', 'curl_nps',
           'lip_height_m', 'heel_height_m', 'reach_m', 'slip', 'slip_valid',
           'lip_peak_m', 'lip_now_m', 'rear_advance_m')
GEOMETRY = (tuple(f'toe_{i}_{v}' for i in range(5) for v in ('m', 'valid')) +
            ('face_slope', 'face_height_m', 'mouth_x_m', 'mouth_y_m', 'mouth_sin', 'mouth_cos',
             'headroom_m', 'rim_margin_m', 'weighed_kg', 'weight_valid', 'contact', 'reverse_permitted'))
QUALITY = ('localization', 'velocity', 'mechanism', 'face', 'receiver')
NAMES = (tuple(f'point_{i}_{v}' for i in range(8) for v in POINT) + TASK + PROPRIO + GEOMETRY
         + tuple(f'exec_lag_{i}_{k}' for i in (1, 2, 3) for k in ACTIONS+('valid',)) + ('guard_changed',)
         + tuple('residual_'+k for k in CHANNELS) + tuple('valid_'+k for k in CHANNELS)
         + tuple(f'{key}_{what}' for key in QUALITY for what in ('valid', 'age_s')))
SCALES = np.array(
    [6., 3., 1., 1., .415, 1.5, 1., 1.]*8 +
    [.4, 1., 1., .415, 30., 1., 1.5, 1., .45, .25, 1., 1.] +
    [1.5, 1.5, .415, .30, .6, 3., .45, .15, .10, .15, .005, 105000., 105000., 109000.,
     500000., 500000., 3., 3., 5., 1., 1., 1.25, 1.25, 1.33] +
    [5., 1.]*5 + [1., 2.5, 30., 30., 1., 1., 1.5, 2., 1300., 1., 1., 1.] +
    [2., .30, .52, .15, 1.]*3 + [1.] + [1.]*12 +
    [1., .15, 1., .1, 1., .1, 1., 8., 1., 18.], dtype=np.float32)
if len(NAMES) != len(set(NAMES)) or len(NAMES) != 160 or SCALES.shape != (160,):
    raise RuntimeError('V3 schema mismatch')
SCALES.setflags(write=False)


def schema():
    return dict(version=VERSION, physical_hz=100, decision_hz=20, lookahead_m=LOOKAHEAD.tolist(),
                convention='zero-based [start, end), SI / divisor clipped to [-5, 5]',
                groups=GROUPS, fields=[dict(index=i, name=n, divisor=float(SCALES[i]))
                                       for i, n in enumerate(NAMES)])


def normalize(si):
    """Fixed physical scales, independent of the train/test partition."""
    values = np.asarray(si, dtype=np.float32)
    if values.shape[-1] != 160 or not np.isfinite(values).all():
        raise ValueError('Invalid V3 observation')
    return np.clip(values/SCALES, -5., 5.)


def slip(speed, wheel):
    if abs(wheel) <= .1:
        return 0., 0.
    return max(0., min(1., 1.-speed/wheel)), 1.


def interval(value, lo, hi):
    return max(lo, min(hi, value)) - value


def posture(stage, m, in_contact):
    # Constraints on the *terminal admissible set*, not teacher waypoints.
    lift, curl = (.068, .072), (.093, .097)
    if stage in ENTRY and stage != 'Reverse':
        if in_contact:
            lift, curl = (-.05, .072), (-.0365, .115)
        else:
            lift, curl = (-.049, -.047), (-.0365, -.032)
    elif stage in ('Seal', 'ExitBay'):
        curl = (.110, .114)
    elif stage in ('EnterDock', 'Raise', 'BackClear'):
        lift, curl = (.255, .402), (.091, .099)
    elif stage in ('Dock', 'Tip', 'RollBack'):
        lift = (.3985, .4015)
        if stage == 'Tip':
            curl = (-.142, -.138)
    elif stage == 'EnterBay':
        lift, curl = (-.048, .072), (-.0365, .097)
    return interval(m['lift'], *lift), interval(m['curl'], *curl)


class Work:
    """Causal events built from the same sensor thresholds as the ordinary controller."""
    def __init__(self):
        self.tare_window = deque(maxlen=55)
        self.force = self.slip = self.distance = self.tare = 0.
        self.toe = self.rear = self.blade = None
        self.normal = (0., 1.)
        self.peak = self.instant = self.rear_advance = 0.
        self.contact_tick = self.reverse_tick = self.weigh_tick = None
        self.streak = self.release = self.stable = 0
        self.weights = []
        self.kg = 0.
        self.discharged = False

    def observe(self, k, m, stage, sup, previous, usable):
        active = stage in ENTRY or stage == 'Weigh'
        if active and usable:
            self.distance += m['speed']*DT
            self.force += .11*(m['left_n']+m['right_n']-self.force)
            forward_slip = slip(m['speed'], m['wheel_speed'])[0] if m['wheel_speed'] > .1 else 0.
            self.slip += .1*(forward_slip-self.slip)
        if stage in ('Lower', 'Start') and usable:
            if abs(m['lift']+.048) < .001 and abs(m['curl']+.035) < .0015:
                steady = previous is not None and abs(m['speed']-previous[0]) < .06 and self.slip < .20
                self.tare_window.append(self.force if steady else None)
            else:
                self.tare_window.clear()
        if usable and stage == 'Scan' and m['scan'] is not None:
            readings = [a for a in m['scan'] if .4 <= a <= 5.8]
            tare = [f for f in self.tare_window if f is not None]
            if len(readings) >= 3 and len(tare) >= 30 and len(self.tare_window) == 55:
                self.toe = self.distance + m['reach'] + median(readings)
                self.tare = median(tare)
        if self.rear is None and self.toe is not None and stage in ENTRY:
            loaded = (self.force-self.tare > 4400. or self.slip > .20)
            offset = self.distance + m['reach'] - self.toe
            self.streak = self.streak+1 if usable and loaded and 0 <= offset <= .82 else 0
            if self.streak >= 8:
                self.contact_tick = k
                self.rear = (m['x'], m['y'])
                self.blade = lip_xy(m)
                yaw = sup['entry'][2] if sup['entry'] is not None else m['yaw']
                self.normal = cos(yaw), sin(yaw)
        if usable and stage in ENTRY and self.rear is not None:
            nx, ny = self.normal
            x, y = lip_xy(m)
            self.instant = (x-self.blade[0])*nx + (y-self.blade[1])*ny
            self.peak = max(self.peak, self.instant)
            self.rear_advance = (m['x']-self.rear[0])*nx + (m['y']-self.rear[1])*ny
            clear = (abs(m['speed']) < .035 and abs(m['wheel_speed']) < .045 and
                     m['lift'] >= .028 and m['curl'] >= .082 and m['lip_height'] >= .82 and
                     m['heel_height'] >= .53 and previous is not None and abs(previous[0]) < .03)
            self.release = self.release+1 if clear else 0
            if self.release >= 4 and self.reverse_tick is None:
                self.reverse_tick = k
        if stage == 'Weigh' and self.weigh_tick is None:
            if (usable and abs(m['lift']-.070) < .001 and abs(m['curl']-.095) < .0015
                    and abs(m['speed']) <= .025):
                self.stable += 1
                if self.stable >= 49:
                    self.weights.append(self.force)
                if len(self.weights) == 100:
                    self.kg = max(0., (sum(self.weights)/100.-46780.)/66.8)
                    self.weigh_tick = k
            else:
                self.stable = 0
                self.weights.clear()
        if stage in ('RollBack', 'BackClear', 'LowerClear', 'Verify') or (usable and stage == 'Tip' and m['curl'] < .09):
            self.discharged = True
        if not usable:
            self.release = self.streak = 0
            self.tare_window.clear()
        return (usable and self.rear is not None and stage in ENTRY and self.reverse_tick is None,
                usable and self.reverse_tick is not None and stage in ENTRY and
                m['heel_height'] >= .46 and m['lip_height'] >= .72 and m['curl'] >= .074)


@dataclass
class Observation:
    si: np.ndarray
    actor: np.ndarray
    actual: np.ndarray
    predicted: np.ndarray
    residual: np.ndarray
    valid: np.ndarray


class Encoder:
    """No global state. One instance per independently reset physical trajectory."""
    def __init__(self, model, *, travel=False):
        self.travel = travel
        self.model = model
        self.history = History()
        self.cycle = self.stage = None
        self.work = Work()
        self.face = Face()
        self.path = LegCursor()
        self.window = deque(maxlen=6)
        self.tip = False
        self.stopped = 0

    def step(self, frame, previous=None, corrected=False):
        k, m = frame['tick'], frame['obs']
        sup, stage, cycle = frame['supervisor'], frame['stage_pre'], frame['cycle_pre']
        times = frame['sensor_ticks']
        stamp = m['stamp']['sec']*10**9 + m['stamp']['nanosec']
        if not (0 <= stamp <= k*10**7) or any(not 0 <= t <= k for t in times.values()):
            raise ValueError('Invalid observation clock')
        if self.history.tick is not None and k != self.history.tick+1:
            raise ValueError('Missing or reordered observation')
        if self.history.tick is None and (k != 0 or previous is not None):
            raise ValueError('Episode must begin at tick zero without prior action')
        if cycle != self.cycle:
            if self.cycle is not None and cycle != self.cycle+1:
                raise ValueError('Cycle discontinuity')
            self.work, self.face = Work(), Face()
            self.cycle = cycle
            self.tip = False
            self.stopped = 0
        # Never carry an old entry, load or contact into the next bucket.
        live = bool(m['valid'] and m['enabled'] and m['clear'] and not m['stop'])
        age = (k*10**7-stamp)*1e-9
        scan_age, gyro_age, level_age = (k-times[key] for key in ('scan', 'imu', 'free_height'))
        mech = live and age == 0.
        speed = live and gyro_age == 0 and age == 0.
        loc = speed and 0 <= scan_age <= 15
        occluded = stage in ('Dock', 'Tip', 'RollBack', 'BackClear')
        receiver = live and 0 <= level_age <= (1800 if occluded else 100)
        usable = mech and loc
        sample = self.history.push(k, m, previous, speed_ok=speed, mechanism_ok=mech, corrected=corrected)
        prediction, residual, scaled = self.model.residual(sample)
        self.stage = stage
        active, can_reverse = self.work.observe(k, m, stage, sup, previous, usable)
        path = frame['path_pre']
        if stage in TRAVEL:
            if path is None:
                raise ValueError('Missing directed path')
            guide = self.path.project(m, path, usable=usable)
        else:
            guide = band(m, stage, sup, self.work) if usable else None
        preview, task = path_vector(m, guide)
        lift_goal, curl_goal = posture(stage, m, active) if mech else (0., 0.)
        if self.travel and mech and stage in ('ToBay', 'ReturnPark', 'ExitBay', 'EnterDock'):
            # Subsets of the terminal admissible sets for the stop-to-stop
            # travel experiment. Fixed for the entire directed leg. No ramp,
            # position-dependent pre-lift command, or teacher axis targets.
            lift = .270 if stage == 'EnterDock' else .070
            curl = .112 if stage == 'ExitBay' else .095
            lift_goal = interval(m['lift'], lift-.0005, lift+.0005)
            curl_goal = interval(m['curl'], curl-.0005, curl+.0005)
        rim = min(m['lip_height'], m['heel_height']) - RIM if mech else 0.
        weight_valid = self.work.weigh_tick is not None and not self.work.discharged and usable
        verified = (usable and receiver and sup['hopper_verified'] and abs(m['speed']) <= .04
                    and abs(m['wheel_speed']) <= .045 and m['free_height'] >= .07 and rim >= .30
                    and abs(m['x']-8.70) <= .10 and abs(m['y']-sup['dock_y']) <= .10
                    and abs(m['yaw']) <= pi/60 and abs(m['gamma']) <= .07)
        self.stopped = self.stopped+1 if verified else 0
        ready = (weight_valid and self.work.kg >= 600. and abs(m['lift']-.4) < .0015
                 and abs(m['curl']-.095) < .002 and self.stopped >= 30)
        self.tip = bool(verified and stage in ('Dock', 'Tip') and (ready or self.tip))
        # Causal 50 ms backward differences. Clear all slope histories at missing frames.
        accel = lift_slope = curl_slope = 0.
        if speed and mech:
            f = m['left_n']+m['right_n']
            self.window.append((m['speed'], f, m['curl_n']))
            if len(self.window) == 6:
                accel, lift_slope, curl_slope = [(b-a)/.05 for a, b in zip(self.window[0], self.window[-1])]
        else:
            self.window.clear()
        ratio, slip_valid = slip(m['speed'], m['wheel_speed']) if speed else (0., 0.)
        advance = ((self.work.peak, self.work.instant, self.work.rear_advance)
                   if stage in ENTRY and usable else (0., 0., 0.))
        y = sample.y
        mechan = [m[k] if mech else 0. for k in ('lift', 'curl', 'split', 'left_n', 'right_n', 'curl_n',
                                                  'lip_height', 'heel_height', 'reach')]
        vehicle = (y[0], m['wheel_speed'] if speed else 0., m['gamma'] if mech else 0., y[1],
                   sup['arrival_yaw_rate'] if speed else 0., accel, *mechan[:2], y[2], y[3],
                   *mechan[2:6], lift_slope, curl_slope, *mechan[6:], ratio, slip_valid, *advance)
        face, face_valid, face_age = self.face.update(k, m, stage, sup['lane'], usable=usable)
        mouth = (*local(m, FACE_X, sup['dock_y']), -sin(m['yaw']), cos(m['yaw'])) if loc else (0.,)*4
        history = np.zeros((3, 5))
        for i, action in enumerate(self.history.commands):
            history[i] = (*action, 1.)
        data = (*preview, *task, lift_goal, curl_goal, self.tip, guide is not None,
                *vehicle, *face, *mouth, m['free_height'] if receiver else 0., rim,
                self.work.kg if weight_valid else 0., weight_valid, active, can_reverse,
                *history.ravel(), corrected, *scaled, *sample.valid,
                loc, scan_age*DT, speed, max(gyro_age*DT, age), mech, age, face_valid, face_age*DT,
                receiver, level_age*DT)
        raw = np.asarray(data, dtype=np.float32)
        return Observation(raw, normalize(raw), y, prediction, residual, sample.valid)


def pre_control(row):
    # A white list on the input boundary prevents accidental use of action,
    # station text, dispatch order, material or true mass as actor features.
    m = row['obs']
    sup = row['supervisor']
    fields = ('stamp', 'x', 'y', 'yaw', 'speed', 'wheel_speed', 'gamma', 'lift', 'curl', 'split',
              'left_n', 'right_n', 'curl_n', 'lip_height', 'heel_height', 'reach', 'free_height',
              'enabled', 'clear', 'valid', 'stop', 'profile', 'face_tick', 'scan')
    return dict(tick=row['tick'], stage_pre=row['stage_pre'], cycle_pre=row['cycle_pre'],
                sensor_ticks=row['sensor_ticks'], path_pre=row['path_pre'],
                obs={k: m[k] for k in fields},
                supervisor={k: sup[k] for k in ('entry', 'lane', 'dock_y', 'arrival_yaw_rate',
                                                'hopper_verified')})
