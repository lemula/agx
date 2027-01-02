"""Physical audit for one V3 bucket in the isolated dual-yard simulation.

The execution stream is the 100 Hz pre-step truth at the drive boundary.
The dispatch CSV is decimated, except for transitions and digging. In both
files the stage is the *post*-decision label. Observation stage_pre instead
names the incoming phase. Never use the current command as sensor history.

No weight, run status, exploration noise or neural-network output is needed.
The caller must ALSO verify the deployed actor, drive replay and process exit
before using the result as an accepted training or evaluation trial.
"""
from collections import Counter, deque
import csv
from itertools import groupby
import json
from math import cos, hypot, isfinite, pi, remainder, sin, tau
from pathlib import Path
from statistics import fmean, median
import sys

import numpy as np

import check_dispatch as dispatch
from v3_trace import ACT, DELTA, LIMITS, MIRRORED, OBS, check

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/'ROS2/src/shantui_yard'))
from shantui_yard.v3_geometry import LegCursor
sys.path.pop(0)


TRANSIT = ('ToBay', 'ExitBay', 'EnterDock', 'ReturnPark')
DIG = ('Probe', 'Cut', 'Fill', 'Breakout')
SCOOP = ('Start', 'Lower', 'Scan', 'Approach', *DIG, 'Reverse', 'Weigh')
STILL = ('Prepare', 'Weigh', 'Seal', 'Tip', 'RollBack', 'Verify', 'Parking')
CARRY = (.070, .095)
EXEC = ('tick', 'cycle', 'stage', 'accepted', 'speed_cmd', 'rate_cmd', 'lift_cmd', 'curl_cmd',
        'speed', 'wheel_speed', 'lift', 'curl', 'gamma', 'split', 'left_n', 'right_n', 'curl_n',
        'lip_x', 'lip_y', 'lip_z', 'hits', 'traffic_hits', 'emergency')
SENSORS = {'scan': 15, 'points': 15, 'camera/image_raw': 55, 'hopper/depth': 35, 'imu': 0}
OVER_RIM = ('Dock', 'Tip', 'RollBack', 'BackClear')


def _finite_number(x):
    return type(x) in (int, float) and isfinite(x)


def _invalid(x):
    raise ValueError('Invalid numeric field '+str(x))


def _read(prefix, plan):
    """Require a paired measurement/action stream, including a rejected last tick."""
    def file(ext):
        return Path(str(prefix)+ext)

    approved = dispatch.load_plan(plan)
    check(len(approved['steps']) == 1 and dispatch.load_plan(file('.plan.json')) == approved,
          'Expected the same single-bucket plan at deployment')
    with file('.obs.jsonl').open(encoding='utf-8') as f:
        rows = [json.loads(line, parse_constant=_invalid) for line in f]
    with file('.exec.csv').open(encoding='utf-8-sig', newline='') as f:
        reader = csv.DictReader(f)
        check(tuple(reader.fieldnames or ()) == EXEC, 'Wrong 100 Hz execution header')
        exe = list(reader)
    n = len(exe)-1
    check(n > 0 and len(rows) in (n, n+1), 'Empty or unpaired cycle')
    rejected = len(rows) == n
    terminal = exe[-1]['stage']
    check(terminal in ('Complete', 'Weighed', 'Fault') or
          any(float(exe[-1][f]) for f in ('hits', 'traffic_hits', 'emergency')),
          'Unknown or truncated terminal state')
    check(not rejected or terminal == 'Fault', 'Only a rejected fault can lack a final observation')
    previous = 'Prepare'
    writers = Counter()
    for k, q in enumerate(exe):
        check(None not in q and int(q['tick']) == k and int(q['cycle']) == 1 and
              q['accepted'] == str(int(k < n)), f'Execution order or acceptance at {k}')
        for key in EXEC[8:]:
            q[key] = float(q[key])
            check(isfinite(q[key]), f'Non-finite {key} at {k}')
        check(q['hits'] >= 0 and q['traffic_hits'] >= 0 and q['emergency'] in (0, 1),
              f'Invalid drive stop flags at {k}')
        if k == n:
            check(all(q[a+'_cmd'] == '' for a in ACT), 'The terminal hold cannot be an action')
            if rejected:
                break
        row = rows[k]
        m, c, times = row['obs'], row['cmd'], row['sensor_ticks']
        check(row['tick'] == k and row['cycle_pre'] == c['cycle'] == 1 and
              row['stage_pre'] == previous and q['stage'] == c['stage'] and
              m['stamp']['sec']*10**9+m['stamp']['nanosec'] == k*10**7,
              f'Inconsistent control clock or event at {k}')
        previous = c['stage']
        check(all(type(t) is int and 0 <= t <= k for t in times.values())
              and all(k == 0 or times[name] >= rows[k-1]['sensor_ticks'][name]
                      for name in (*SENSORS, 'free_height'))
              and m['obstacle_tick'] == times['points'],
              f'Invalid sensor clock at {k}')
        check(all(_finite_number(m[name]) for name in (*OBS, 'x', 'y', 'yaw', 'hopper_kg', 'free_height'))
              and all(_finite_number(c[name]) for name in ACT), f'Non-finite control record at {k}')
        for key in MIRRORED:
            value = q['lip_y' if key == 'lip_height' else key]
            check(abs(value-m[key]) <= (.01 if key.endswith('_n') else 1.e-6),
                  f'Unsynchronized {key} at {k}')
        writer = row.get('travel', {}).get('writer')
        writers[writer or 'missing'] += 1
        if k < n:
            check(not (c['done'] or c['hold'] or c['success']), f'Accepted terminal command at {k}')
            for a in ACT:
                name = a+'_cmd'
                q[name] = float(q[name])
                check(abs(q[name]-c[a]) < 2.e-6, f'Mismatched {a} receipt at {k}')
        else:
            interrupted = q['hits'] or q['traffic_hits'] or q['emergency']
            check(interrupted or (c['done'] and c['hold'] and
                  c['success'] == (terminal == 'Complete')), 'Invalid terminal report')

    trace = file('.csv')
    truth = dispatch.read_trace(trace)
    _join_truth(rows, exe, truth)
    return approved['steps'][0], rows, exe, truth, trace, writers


def _join_truth(rows, exe, truth):
    """The display CSV rounds floats. Apply print precision only to the join."""
    n = len(exe)-1
    ticks = {int(r['tick']) for r in truth}
    check(all(i in ticks for i in range(0, n+1, 5)) and max(ticks) <= n,
          'Missing or extra dispatch samples')
    for k, q in enumerate(exe):
        if k == 0 or q['stage'] in DIG or q['stage'] != exe[k-1]['stage']:
            check(k in ticks, f'Missing transition or digging frame at {k}')
    # A sudden hardware stop can interrupt a non-decimation step before
    # a normal phase transition. A successful trial always has a final row.
    q = exe[-1]
    check(n in ticks or q['hits'] or q['traffic_hits'] or q['emergency'], 'No terminal dispatch row')
    for r in truth:
        k = int(r['tick'])
        q = exe[k]
        check(r['stage'] == q['stage'] and r['cycle'] == 1 and r['hits'] == q['hits'] and
              r['traffic_hits'] == q['traffic_hits'], f'Truth/drive event mismatch at {k}')
        for names, eps in [(('lift', 'curl', 'gamma', 'wheel_speed'), 6.e-6), (('split',), 6.e-7),
                           (('speed', 'lip_x', 'lip_y', 'lip_z'), 6.e-5),
                           (('left_n', 'right_n', 'curl_n'), .061)]:
            check(all(abs(r[f]-q[f]) <= eps for f in names), f'Truth/drive state mismatch at {k}')
        if k == n:
            if k < len(rows):
                check(r['delivered'] == rows[k]['cmd']['delivered'], 'Wrong terminal delivery count')
            continue
        row = rows[k]
        m, c = row['obs'], row['cmd']
        check(abs(r['cmd']-q['speed_cmd']) <= 5.1e-5 and abs(r['rate']-q['rate_cmd']) <= 5.1e-5 and
              r['delivered'] == c['delivered'] and
              all(r[key+'_tick'] == row['sensor_ticks'][name] for key, name in
                  [('scan', 'scan'), ('cloud', 'points'), ('image', 'camera/image_raw')]),
              f'Dispatch/receipt mismatch at {k}')
        # wheel_speed is an average of rear wheel signals in ROS. It is
        # intentionally not identical to the native all-wheel speed.
        check(all(abs(r['est_'+a]-m[a]) < eps for a, eps in
                  [('x', 7.e-6), ('y', 7.e-6), ('yaw', 1.e-6), ('speed', 6.e-5)])
              and abs(r['depth_m']-m['free_height']) <= 6.e-5 and
              abs(r['heel_y']-m['heel_height']) <= 6.e-5 and abs(r['scale_kg']-m['hopper_kg']) < .006,
              f'Dispatch/measurement mismatch at {k}')
        if m['scales_ready']:
            check(all(abs(r[name]-m[name]) <= .0007 for name in ('h03_kg', 'h04_kg')),
                  f'Scale channel mismatch at {k}')


def _at(m, target, lift_tol=.0015, curl_tol=.002):
    return abs(m['lift']-target[0]) < lift_tol and abs(m['curl']-target[1]) < curl_tol


def _align(m, dock_y):
    lateral = m['y']-dock_y
    return (abs(m['x']-7.) <= .08 and abs(lateral) <= .09 and
            abs(lateral+(8.70-m['x'])*sin(m['yaw'])) <= .065 and
            abs(m['yaw']) <= .03 and abs(m['gamma']) <= .01)


def _stop(rows, exe, end, count=26):
    """Keep all 30 dock or 50 parking poses. Independently check native
    speeds over the last 26 samples, as in the V3 travel audit.
    """
    ticks = range(max(0, end-count+1), end+1)
    if len(ticks) != count:
        return False
    pose = np.array([[rows[k]['obs'][key] for key in ('x', 'y', 'yaw')] for k in ticks])
    pose[:, 2] = np.unwrap(pose[:, 2])
    span = np.ptp(pose, axis=0)
    return bool(hypot(*span[:2]) < .005 and span[2] < .002 and
                all(abs(rows[k]['obs']['speed']) < .025 for k in ticks) and
                all(abs(exe[k]['speed']) < .025 and abs(exe[k]['wheel_speed']) < .035 for k in ticks[-26:]))


def _gate(m, dock_y):
    return (_align(m, dock_y) and min(m['lip_height'], m['heel_height']) >= 1.85 and
            m['lift'] >= .255 and abs(m['curl']-.095) < .004)


def _carry(q, stage):
    target = .112 if stage in ('ExitBay', 'EnterDock') else .095
    return abs(q['lift']-.070)*1000, abs(q['curl']-target)*1000


class _Audit:
    def __init__(self, step, rows, exe, truth, trace, writers):
        self.step, self.rows, self.exe, self.truth = step, rows, exe, truth
        self.trace = trace
        self.n = len(exe)-1
        self.end = exe[-1]['stage']
        self.errors = {}
        self.phase = {}
        for row in rows:
            self.phase.setdefault(row['stage_pre'], []).append(row['tick'])
        self.starts = {}
        for r in truth:
            self.starts.setdefault(r['stage'], r)
        self.report = dict(ticks=self.n, final=self.end, writers=dict(writers),
                           stage_steps=dict(Counter(row['stage_pre'] for row in rows[:self.n])),
                           kg=None, estimate_kg=None, weighed=False, tipped=False, parked=False,
                           dispatch_passed=False, lift_mm=None, curl_mm=None)
        if self.end not in ('Complete', 'Weighed'):
            reason = rows[-1]['cmd']['reason'] if len(rows) > self.n else 'sensor frame rejected'
            self.reject(reason or self.end, self.n)
        if writers.get('cycle', 0) != self.n+1:
            first = next((k for k, r in enumerate(rows)
                          if r.get('travel', {}).get('writer') != 'cycle'), self.n)
            self.reject('Incomplete single-actor ownership', first)
        for r in truth:
            k = int(r['tick'])
            if r['solves'] != 0:
                self.reject('LPV solver active', k)
            if r['source'] != step['source'] or r['receiver'] != step['hopper']:
                self.reject('Wrong station assignment', k)
        if self.n >= 15500:
            self.reject('Cycle timeout', 15500)

    def reject(self, label, tick=None):
        if (label not in self.errors or
                tick is not None and self.errors[label] is not None and tick < self.errors[label]):
            self.errors[label] = tick

    def protection(self):
        overload = peak_overload = 0
        dwell = 0
        previous = [0., 0., self.exe[0]['lift'], self.exe[0]['curl']]
        for k, q in enumerate(self.exe):
            if q['hits'] or q['traffic_hits'] or q['emergency']:
                self.reject('Collision or emergency stop', k)
            hard = max(abs(q['left_n']), abs(q['right_n'])) > 105000. or abs(q['curl_n']) > 109000.
            overload = overload+1 if hard else 0
            peak_overload = max(peak_overload, overload)
            if overload > 25 or abs(q['split']) >= .005 or abs(q['gamma']) > .415:
                self.reject('Actuator protection', k)
            if k == self.n:
                if k == len(self.rows) or self.end not in ('Weighed', 'Complete'):
                    break
            r = self.rows[k]
            m, cmd, s, times = r['obs'], r['cmd'], r['stage_pre'], r['sensor_ticks']
            if s in ('Prepare', 'Seal'):
                target = CARRY if s == 'Prepare' else (.070, .112)
                dwell = dwell+1 if _at(m, target) and abs(m['speed']) < .025 else 0
                if cmd['stage'] != s and (dwell < 25 or (s == 'Prepare' and k+1 < 80)):
                    self.reject('Unverified settling or seal', k)
            else:
                dwell = 0
            if (not (m['enabled'] and m['clear'] and m['valid']) or m['stop'] or
                    cmd['reason'] or cmd['waiting'] or cmd['detour'] or
                    any(k-times[name] > age for name, age in SENSORS.items()) or
                    k-times['free_height'] > (1800 if s in OVER_RIM else 100)):
                self.reject('No fresh clearance or active control', k)
            if m['hopper_kg'] < -25. or m['free_height'] < 0.:
                self.reject('Invalid receiver measurement', k)
            if (s in ('Start', 'Scan') or (s in ('Prepare', 'Weigh') and cmd['stage'] != s)) and (
                    m['hopper_kg'] > 3150. or m['free_height'] < .26):
                self.reject('No receiver capacity', k)
            if m['hopper_id'] != self.step['hopper'] and not (
                    not m['hopper_id'] and s in ('Prepare', 'ToBay', *SCOOP, 'Seal', 'ExitBay', 'EnterDock')):
                self.reject('Receiver identification', k)
            if k == self.n:
                break
            u = [q[a+'_cmd'] for a in ACT]
            if (any(not lo-1.e-7 <= a <= hi+1.e-7 for a, (lo, hi) in zip(u, LIMITS))
                    or any(abs(a-b) > d+2.e-6 for a, b, d in zip(u, previous, DELTA))
                    or abs(u[1]) > .280001 or abs(u[2]-m['lift']) > .009001
                    or abs(u[3]-m['curl']) > .014001):
                self.reject('Command envelope, slew or servo lead', k)
            previous = u
            if s in STILL and max(abs(u[0]), abs(u[1])) > 1.e-6:
                self.reject('Traction or steering during stationary operation', k)
            if s in TRANSIT:
                path = r['path_pre']
                if not (-1.e-6 <= (1 if path['forward'] else -1)*u[0] <= path['speed_limit']+1.e-6):
                    self.reject('Travel direction or speed limit', k)
            elif s in ('Start', 'Lower', 'Scan', 'Approach', *DIG, 'Raise', 'Dock') and u[0] < -1.e-6:
                self.reject('Unpermitted reverse traction', k)
            elif s in ('Reverse', 'BackClear', 'LowerClear') and u[0] > 1.e-6:
                self.reject('Unpermitted forward traction', k)
            if s not in TRANSIT and s not in STILL:
                cap = .45
                if s in ('Scan', 'Approach'):
                    cap = .83
                elif s == 'Reverse':
                    cap = min(.68, .375+max(0., m['lift']-.036)*9.)
                elif s in ('Raise', 'Dock', 'BackClear'):
                    cap = .49
                elif s == 'LowerClear':
                    cap = .26
                if abs(u[0]) > cap+1.e-6 or abs(u[1]) > .080001:
                    self.reject('Work speed or hinge rate limit', k)
        self.report.update(peak_overload_ticks=peak_overload,
                           hits=max(r['hits']+r['traffic_hits'] for r in self.exe),
                           lpv_solves=max(r['solves'] for r in self.truth))

    def travel(self):
        """Use the same 20 Hz remaining-distance gate as the travel experiment."""
        legs = []
        peaks = {'empty': [], 'loaded': []}
        references = {}
        cursor = LegCursor()
        low = False
        last = None
        for k in range(self.n):
            r = self.rows[k]
            m, s, p = r['obs'], r['stage_pre'], r['path_pre']
            if s not in TRANSIT:
                if p is not None:
                    raise ValueError(f'Stale path at {k}')
                continue
            rev = p['revision']
            if rev != last:
                check(p.get('geometry') and (last is None or rev == last+1), 'Missing path revision')
                check(p['goal'] == p['geometry']['poses'][-1], 'Changed path endpoint')
                references[rev] = np.asarray(p['geometry']['poses'], dtype=float)
                last = rev
                legs.append(dict(stage=s, start=k, end=k, goal=p['goal'], forward=p['forward']))
                if k % 5:
                    self.reject('Leg entered off the policy clock', k)
                if k and self.rows[k-1]['stage_pre'] not in TRANSIT and (
                        abs(m['speed']) >= .025 or abs(m['wheel_speed']) >= .035 or
                        abs(self.exe[k-1]['speed_cmd']) > .001 or abs(self.exe[k-1]['rate_cmd']) > .001):
                    self.reject('Travel started before a verified stop', k)
            item = legs[-1]
            check(item['goal'] == p['goal'] and item['stage'] == s and item['forward'] == p['forward'],
                  'Leg changed without a new path')
            item['end'] = k
            loaded = s in ('ExitBay', 'EnterDock')
            if min(m['lip_height'], m['heel_height']) < (.46 if loaded else .04):
                self.reject('Travel ground clearance', k)
            if loaded and (m['curl'] < .074 or m['hopper_kg'] > 3150. or m['free_height'] < .26):
                self.reject('Load or receiver permission lost', k)
            guide = cursor.project(m, p)
            if guide is None or not p['stop_at_end'] or abs(m['gamma']) > .414:
                self.reject('Lost path, stop or steering permission', k)
            elif s == 'EnterDock' and k % 5 == 0:
                left = np.float32(guide[1])/np.float32(30.)
                low = left*np.float32(30.) >= 5.
            if s != 'EnterDock' or low:
                peaks['loaded' if loaded else 'empty'].append((k, *_carry(self.exe[k], s)))
        for part, data in peaks.items():
            if not data:
                continue
            prefix = '' if part == 'loaded' else 'empty_'
            self.report[prefix+'carry_steps'] = len(data)
            for i, key in enumerate(('lift', 'curl'), 1):
                row = max(data, key=lambda r: r[i])
                self.report[prefix+key+'_mm'] = row[i]
                self.report[prefix+key+'_tick'] = row[0]
                if row[i] > 2.:
                    self.reject(part+' '+key+' exceeds 2 mm', next(r[0] for r in data if r[i] > 2.))
        for item in legs:
            k = item['end']
            m = self.rows[k]['obs']
            x, y, yaw, _ = item['goal']
            distance = hypot(m['x']-x, m['y']-y)
            angle = abs(remainder(m['yaw']-yaw, tau))
            stable = (k-item['start'] >= 25 and _stop(self.rows, self.exe, k))
            passed = bool(stable and distance <= .14 and angle <= .06 and
                          abs(m['gamma']) <= .009 and abs(m['wheel_speed']) < .035)
            if item['stage'] == 'EnterDock':
                passed &= _gate(m, self.step['dock_y'])
            item.update(distance_m=distance, heading_rad=angle, stable=stable, passed=passed)
            if not passed:
                self.reject(item['stage']+' endpoint or independent stop', k)
        self.report.update(stops=legs, stopped=sum(leg['passed'] for leg in legs))
        # Same independent rear-axle projection as v3_travel_data.spatial_errors.
        # Aggregate the two loaded legs together. Keep both empty runs separate.
        errors = {}
        for q in self.truth:
            k = int(q['tick'])
            if k >= self.n or self.rows[k]['stage_pre'] not in TRANSIT:
                continue
            row = self.rows[k]
            path = references[row['path_pre']['revision']]
            diff = np.array([q['x'], q['y']])-path[:, :2]
            i = int(np.argmin((diff*diff).sum(axis=1)))
            yaw = path[i, 2]
            lateral = -diff[i, 0]*sin(yaw)+diff[i, 1]*cos(yaw)
            stage = row['stage_pre']
            group = 'haul' if stage in ('ExitBay', 'EnterDock') else stage
            errors.setdefault(group, []).append((k, float(lateral)**2))
        rmse = {}
        for name, samples in errors.items():
            rmse[name] = fmean(v for _, v in samples)**.5
            if rmse[name] > .15:
                self.reject(name+' rear lateral RMSE exceeds 15 cm', samples[-1][0])
        self.report['truth_lateral_rmse_m'] = rmse
        if self.end == 'Complete' and (tuple(dict.fromkeys(leg['stage'] for leg in legs)) != TRANSIT
                                       or not all(peaks.values())):
            self.reject('Missing physical travel segment')

    def scoop(self):
        """Recompute the tare, contact, withdrawal and scale events from past measurements."""
        tare_window, weights = deque(maxlen=55), []
        force = slip = position = 0.
        contact = start = toe = tare = origin = release = None
        streak = ready = stable = still = stall = 0
        first_bound = first_break = weigh_tick = estimate = None
        peak_lip = peak_rear = peak_true = peak_integral = 0.
        peak_at = {}
        peak_curl = None
        retreat = None
        entry = None
        for k, r in enumerate(self.rows):
            s, m, nxt = r['stage_pre'], r['obs'], r['cmd']['stage']
            if s not in SCOOP:
                continue
            if start is None:
                start = k
            if s in ('Approach', *DIG, 'Reverse'):
                e = r['supervisor']['entry']
                check(e and len(e) == 3 and all(_finite_number(v) for v in e), 'Missing measured entry')
                if entry is None:
                    entry = e
                    scan = self.starts.get('Approach')
                    if not scan or any(abs(e[i]-scan[key]) > (1.e-6 if i == 2 else 6.e-6)
                                       for i, key in enumerate(('entry_x', 'entry_y', 'entry_yaw'))):
                        self.reject('Wrong entry target', k)
                elif e != entry:
                    self.reject('Changed entry target', k)
            prior = self.exe[k-1]['speed_cmd'] if k else 0.
            force += .11*(m['left_n']+m['right_n']-force)
            ratio = max(0., min(1., 1.-m['speed']/m['wheel_speed'])) if m['wheel_speed'] > .1 else 0.
            slip += .10*(ratio-slip)
            position += .01*m['speed']
            if abs(m['gamma']) > .09:
                self.reject('Scoop alignment', k)
            if ((k-start >= 100 or abs(m['speed']) > .025) and min(m['lip_height'], m['heel_height']) < .004):
                self.reject('Scoop ground clearance', k)
            if s in ('Start', 'Lower'):
                if position > .80:
                    self.reject('Left preparation band before scan', k)
                if _at(m, (-.048, -.035), .001, .0015):
                    steady = abs(m['speed']-prior) < .06 and slip < .20
                    tare_window.append(force if steady else None)
                else:
                    tare_window.clear()
                if nxt == 'Scan' and (m['lip_height'] > .11 or abs(m['heel_height']-m['lip_height']) > .04):
                    self.reject('Cutting posture', k)
            if s == 'Scan':
                readings = [a for a in m['scan'] if .4 <= a <= 5.8]
                loads = [a for a in tare_window if a is not None]
                if (len(m['scan']) != 5 or len(readings) < 3 or len(tare_window) < 55 or len(loads) < 30):
                    self.reject('No valid tare or toe scan', k)
                else:
                    tare = median(loads)
                    toe = position+m['reach']+median(readings)
            if toe is not None and contact is None and s == 'Probe':
                offset = position+m['reach']-toe
                if offset > .86 or (offset < -.11 and (force-tare > 42000. or slip > .65)):
                    self.reject('Early resistance or missing contact', k)
                loaded = force-tare > 4400. or slip > .20
                streak = streak+1 if 0. <= offset <= .82 and loaded else 0
                if streak >= 8:
                    contact = progress_tick = k
                    contact_rear = progress_at = position
                    yaw = r['supervisor']['entry'][2]
                    nx, ny = cos(yaw), sin(yaw)
                    origin = _projection(m, nx, ny)
                    true_origin = nx*self.exe[k]['lip_x']+ny*self.exe[k]['lip_z']
            if nxt == 'Cut' and s != 'Cut' and contact != k:
                self.reject('Cut without matching contact confirmation', k)
            if contact is not None and s in DIG:
                blade, rear = _projection(m, nx, ny)
                integral = position-contact_rear
                actual = nx*self.exe[k]['lip_x']+ny*self.exe[k]['lip_z']-true_origin
                for name, current, best in (('lip', blade-origin[0], peak_lip),
                                            ('native_lip', actual, peak_true),
                                            ('rear', rear-origin[1], peak_rear),
                                            ('integrated', integral, peak_integral), ('curl', m['curl'], peak_curl)):
                    if best is None or current > best or name not in peak_at:
                        peak_at[name] = k
                peak_lip = max(peak_lip, blade-origin[0])
                peak_rear = max(peak_rear, rear-origin[1])
                peak_integral = max(peak_integral, integral)
                peak_curl = m['curl'] if peak_curl is None else max(m['curl'], peak_curl)
                peak_true = max(peak_true, actual)
                exceeded = [key for key, value, limit in (('lip', float(np.float32(peak_lip)), 1.25),
                            ('rear', float(np.float32(rear-origin[1])), 1.33),
                            ('integrated', integral, 1.33), ('curl', m['curl'], .089)) if value > limit]
                sample = dict(tick=k, lip_m=peak_lip, rear_m=rear-origin[1], curl_m=m['curl'],
                              integrated_m=integral, native_lip_m=actual)
                if s in ('Cut', 'Fill'):
                    if k-progress_tick > 40:
                        stall = stall+k-progress_tick if position-progress_at < .025 else 0
                        progress_tick, progress_at = k, position
                    if stall > 125:
                        self.reject('Stalled in cut', k)
                    unloaded = tare + min(1., max(0., (m['lift']+.048)/.118))*(46780.-tare)
                    if (peak_lip >= .71 and force-unloaded >= .35*110000. and
                            m['lift'] < -.040 and m['curl'] < -.023):
                        exceeded.append('flat')
                    if exceeded and first_bound is None:
                        first_bound = dict(sample, axes=exceeded)
                    if exceeded and nxt in ('Cut', 'Fill'):
                        self.reject('Continued filling after exit bound', k)
                    if nxt == 'Breakout' and first_break is None:
                        first_break = sample
                if k < self.n and (exceeded or first_bound) and abs(self.exe[k]['speed_cmd']) >= .03:
                    self.reject('Propulsion after loading bound', k)
                clear = (abs(m['speed']) < .035 and abs(m['wheel_speed']) < .045 and
                         m['lift'] >= .028 and m['curl'] >= .082 and m['lip_height'] >= .82 and
                         m['heel_height'] >= .53 and abs(prior) < .03)
                ready = ready+1 if clear and s == 'Breakout' else 0
                if nxt == 'Reverse':
                    if ready < 4:
                        self.reject('Reverse without four clear samples', k)
                    release = k
                    pullout = position
                    start_lift = max(.036, self.exe[k]['lift_cmd']) if k < self.n else .036
            if s == 'Reverse':
                if release is None:
                    self.reject('No breakout evidence', k)
                else:
                    travel = pullout-position
                    expected = start_lift+(.070-start_lift)*min(1., max(0., travel/1.45))
                    if (m['heel_height'] < .46 or m['lip_height'] < .72 or m['curl'] < .074 or
                            (travel > .25 and (expected-m['lift'] > .010 or m['curl'] < .088))):
                        self.reject('Lost extraction clearance', k)
                    retreat = contact_rear-position
                    stopping = (retreat >= 1.75 and _at(m, CARRY, .001, .0015)
                                and abs(m['speed']) < .025 and abs(m['wheel_speed']) < .045)
                    still = still+1 if stopping else 0
                    if nxt == 'Weigh' and still < 12:
                        self.reject('Unverified retreat or weighing stop', k)
            if s == 'Weigh' and estimate is None:
                if _at(m, CARRY, .001, .0015) and abs(m['speed']) <= .025:
                    stable += 1
                    if stable >= 49:
                        weights.append(force)
                    if len(weights) == 100:
                        estimate = max(0., (fmean(weights)-46780.)/66.8)
                        weigh_tick = k
                else:
                    stable = 0
                    weights.clear()
        if first_break:
            self.report['after_breakout'] = dict(
                peak_ticks=peak_at, lip_m=peak_lip-first_break['lip_m'],
                native_lip_m=peak_true-first_break['native_lip_m'],
                rear_m=peak_rear-first_break['rear_m'], curl_m=peak_curl-first_break['curl_m'],
                integrated_m=peak_integral-first_break['integrated_m'],
                to_reverse_ticks=None if release is None else release-first_break['tick'])
        self.report.update(contact_tick=contact, reverse_tick=release, tare_n=tare, weigh_tick=weigh_tick,
                           estimate_kg=estimate, weighed=estimate is not None,
                           sufficient_estimate=estimate is not None and estimate >= 600.,
                           exit_bound=first_bound, breakout=first_break, retreat_m=retreat,
                           lip_peak_m=peak_lip if contact is not None else None,
                           native_lip_peak_m=peak_true if contact is not None else None,
                           rear_peak_m=peak_rear if contact is not None else None,
                           integrated_peak_m=peak_integral if contact is not None else None, peak_curl_m=peak_curl)

    def cut(self):
        """Freeze extraction success when the controller leaves the first weighing.

        Only this prefix is eligible for a cut curriculum score. In particular a
        later crash must neither erase a valid scoop nor earn delivery credit.
        """
        result = self.report
        closing = self.starts.get('Seal', self.starts.get('Weighed'))
        result.update(cut_pass=False, cut_tick=None, cut_reason='No completed weighing')
        if closing is None:
            if self.end in ('Complete', 'Weighed') or 'ExitBay' in self.phase:
                self.reject('Missing weighing transition')
            return
        k = int(closing['tick'])
        result['cut_tick'] = k
        if (k >= len(self.rows) or self.rows[k]['stage_pre'] != 'Weigh' or
                result['weigh_tick'] != k or result['contact_tick'] is None or
                result['breakout'] is None or result['reverse_tick'] is None):
            self.reject('Incomplete dig events', k)
        if (not result['sufficient_estimate'] or
                abs(closing['estimate_kg']-result['estimate_kg']) > .02):
            self.reject('Insufficient or incorrect estimate at seal', k)
        prefix = [q for q in self.truth if q['tick'] <= k]
        groups = [(s, list(g)) for s, g in groupby(prefix, key=lambda q: q['stage'])]
        if [s for s, _ in groups] != ['Prepare', 'ToBay', *SCOOP, closing['stage']]:
            self.reject('Out-of-order loading stages', k)
        else:
            part = dict(groups)
            step = self.step
            start, scan = part['Start'][0], part['Approach'][0]
            if (abs(start['x']-step['lane_x']) > .20 or abs(start['y']-step['scan_y']) > .30 or
                    abs(remainder(start['yaw']-step['scan_yaw'], tau)) > .07 or start['bucket_kg'] >= 10):
                self.reject('Loading lane or initial bucket state', int(start['tick']))
            if (not dispatch.fresh(scan, int(step['source'][1:])) or not .4 <= scan['toe_m'] <= 5.8 or
                    not -25. <= scan[step['hopper'].lower()+'_kg'] <= 3150. or scan['depth_m'] < .26):
                self.reject('Unverified material scan or receiver capacity', int(scan['tick']))
            try:
                result['entry'] = dispatch.audit_bite(part, step['source'])
                weight = dispatch.weighing(part['Weigh'])
                payload = fmean(r['carried_kg'] for r in weight)
                minimum = min(r['bucket_kg'] for r in weight)
                result.update(payload_kg=payload, minimum_bucket_kg=minimum)
                if payload < 600. or minimum < 600.:
                    self.reject('Underfilled bucket', k)
            except ValueError as exc:
                self.reject('Loading audit: '+str(exc), k)
        if any(r['clearance_m'] <= 0. or r['delivered'] != 0 or r['hits'] or r['traffic_hits']
               for r in prefix):
            self.reject('Collision, obstacle clearance or early delivery during loading', k)
        errors = [name for name, t in self.errors.items() if t is not None and t <= k]
        result.update(cut_pass=not errors, cut_reason=' | '.join(errors))

    def receiver(self):
        """Check authorization at the actual transitions before crediting any transfer."""
        dock_y = self.step['dock_y']
        ready = dwell = 0
        withdrawal = base = None
        window = deque(maxlen=100)
        for k, r in enumerate(self.rows):
            s, m, nxt = r['stage_pre'], r['obs'], r['cmd']['stage']
            if s not in ('Raise', *OVER_RIM, 'LowerClear', 'Verify'):
                continue
            room = -25. <= m['hopper_kg'] <= 3150. and m['free_height'] >= .26
            height = min(m['lip_height'], m['heel_height'])
            if s == 'Raise' and (not room or not _align(m, dock_y) or (nxt == 'Dock' and not _gate(m, dock_y))):
                self.reject('Lost gate alignment, clearance or capacity', k)
            if s in OVER_RIM and (height < 1.75 or m['lift'] < .24):
                self.reject('Lost rim clearance', k)
            if s in ('Dock', 'BackClear', 'LowerClear') and (
                    abs(m['y']-dock_y) > .18 or abs(m['yaw']) > .09 or abs(m['gamma']) > .07):
                self.reject('Docking corridor', k)
            if s == 'Dock':
                if m['x'] > 8.25 and m['lift'] < .375:
                    self.reject('Lift lag at hopper', k)
                permit = (m['hopper_id'] == self.step['hopper'] and abs(m['speed']) <= .04
                          and abs(m['wheel_speed']) <= .045 and m['free_height'] >= .07
                          and height >= 1.75 and abs(m['x']-8.70) <= .10 and abs(m['y']-dock_y) <= .10
                          and abs(m['yaw']) <= pi/60 and abs(m['gamma']) <= .07)
                ready = ready+1 if permit else 0
                if nxt == 'Tip':
                    if not (room and ready >= 30 and _at(m, (.40, .095)) and _stop(self.rows, self.exe, k, 30)):
                        self.reject('No verified discharge posture, room or stop', k)
                    base = m['hopper_kg']
            if s == 'Tip':
                if abs(m['speed']) > .04 or abs(self.exe[k]['speed']) > .04 or m['free_height'] < .07:
                    self.reject('Unsafe discharge', k)
                dwell = dwell+1 if _at(m, (.40, -.14)) and abs(m['speed']) < .025 else 0
                if dwell >= 165:
                    self.report['tipped'] = True
                if nxt == 'RollBack' and dwell < 165:
                    self.reject('Insufficient tip dwell', k)
            if s == 'RollBack' and nxt == 'BackClear':
                if not (m['curl'] >= -.055 and abs(m['speed']) < .025 and m['lip_height'] > 2.40):
                    self.reject('Premature hopper withdrawal', k)
                withdrawal = m['x']
            if s == 'BackClear' and (withdrawal is None or (withdrawal-m['x'] > .70 and m['curl'] < .045)):
                self.reject('Lagging rollback', k)
            if s == 'LowerClear' or nxt == 'LowerClear':
                corner = m['x']+max(5.36, m['reach'])+.24+1.20*abs(sin(m['yaw']+m['gamma']))
                if m['x'] > 7.12 or corner > 12.80-.08 or m['curl'] < .09:
                    self.reject('Lowering before clearing rim', k)
            if s == 'LowerClear' and nxt == 'Verify':
                if not (_at(m, CARRY) and abs(m['x']-6.45) <= .10 and _stop(self.rows, self.exe, k, 30)):
                    self.reject('No verified withdrawal stop', k)
            if s == 'Verify':
                if abs(m['speed']) <= .025 and max(abs(m[key]-a) for key, a in zip(('lift', 'curl'), CARRY)) <= .002:
                    window.append((m['hopper_kg'], m['left_n']+m['right_n']))
                else:
                    window.clear()
        gain = residual = spread = None
        if base is not None and len(window) == 100:
            weights, force = zip(*window)
            spread = max(weights)-min(weights)
            gain = fmean(weights)-base
            residual = max(0., (fmean(force)-46780.)/66.8)
        load = self.report['estimate_kg']
        if self.end == 'Complete' or 'ReturnPark' in self.phase:
            if not (gain is not None and spread < 25. and load is not None and
                    gain >= .9*load and residual <= .05*load):
                self.reject('Missing or invalid 100 Hz receipt')
            if 'ReturnPark' not in self.starts or gain is None or abs(self.starts['ReturnPark']['delta_kg']-gain) > .02:
                self.reject('Wrong credited receipt')
        self.report.update(receipt_gain_kg=gain, scale_span_kg=spread, residual_estimate_kg=residual)
        if self.end == 'Complete' and 'Parking' in self.phase:
            parked = self.phase['Parking'][-50:]
            x, y, yaw = dispatch.PARK
            self.report['parked'] = bool(len(parked) == 50 and _stop(self.rows, self.exe, self.n, 50) and all(
                hypot(m['x']-x, m['y']-y) <= .14 and abs(remainder(m['yaw']-yaw, tau)) <= .06
                and abs(m['gamma']) <= .015 and _at(m, CARRY, .002, .002)
                for m in (self.rows[k]['obs'] for k in parked)))
        if self.end == 'Complete' and not (self.report['tipped'] and self.report['parked']):
            self.reject('Incomplete discharge or parking')

    def inventory(self):
        """Keep real readings on failed trials. Missing measurements stay null."""
        measured = {}
        if 'Tip' in self.starts:
            tip = self.starts['Tip']
            end = self.truth[-1]
            scale = self.step['hopper'].lower()+'_kg'
            self.report['last_scale_gain_kg'] = end[scale]-tip[scale]
        for stage in ('Weigh', 'Verify'):
            if stage == 'Weigh' and 'payload_kg' in self.report:
                continue
            part = [r for r in self.truth if r['stage'] == stage]
            if not part:
                continue
            try:
                measured[stage] = dispatch.weighing(part)
            except ValueError:
                self.reject('Invalid independent '+stage+' window')
        if 'Weigh' in measured:
            weight = measured['Weigh']
            payload = fmean(r['carried_kg'] for r in weight)
            minimum = min(r['bucket_kg'] for r in weight)
            self.report.update(payload_kg=payload, minimum_bucket_kg=minimum)
            if payload < 600 or minimum < 600:
                self.reject('Underfilled bucket')
        if 'Verify' in measured and 'Tip' in self.starts:
            part, tip = measured['Verify'], self.starts['Tip']
            station = self.step['hopper'].lower()
            scale, inside = station+'_kg', station+'_inside'
            kg = fmean(r[scale] for r in part)-tip[scale]
            spread = max(r[scale] for r in part)-min(r[scale] for r in part)
            self.report.update(raw_gain_kg=kg, particles_kg=fmean(r[inside] for r in part)-tip[inside],
                               residual_kg=max(fmean(r[f] for r in part) for f in ('bucket_kg', 'carried_kg')))
            if (spread < 25. and self.report['scale_span_kg'] is not None and
                    self.report['scale_span_kg'] < 25.):
                self.report['kg'] = kg
        if self.end == 'Complete' and self.report['kg'] is None:
            self.reject('Missing stable scale gain')

    def finalize(self, plan):
        if self.end == 'Weighed':
            self.reject('Weighed', self.n)
        if self.end == 'Complete':
            # Retain every original dispatch check. Only the two LPV-evidence
            # hooks change, after checking ownership and zero solve counts.
            def controlled(stage, leg):
                indices = self.phase.get(stage, ())
                return bool(indices and leg and all(self.rows[i].get('travel', {}).get('writer') == 'cycle'
                                                     for i in indices))
            physical = dispatch.audit(self.trace, plan, policy_evidence=controlled, transit_evidence=controlled)
            self.report['dispatch_passed'] = physical['task_completed']
            for issue in physical.get('errors', []):
                self.reject(issue)
        self.report['pass'] = not self.errors and self.report['dispatch_passed']
        self.report['errors'] = self.errors
        self.report['reason'] = ' | '.join(self.errors)
        return self.report


def _projection(m, nx, ny):
    """Project the rear axle and lip on the same measured entry normal."""
    g, reach, yaw = m['gamma'], m['reach'], m['yaw']
    lateral = ((reach-1.48)*sin(g)+.05)/cos(g)
    rear = m['x']*nx+m['y']*ny
    return (rear+reach*(nx*cos(yaw)+ny*sin(yaw))+lateral*(-nx*sin(yaw)+ny*cos(yaw)), rear)


def audit(prefix: Path, plan: Path) -> dict:
    """Score a finished or physically failed trial. Incomplete records are errors.

    kg is the independently sampled stable target scale gain, without any
    failure discount. receipt_gain_kg is its separate 100 Hz controller estimate.
    lift_mm/curl_mm are absolute peaks in the loaded low-carry window.
    """
    try:
        run = _Audit(*_read(prefix, plan))
        run.protection()
        run.travel()
        run.scoop()
        run.cut()
        run.receiver()
        run.inventory()
        result = run.finalize(plan)
        json.dumps(result, allow_nan=False)
        return result
    except (OSError, TypeError, IndexError, KeyError, AttributeError, OverflowError, csv.Error) as exc:
        raise ValueError(f'Invalid cycle evidence at {prefix}: {exc}') from exc
