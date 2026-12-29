"""Only pre-control geometry. World poses are consumed here and never returned as actor inputs."""
from math import cos, sin, pi, tan
from statistics import median

import numpy as np


LOOKAHEAD = np.array([0., .2, .5, 1., 2., 3., 4.5, 6.])
TRAVEL = ('ToBay', 'ExitBay', 'EnterDock', 'ExitDock', 'EnterBay', 'ReturnPark')
ENTRY = ('Start', 'Lower', 'Scan', 'Approach', 'Probe', 'Cut', 'Fill', 'Breakout', 'Reverse')
CONTACT = ('Cut', 'Fill', 'Breakout')
DOCK = ('Raise', 'Dock', 'Tip', 'RollBack', 'BackClear', 'LowerClear')
RIM = 1.45
FACE_X = 12.80


def local(pose, x, y):
    c, s = cos(pose['yaw']), sin(pose['yaw'])
    dx, dy = x - pose['x'], y - pose['y']
    return dx*c + dy*s, -dx*s + dy*c


def lip_xy(obs):
    # 'reach' is the longitudinal projection onto the rear frame. Recover
    # the lateral component from the hinge and the calibrated 50 mm offset.
    reach, g = obs['reach'], obs['gamma']
    lateral = (reach - 1.48)*tan(g) + .05/cos(g)
    c, s = cos(obs['yaw']), sin(obs['yaw'])
    return obs['x'] + reach*c - lateral*s, obs['y'] + reach*s + lateral*c


class LegCursor:
    """Projection onto one unwrapped, directed polyline, bounded around the last projection."""
    def __init__(self):
        self.revision = None
        self.arc = self.poses = self.cursor = None
        self.last_pose = None

    def _install(self, path):
        geom = path['geometry']
        arc = np.array(geom['arc'], dtype=float)
        poses = np.array(geom['poses'], dtype=float)
        if (arc.ndim != 1 or len(arc) < 2 or poses.shape != (len(arc), 4)
                or not np.isfinite(poses).all() or not np.isfinite(arc).all()
                or abs(arc[0]) > 1e-7 or (np.diff(arc) < 0).any() or arc[-1] <= 0
                or abs(arc[-1]-path['length']) > 1e-6):
            raise ValueError('Invalid directed path')
        poses[:, 2] = np.unwrap(poses[:, 2])
        self.arc, self.poses, self.cursor = arc, poses, None
        self.revision, self.forward = path['revision'], bool(path['forward'])
        self.last_pose = None

    def project(self, obs, path, *, usable=True):
        if path.get('geometry') is not None:
            if path['revision'] == self.revision:
                raise ValueError('Duplicate path revision')
            self._install(path)
        if (self.revision is None or path['revision'] != self.revision
                or bool(path['forward']) != self.forward):
            raise ValueError('Missing directed leg update')
        arc = self.arc
        anchor = float(path['s'])
        if not (0 <= anchor <= arc[-1] and abs(path['length']-arc[-1]) < 1e-6):
            raise ValueError('Invalid path cursor')
        # Geometry is delivered once. Keep it if the pose is stale, but
        # never let that pose move the cursor or contaminate the jump check.
        if not usable or path.get('waiting', False):
            return None
        point = np.array([obs['x'], obs['y']])
        stride = .06 + abs(obs['speed'])*.02
        # Initial handover uses the upstream pre-action cursor. Thereafter
        # neither a repeated point nor a distant branch may jump the cursor.
        if self.cursor is None:
            lo, hi = max(0., anchor-.12), min(arc[-1], anchor+.80)
        else:
            if self.last_pose is not None and np.linalg.norm(point-self.last_pose) > stride+.08:
                return None
            lo, hi = max(0., self.cursor-.025), min(arc[-1], self.cursor+stride)
        i = max(0, int(np.searchsorted(arc, lo))-1)
        j = min(len(arc), int(np.searchsorted(arc, hi, side='right'))+1)
        xy = self.poses[i:j, :2]
        d = xy[1:]-xy[:-1]
        rel = point-xy[:-1]
        frac = np.clip((rel*d).sum(axis=1)/np.maximum((d*d).sum(axis=1), 1e-14), 0., 1.)
        k = int(np.argmin(((rel-frac[:, None]*d)**2).sum(axis=1)))
        s = arc[i+k]+frac[k]*(arc[i+k+1]-arc[i+k])
        s = min(hi, max(lo, s))
        poses = np.stack([np.interp(s+LOOKAHEAD, arc, col) for col in self.poses.T], axis=1)
        if np.linalg.norm(point-poses[0, :2]) > .55:
            return None
        self.cursor, self.last_pose = s, point
        return poses, arc[-1]-s, (1 if self.forward else -1), path['speed_limit'], path['stop_at_end']


def band(obs, stage, sup, contact):
    """Short straight working bands, supplied by measured entry or receiver geometry."""
    x, y = obs['x'], obs['y']
    if stage in ENTRY:
        entry = sup['entry']
        px, py, yaw = entry if entry is not None else (sup['lane'], -5.58, pi/2)
        dx, dy = cos(yaw), sin(yaw)
        progress = (x-px)*dx + (y-py)*dy
        base = (px+progress*dx, py+progress*dy)
        if stage == 'Reverse':
            if contact.rear is None:
                return None
            distance = (x-contact.rear[0])*dx + (y-contact.rear[1])*dy + 1.75
            sign, cap, stop = -1, .68, True
        else:
            if contact.rear is not None:
                distance = 1.33-contact.rear_advance
            elif entry is not None:
                distance = -progress - obs['reach'] + 1.33
            else:
                # Before the first scan only the setup lane is known.
                distance = .80-progress
            sign = 1
            cap = .83 if stage in ('Scan', 'Approach') else .45
            stop = False  # The bound is a work envelope, not a position target.
    elif stage in ('Raise', 'Dock', 'BackClear', 'LowerClear'):
        sign = 1 if stage in ('Raise', 'Dock') else -1
        cap = .26 if stage == 'LowerClear' else .49
        distance = 8.70-x if sign == 1 else x-6.45
        yaw, dx, dy, stop = 0., 1., 0., True
        base = x, sup['dock_y']
    else:
        return None
    poses = np.column_stack((base[0]+sign*dx*LOOKAHEAD, base[1]+sign*dy*LOOKAHEAD,
                             np.full(8, yaw), np.zeros(8)))
    return poses, max(0., distance), sign, cap, stop


def path_vector(obs, guide):
    """64 preview and 8 path terms. Body yaw is already correct on reverse legs."""
    out = np.zeros((8, 8))
    if guide is None:
        return out.ravel(), (0., 0., 0., 0., 0., 0., 0., 1.)
    p, left, sign, cap, stop = guide
    x, y = local(obs, p[:, 0], p[:, 1])
    delta = p[:, 2]-obs['yaw']
    out[:, 0], out[:, 1] = x, y
    out[:, 2], out[:, 3] = np.sin(delta), np.cos(delta)
    out[:, 4], out[:, 5], out[:, 6], out[:, 7] = p[:, 3], cap, sign, 1.
    out[LOOKAHEAD > left+1e-9] = 0.
    lateral = (obs['y']-p[0, 1])*cos(p[0, 2]) - (obs['x']-p[0, 0])*sin(p[0, 2])
    return out.ravel(), (lateral, out[0, 2], out[0, 3], p[0, 3]-obs['gamma'], left, sign, cap, float(stop))


class Face:
    """Cache only a fresh lidar face in world coordinates, and reproject it causally."""
    def __init__(self):
        self.tick = None
        self.points = []
        self.slope = self.height = 0.

    def update(self, k, m, stage, lane, *, usable=True):
        if stage not in ENTRY:
            self.__init__()
        elif usable and m['profile'] is not None:
            if m['face_tick'] != k:
                raise ValueError('Stale profile')
            rows = [r for r in m['profile'] if abs(r['x']-lane) <= 1.11]
            self.__init__()
            if len(rows) >= 3:
                self.tick = k
                self.slope = median(r['slope'] for r in rows)
                self.height = median(r['height'] for r in rows)
                # Five fixed strips, positive left in the rear frame.
                c, s = cos(m['yaw']), sin(m['yaw'])
                for i, off in enumerate((-.78, -.39, 0., .39, .78)):
                    if m['scan'] is not None:
                        dist = m['scan'][i]
                        if .4 <= dist <= 5.8:
                            self.points.append((m['x']+(m['reach']+dist)*c-off*s,
                                                m['y']+(m['reach']+dist)*s+off*c))
                        else:
                            self.points.append(None)
                    else:
                        subset = [r for r in rows if abs(r['x']-(lane-off)) <= .21]
                        self.points.append((lane-off, median(r['toe_y'] for r in subset)) if subset else None)
        age = 0 if self.tick is None else k-self.tick
        valid = usable and self.tick is not None and 0 <= age <= 800 and sum(p is not None for p in self.points) >= 3
        features = np.zeros(12)
        if valid:
            for i, point in enumerate(self.points):
                if point is not None:
                    features[2*i] = local(m, *point)[0] - m['reach']
                    features[2*i+1] = 1.
            features[-2:] = self.slope, self.height
        return features, valid, age
