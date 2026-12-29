"""Adaptive Monte Carlo localization for a level rear-axle laser.

Consumes a surveyed map and independent relative odometry only. KLD sampling
adapts the population. Point-to-line refinement of the dominant mode reduces
grid quantization at the bucket. This is an in-process filter, not nav2_amcl.
"""
import math

import cv2
import numpy as np


def _wrap(angle):
    return (angle + np.pi) % (2*np.pi) - np.pi


class _Field:
    """Nearest surveyed samples and normals on a 5 cm likelihood grid."""
    cell = .05

    def __init__(self, xy):
        xy = np.asarray(xy, float)
        if xy.ndim != 2 or xy.shape[1] != 2 or len(xy) < 50 or not np.isfinite(xy).all():
            raise ValueError('Invalid horizontal survey')
        self.origin = np.floor(xy.min(axis=0)) - 1.
        coords = np.rint((xy-self.origin)/self.cell).astype(int)
        width, height = coords.max(axis=0) + 21
        if width * height > 15_000_000:
            raise ValueError('Survey exceeds local map size')
        occupied = np.zeros((height, width), np.uint8)
        u, v = coords.T
        occupied[v, u] = 1
        self.distance, self.labels = cv2.distanceTransformWithLabels(
            1-occupied, cv2.DIST_L2, 5, labelType=cv2.DIST_LABEL_PIXEL)
        self.distance *= self.cell
        # Fit normals to the metric points, not to rounded pixel centres.
        ids = self.labels[v, u]
        self.targets = np.zeros((ids.max()+1, 2))
        self.targets[ids] = xy
        offset = np.arange(-2, 3)
        local = self.labels[v[:, None, None]+offset[:, None], u[:, None, None]+offset]
        mask = occupied[v[:, None, None]+offset[:, None], u[:, None, None]+offset]
        d = (self.targets[local]-xy[:, None, None, :])*mask[..., None]
        d = d.reshape(len(xy), -1, 2)
        ev, vec = np.linalg.eigh(d.transpose(0, 2, 1) @ d)
        self.normal = np.zeros_like(self.targets)
        # Discard isolated samples and sharp corners during local fitting.
        good = (ev[:, 1] > .004) & (ev[:, 0] < .05*ev[:, 1])
        self.normal[ids[good]] = vec[good, :, 0]

    def pixels(self, x, y):
        u = np.rint((x-self.origin[0])/self.cell).astype(int)
        v = np.rint((y-self.origin[1])/self.cell).astype(int)
        return v.clip(0, self.labels.shape[0]-1), u.clip(0, self.labels.shape[1]-1)


class Amcl:
    """One step per 720-beam ring, radians CCW, metres, no global pose feedback."""
    _angles = np.arange(720)*(np.pi/360)
    _rays = np.column_stack((np.cos(_angles), np.sin(_angles)))
    _minimum, _maximum = 96, 1024

    def __init__(self, map_xy, prior, *, seed=1173):
        self._field = _Field(map_xy)
        self._rng = np.random.default_rng(seed)
        self.reset(prior)

    def reset(self, prior):
        """Seed one or more equally likely (x, y, yaw) acquisition hypotheses."""
        centers = np.atleast_2d(np.asarray(prior, float))
        if not (centers.ndim == 2 and centers.shape[1] == 3 and
                1 <= len(centers) <= 16 and np.isfinite(centers).all()):
            raise ValueError('Invalid AMCL initial pose')
        # Shared local offsets give symmetric hypotheses the same sampling odds.
        noise = self._rng.normal(size=(self._maximum//len(centers), 3))*(.32, .32, .038)
        noise[0] = 0.
        self._samples = np.concatenate([self._move(p, noise) for p in centers])
        self.count = len(self._samples)
        self._acquiring = True
        self.confidence = 0.
        self.inliers, self.rmse = 0, math.inf
        self.covariance = np.diag([.32**2, .32**2, .038**2])

    @staticmethod
    def _move(origin, delta):
        x, y, yaw = origin.T
        dx, dy, turn = delta.T
        co, si = np.cos(yaw), np.sin(yaw)
        return np.column_stack((x+co*dx-si*dy, y+si*dx+co*dy, _wrap(yaw+turn)))

    def _weights(self, p, scan):
        # Bound cost per scan and temper neighbouring beams' correlation.
        beam = scan[np.linspace(0, len(scan)-1, min(144, len(scan)), dtype=int)]
        x, y, yaw = p.T[:, :, None]
        co, si = np.cos(yaw), np.sin(yaw)
        dx, dy = beam.T
        index = self._field.pixels(x+co*dx-si*dy, y+co*dy+si*dx)
        sigma = .16 if self._acquiring else .055
        d = self._field.distance[index]/sigma
        # A uniform outlier component tolerates traffic and changing stockpiles.
        logp = np.log(.07+.93*np.exp(-.5*d*d)).mean(axis=1)*45.
        w = np.exp(logp-logp.max())
        return w/w.sum()

    def _resample(self, p, w):
        # Fox KLD bound, epsilon = 0.06, 99% normal quantile. Check every
        # 32 draws to avoid a Python loop over individual particle draws.
        indices = self._rng.choice(len(w), self._maximum, p=w)
        bins = np.floor(p/(.10, .10, .01)).astype(np.int64)
        _, first = np.unique(bins[indices], axis=0, return_index=True)
        seen = np.cumsum(np.bincount(first, minlength=self._maximum))
        for n in range(self._minimum, self._maximum+1, 32):
            k = max(1, int(seen[n-1])-1)
            b = 2./(9*k)
            if n >= k/.12 * (1.-b+2.326*math.sqrt(b))**3:
                break
        return p[indices[:n]]

    def _refine(self, pose, scan):
        field = self._field
        out = pose.copy()
        widths = (.55, .25, .12, .07, .06) if self._acquiring else (.20, .10, .06, .06)
        for gate in widths:
            c, s = math.cos(out[2]), math.sin(out[2])
            rays = scan @ np.array([[c, s], [-s, c]])
            world = rays+out[:2]
            ids = field.labels[field.pixels(*world.T)]
            offsets = world-field.targets[ids]
            normals = field.normal[ids]
            keep = ((offsets**2).sum(axis=1) < gate**2) & np.any(normals, axis=1)
            normal = normals[keep]
            if len(normal) < max(90, .30*len(scan)):
                raise RuntimeError('AMCL has insufficient static returns')
            # Parallel walls constrain yaw and only one translation. A few
            # accidental corner hits must not restore apparent observability.
            if np.linalg.eigvalsh(normal.T @ normal)[0] < max(15, .05*len(normal)):
                raise RuntimeError('AMCL lacks independent wall directions')
            err = (offsets[keep]*normal).sum(axis=1)
            dx, dy = rays[keep].T
            j = np.column_stack((normal, dx*normal[:, 1]-dy*normal[:, 0]))
            scale = 1./np.sqrt(1.+(err/(gate*.4))**2)
            step, _, rank, sv = np.linalg.lstsq(j*scale[:, None], -err*scale, rcond=None)
            if rank != 3 or sv[0] > 250*sv[-1]:
                raise RuntimeError('AMCL degenerate geometry')
            out += step
        self.rmse, self.inliers = float(np.sqrt(np.mean(err**2))), len(err)
        if self.rmse > .03 or np.linalg.norm(out[:2]-pose[:2]) > widths[0] or abs(out[2]-pose[2]) > .05:
            raise RuntimeError('AMCL registration rejected')
        out[2] = _wrap(out[2])
        return out

    def step(self, delta, ranges):
        """Propagate by body-frame (forward, left, turn), then match one scan.

        A failed observation never commits the particle prediction. The caller
        should stop and reset with verified hypotheses before resuming.
        """
        delta = np.asarray(delta, float)
        r = np.asarray(ranges, float)
        if (delta.shape != (3,) or not np.isfinite(delta).all() or
                np.linalg.norm(delta[:2]) > 1. or abs(delta[2]) > .4):
            raise RuntimeError('Invalid AMCL odometry increment')
        if r.shape != (720,):
            raise RuntimeError('Invalid AMCL ring length')
        valid = np.isfinite(r) & (r > .25) & (r <= 90.)
        if valid.sum() < 100:
            raise RuntimeError('AMCL has too few valid beams')
        scan = r[valid, None]*self._rays[valid]
        travel = np.linalg.norm(delta[:2])
        noise = (.005+.12*travel, .004+.04*travel, .0007+.035*abs(delta[2]))
        motion = delta if self._acquiring else delta+self._rng.normal(size=self._samples.shape)*noise
        p = self._move(self._samples, motion)
        w = self._weights(p, scan)
        # Circular, local statistics avoid averaging across opposing hypotheses.
        peak = p[w.argmax()]
        diff = p-peak
        diff[:, 2] = _wrap(diff[:, 2])
        mode = ((diff[:, :2]**2).sum(axis=1) < .75**2) & (abs(diff[:, 2]) < .1)
        self.confidence = float(w[mode].sum())
        if self.confidence < .75:
            raise RuntimeError('AMCL ambiguous poses')
        weights = w[mode]/self.confidence
        mean = weights @ diff[mode]
        pose = peak+mean
        refined = self._refine(pose, scan)
        centered = diff[mode]-mean
        self.covariance = (centered.T*weights) @ centered
        p[mode] += refined-pose
        p[:, 2] = _wrap(p[:, 2])
        self._samples = self._resample(p, w)
        self.count = len(self._samples)
        self._acquiring = False
        return tuple(map(float, refined))
