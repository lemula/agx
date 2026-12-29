"""Planar registration of a stabilized 3D sweep against a surveyed NDT map."""
from math import hypot

import numpy as np

from .survey import relative, rotate


def deskew(points, delta, yaw_history):
    """Move each firing to the scan end. Translation uses the LIO increment.

    The mast is level. Integrate the shape of the turn at 100 Hz, pinning both
    endpoints to FAST-LIO2. The stationary initialization sweep has zero motion.
    """
    t = np.clip(points['time'].astype(float)*10., 0., 1.)
    gyro = np.asarray(yaw_history, float)
    turn = np.interp(t, np.linspace(0., 1., len(gyro)), gyro)
    angle = turn-gyro[-1] + (t-1.)*(delta[2]-gyro[-1])
    dx, dy, _ = relative(delta, (0.,0.,0.))
    c, s = np.cos(angle), np.sin(angle)
    x, y = points['x'], points['y']
    return np.column_stack((x*c-y*s+(1-t)*dx, y*c+x*s+(1-t)*dy, points['z']))


class Ndt:
    """3D normal distributions transform with SE(2) pose increments.

    Each half-metre voxel contains the analytic mean and regularized diagonal
    covariance of uniformly sampled survey faces. Plane normals are coordinate
    axes in this hall. Exclude mixed corner cells. Exact moments avoid a
    dense point-map dependency and a costly tree traversal at every iteration.
    """
    size = .5
    origin = np.array([-22., -33., 0.])
    shape = (161, 101, 23)

    def __init__(self, survey):
        self.survey = survey
        self.axis = np.full(self.shape, -1, np.int8)
        self.mean = np.zeros((*self.shape, 3))
        for axis, k, lo, hi, zlo, zhi, _ in survey.faces:
            center = np.arange(lo+self.size/2, hi, self.size)
            levels = np.arange(zlo+self.size/2, zhi, self.size)
            u, v = np.meshgrid(center, levels)
            mu = np.stack((np.full(u.shape, k),u,v), axis=-1).reshape(-1,3)
            if axis:
                mu = mu[:, [1,0,2]]
            idx = self._index(mu)
            mixed = (self.axis[idx] != -1) & (self.axis[idx] != axis)
            self.axis[idx] = np.where(mixed, -2, axis)
            self.mean[idx] = mu
        self.rmse, self.inliers = float('inf'), 0
        self.covariance = np.eye(3)

    def _index(self, xyz):
        # Plane locations sit on half-metre boundaries. During registration
        # both sides query the same cell by rounding along the normal.
        a = np.floor((xyz-self.origin)/self.size).astype(np.int32)
        return tuple(a.T)

    def match(self, xyz, prior, acquire=False):
        good = np.isfinite(xyz).all(axis=1)
        z = xyz[:,2]+self.survey.height
        good &= (z > .1) & (z < 10.4)
        xyz = xyz[good]
        if len(xyz) < 100:
            raise RuntimeError('Insufficient elevated lidar returns')
        pose = np.array(prior, float)
        widths = (.16,.075,.03,.014,.009,.009) if acquire else (.045,.016,.009,.009)
        for sigma in widths:
            rotated = rotate(xyz[:,:2], pose[2])
            world = np.column_stack((rotated+pose[:2], xyz[:,2]+self.survey.height))
            # NDT voxels are staggered by half a voxel along each normal.
            # Query both families and use the nearer valid plane at corners.
            a = (world-self.origin)/self.size
            ix, iy, iz = np.floor(a).astype(np.int32).T
            inside = (ix>=0)&(ix<160)&(iy>=0)&(iy<100)&(iz>=0)&(iz<22)
            x, y, h = ix[inside], iy[inside], iz[inside]
            q = world[inside]
            xn, yn = np.rint(a[inside,:2]).astype(np.int32).T
            hit_x = self.axis[xn,y,h] == 0
            hit_y = self.axis[x,yn,h] == 1
            dx = np.abs(q[:,0]-self.mean[xn,y,h,0])
            dy = np.abs(q[:,1]-self.mean[x,yn,h,1])
            use_x = hit_x & (~hit_y | (dx < dy))
            ok = (hit_x | hit_y) & (np.where(use_x, dx, dy) < 3*sigma)
            nx = use_x[ok]
            if min(nx.sum(), (~nx).sum()) < 25 or len(nx) < 100:
                raise RuntimeError('NDT geometry underconstrained')
            mu = self.mean[np.where(nx,xn[ok],x[ok]), np.where(nx,y[ok],yn[ok]),h[ok]]
            error = q[ok]-mu
            # Maximize the sum of Gaussian densities by iterated Gauss-Newton.
            # Vertical residual affects likelihood, not the planar Jacobian.
            tangent = 1./(self.size**2/12+.03**2)
            precision = np.column_stack((np.where(nx, sigma**-2, tangent),
                                         np.where(nx, tangent, sigma**-2)))
            d2 = (error[:,:2]**2*precision).sum(1)+error[:,2]**2*tangent
            weight = precision*np.exp(-.5*d2[:,None])
            rx, ry = rotated[inside][ok].T
            j = np.zeros((len(nx),2,3))
            j[:,0,0] = j[:,1,1] = 1.
            j[:,0,2], j[:,1,2] = -ry, rx
            j = j.reshape(-1,3)
            jt = j.T*weight.ravel()
            info = jt @ j
            if not np.isfinite(info).all() or np.linalg.cond(info) > 1e5:
                raise RuntimeError('NDT information degenerate')
            correction = np.linalg.solve(info, jt @ error[:,:2].ravel())
            pose -= correction
        self.inliers = len(nx)
        self.rmse = float(np.sqrt(np.mean(np.where(nx,error[:,0],error[:,1])**2)))
        self.covariance = np.linalg.inv(info)
        dx, dy, yaw = relative(prior, pose)
        if (not np.isfinite(pose).all() or self.rmse > .016 or
                hypot(dx,dy) > (.6 if acquire else .14) or abs(yaw) > (.08 if acquire else .025)):
            raise RuntimeError('NDT pose or residual outside acceptance gate')
        return tuple(pose)
