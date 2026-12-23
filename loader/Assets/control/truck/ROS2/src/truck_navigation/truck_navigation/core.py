"""Geometry and control independent of ROS. SI units, rear axle, x-forward/y-left."""
from dataclasses import dataclass, field
import math
import time

import numpy as np
from scipy.optimize import minimize

L = 0.5082
MAX_STEER = math.radians(25)
MAX_RATE = 0.6
FRONT, REAR, HALF_WIDTH = 0.76, 0.40, 0.35
MARGIN = 0.10


def wrap(angle):
    return (np.asarray(angle) + math.pi) % (2 * math.pi) - math.pi


def footprint(pose):
    x, y, yaw = pose[:3]
    local = np.array([[FRONT, HALF_WIDTH], [FRONT, -HALF_WIDTH],
                      [-REAR, -HALF_WIDTH], [-REAR, HALF_WIDTH]])
    c, s = math.cos(yaw), math.sin(yaw)
    return local @ np.array([[c, s], [-s, c]]) + [x, y]


def clearance(poses, obstacles, bounds):
    """Conservative SAT separation lower bound for the full rectangular vehicle."""
    poses = np.atleast_2d(poses)
    c, s = np.cos(poses[:, 2]), np.sin(poses[:, 2])
    cx, cy = poses[:, 0] + 0.18 * c, poses[:, 1] + 0.18 * s
    ex, ey = 0.58 * abs(c) + HALF_WIDTH * abs(s), 0.58 * abs(s) + HALF_WIDTH * abs(c)
    xmin, ymin, xmax, ymax = bounds
    result = np.minimum.reduce([cx - ex - xmin, xmax - cx - ex,
                                cy - ey - ymin, ymax - cy - ey])
    if len(obstacles):
        boxes = np.asarray(obstacles, dtype=float).reshape(-1, 4)
        ox, oy = (boxes[:, 0] + boxes[:, 2]) * .5, (boxes[:, 1] + boxes[:, 3]) * .5
        hx, hy = (boxes[:, 2] - boxes[:, 0]) * .5, (boxes[:, 3] - boxes[:, 1]) * .5
        dx, dy = ox[None, :] - cx[:, None], oy[None, :] - cy[:, None]
        c, s = c[:, None], s[:, None]
        gaps = np.maximum.reduce([
            abs(dx) - hx - ex[:, None], abs(dy) - hy - ey[:, None],
            abs(dx * c + dy * s) - .58 - hx * abs(c) - hy * abs(s),
            abs(-dx * s + dy * c) - HALF_WIDTH - hx * abs(s) - hy * abs(c)])
        result = np.minimum(result, gaps.min(axis=1))
    return result


def dense_path(points, spacing=.025):
    result = []
    for a, b in zip(points[:-1], points[1:]):
        sweep = np.linalg.norm(b[:2] - a[:2]) + .85 * abs(float(wrap(b[2] - a[2])))
        count = max(1, math.ceil(sweep / spacing))
        for t in np.arange(count) / count:
            result.append([*(a[:2] + t * (b[:2] - a[:2])), a[2] + t * float(wrap(b[2] - a[2]))])
    result.append(points[-1, :3])
    return np.asarray(result)


@dataclass
class Segment:
    points: np.ndarray
    direction: int
    arc: np.ndarray = field(init=False)
    progress: float = 0.0

    def __post_init__(self):
        self.points = np.asarray(self.points, dtype=float)
        distances = np.linalg.norm(np.diff(self.points[:, :2], axis=0), axis=1)
        self.arc = np.r_[0., np.cumsum(distances)]

    def sample(self, arcs):
        arcs = np.clip(np.atleast_1d(arcs), 0, self.arc[-1])
        yaw = np.unwrap(self.points[:, 2])
        return np.column_stack([np.interp(arcs, self.arc, self.points[:, 0]),
                                np.interp(arcs, self.arc, self.points[:, 1]),
                                np.interp(arcs, self.arc, yaw)])

    def project(self, pose, advance=True):
        start = max(0, int(np.searchsorted(self.arc, self.progress)) - 3)
        end = min(len(self.points) - 1, start + 60)
        a, b = self.points[start:end, :2], self.points[start + 1:end + 1, :2]
        ab = b - a
        fraction = np.clip(np.sum((pose[:2] - a) * ab, axis=1) /
                           np.maximum(1e-12, np.sum(ab * ab, axis=1)), 0, 1)
        projections = a + fraction[:, None] * ab
        distances = np.linalg.norm(projections - pose[:2], axis=1)
        index = int(np.argmin(distances))
        arc = self.arc[start + index] + fraction[index] * np.linalg.norm(ab[index])
        if advance:
            self.progress = max(self.progress, float(arc))
        return float(arc), float(distances[index])


def split_path(points):
    points = np.asarray(points, dtype=float)
    keep = np.r_[True, np.linalg.norm(np.diff(points[:, :2], axis=0), axis=1) > 1e-6]
    points = points[keep]
    if len(points) < 2:
        raise ValueError('planner returned no motion')
    travel = np.diff(points[:, :2], axis=0)
    heading = np.column_stack([np.cos(points[:-1, 2]), np.sin(points[:-1, 2])])
    direction = np.where(np.sum(travel * heading, axis=1) >= 0, 1, -1)
    changes = np.r_[0, np.flatnonzero(np.diff(direction)) + 1, len(points) - 1]
    return [Segment(points[a:b + 1], int(direction[a])) for a, b in zip(changes[:-1], changes[1:]) if b > a]


def straight_dock(start, goal):
    delta = np.asarray(goal[:2]) - start[:2]
    side = -math.sin(goal[2]) * delta[0] + math.cos(goal[2]) * delta[1]
    yaw_error = abs(float(wrap(start[2] - goal[2])))
    if abs(side) > .05 or yaw_error > math.radians(3):
        raise ValueError('reverse docking requires an aligned approach pose')
    length = np.linalg.norm(delta)
    count = max(2, math.ceil(length / .025) + 1)
    points = np.column_stack([np.linspace(start[0], goal[0], count),
                              np.linspace(start[1], goal[1], count), np.full(count, goal[2])])
    if np.dot(delta, [math.cos(goal[2]), math.sin(goal[2])]) >= 0:
        raise ValueError('docking goal must be behind the vehicle')
    return Segment(points, -1)


def pure_pursuit(pose, target):
    dx, dy = target[0] - pose[0], target[1] - pose[1]
    y_body = -math.sin(pose[2]) * dx + math.cos(pose[2]) * dy
    curvature = 2 * y_body / max(1e-9, dx * dx + dy * dy)
    return float(np.clip(math.atan(L * curvature), -MAX_STEER, MAX_STEER))


def step(state, acceleration, steering_rate, dt):
    x, y, yaw, v, steer = state
    vm = v + acceleration * dt * .5
    dm = np.clip(steer + steering_rate * dt * .5, -MAX_STEER, MAX_STEER)
    rate = vm * math.tan(dm) / L
    return np.array([x + vm * math.cos(yaw + rate * dt * .5) * dt,
                     y + vm * math.sin(yaw + rate * dt * .5) * dt,
                     yaw + rate * dt, v + acceleration * dt,
                     np.clip(steer + steering_rate * dt, -MAX_STEER, MAX_STEER)])


class OptimizationTimeout(Exception):
    pass


def rollout_controls(state, controls, dt):
    """Vectorized midpoint bicycle integration; constraint checks reject excessive steering."""
    controls = np.asarray(controls).reshape(-1, 2)
    velocity = state[3] + dt * np.cumsum(controls[:, 0])
    steering = state[4] + dt * np.cumsum(controls[:, 1])
    mid_v = .5 * (np.r_[state[3], velocity[:-1]] + velocity)
    mid_d = .5 * (np.r_[state[4], steering[:-1]] + steering)
    increments = dt * mid_v * np.tan(np.clip(mid_d, -MAX_STEER, MAX_STEER)) / L
    mid_yaw = state[2] + np.cumsum(increments) - .5 * increments
    x = state[0] + dt * np.cumsum(mid_v * np.cos(mid_yaw))
    y = state[1] + dt * np.cumsum(mid_v * np.sin(mid_yaw))
    return np.vstack([state, np.column_stack([x, y, state[2] + np.cumsum(increments), velocity, steering])])


class LocalOptimizer:
    def __init__(self):
        self.warm = None
        self.last = None
        self.last_time = -math.inf
        self.elapsed = 0.
        self.reason = ''

    def solve(self, state, segment, obstacles, bounds, now, vmax):
        begin = time.perf_counter()
        count, dt = 20, .15
        arc, _ = segment.project(state)
        reference = segment.sample(arc + np.arange(1, count + 1) * dt * vmax)
        remaining = segment.arc[-1] - arc
        target_speed = np.minimum(vmax, np.sqrt(np.maximum(0., 1.0 * (remaining - np.arange(1, count + 1) * dt * vmax))))
        target_speed *= segment.direction
        if self.warm is None:
            guess = np.zeros((count, 2))
            guess[:, 0] = np.clip((target_speed - state[3]) / 3, -.25, .25)
            for i in range(count):
                target = reference[min(count - 1, i + 5)]
                guess[i, 1] = np.clip((pure_pursuit(state, target) - state[4]) / 2, -.6, .6)
        else:
            guess = np.vstack([self.warm[1:], self.warm[-1]])
        cached_u, cached_path = None, None

        def rollout(vector):
            nonlocal cached_u, cached_path
            if time.perf_counter() - begin > .14:
                raise OptimizationTimeout()
            if cached_u is not None and np.array_equal(vector, cached_u):
                return cached_path
            cached_u, cached_path = vector.copy(), rollout_controls(state, vector, dt)
            return cached_path

        def cost(vector):
            path = rollout(vector)[1:]
            controls = vector.reshape(-1, 2)
            return float(75 * np.sum((path[:, :2] - reference[:, :2]) ** 2) +
                         8 * np.sum(wrap(path[:, 2] - reference[:, 2]) ** 2) +
                         5 * np.sum((path[:, 3] - target_speed) ** 2) +
                         .2 * np.sum(controls ** 2) + .3 * np.sum(np.diff(controls, axis=0) ** 2))

        def constraints(vector):
            path = rollout(vector)[1:]
            return np.r_[segment.direction * path[:, 3], vmax - segment.direction * path[:, 3],
                         MAX_STEER - abs(path[:, 4]), clearance(path, obstacles, bounds) - MARGIN]
        try:
            result = minimize(cost, guess.ravel(), method='SLSQP',
                              bounds=[(-.5, .25) if segment.direction > 0 else (-.25, .5), (-MAX_RATE, MAX_RATE)] * count,
                              constraints={'type': 'ineq', 'fun': constraints},
                              options={'maxiter': 8, 'ftol': .002})
            path = rollout(result.x)
            safe = np.min(constraints(result.x)) >= -.002
            if safe:
                checked = dense_path(path[:, :3])
                safe = np.min(clearance(checked, obstacles, bounds)) >= MARGIN - .002
            if safe:
                self.warm, self.last, self.last_time = result.x.reshape(-1, 2), path, now
                self.reason = 'valid' if result.success else 'feasible_iteration_limit'
            else:
                self.reason = 'infeasible'
        except OptimizationTimeout:
            self.reason = 'deadline'
        self.elapsed = time.perf_counter() - begin
        if self.last is not None and now - self.last_time <= .6:
            if np.min(clearance(dense_path(self.last[:, :3]), obstacles, bounds)) >= MARGIN - .002:
                return self.last
        return None


class Follower:
    def __init__(self, segment, terminal=True):
        self.segment = segment
        self.terminal = terminal
        self.stopped_for = 0.
        self.local = LocalOptimizer()
        self.last_optimize = -math.inf
        self.reference = None
        self.error = 0.
        self.status = 'tracking'

    def update(self, state, now, dt, obstacles, bounds, vmax):
        segment = self.segment
        arc, self.error = segment.project(state)
        remaining = max(0., segment.arc[-1] - arc)
        distance = np.linalg.norm(state[:2] - segment.points[-1, :2])
        yaw_error = abs(float(wrap(state[2] - segment.points[-1, 2])))
        docked = distance <= (.04 if self.terminal else .05) and yaw_error <= math.radians(3 if self.terminal else 15)
        if docked:
            self.stopped_for = self.stopped_for + dt if abs(state[3]) < .02 else 0.
            self.status = 'arrived' if self.stopped_for >= .3 else 'stopping'
            return 0., 0., self.status
        if remaining < .005:
            self.status = 'terminal_alignment_failed'
            return 0., 0., self.status
        if now - self.last_optimize >= .19:
            self.reference = self.local.solve(state, segment, obstacles, bounds, now, vmax)
            self.last_optimize = now
        if self.reference is None or now - self.local.last_time > .6:
            self.status = 'local_plan_invalid'
            return 0., 0., self.status
        lookahead = np.clip(.35 + .6 * abs(state[3]), .35, .75) if segment.direction > 0 else np.clip(.2 + .4 * abs(state[3]), .2, .4)
        # Use the optimized geometry where it has sufficient length; global arc is retained for progress.
        local_segment = Segment(self.reference[:, :3], segment.direction)
        if remaining > 1.3 and local_segment.arc[-1] >= lookahead * .8:
            local_arc, _ = local_segment.project(state, advance=False)
            target = local_segment.sample(local_arc + lookahead)[0]
        else:
            target = segment.sample(arc + lookahead)[0]
            beyond = max(0., arc + lookahead - segment.arc[-1])
            target[:2] += beyond * segment.direction * np.array([math.cos(target[2]), math.sin(target[2])])
        steering = pure_pursuit(state, target)
        speed = min(vmax, math.sqrt(max(0., remaining)))
        speed = min(speed, math.sqrt(.15 / max(.05, abs(math.tan(steering) / L))))
        if segment.direction < 0 and remaining < .4:
            speed = min(speed, .05)
        speed = min(speed, max(.025, abs(self.reference[min(4, len(self.reference)-1), 3])))
        speed *= segment.direction
        speed = float(np.clip(speed, state[3] - (.5 if segment.direction > 0 else .25) * dt,
                              state[3] + (.25 if segment.direction > 0 else .5) * dt))
        # Recheck the actual PP command through stopping distance, independent of optimizer success.
        trial = state.copy()
        predicted = [trial.copy()]
        for i in range(40):
            desired = steering if i < 10 else trial[4]
            acceleration = np.clip((speed - trial[3]) / .05, -.5, .25) if i < 10 else -math.copysign(.5, trial[3])
            if i >= 10 and abs(trial[3]) < .025:
                acceleration = -trial[3] / .05
            trial = step(trial, acceleration, np.clip((desired - trial[4]) / .05, -.6, .6), .05)
            predicted.append(trial.copy())
        if np.min(clearance(np.asarray(predicted), obstacles, bounds)) < MARGIN - .002:
            self.status = 'collision_prediction'
            return 0., 0., self.status
        self.status = 'tracking'
        return speed, steering, self.status


class ResourceManager:
    """Atomic resource sets; ownership never expires while a vehicle may occupy the area."""
    def __init__(self):
        self.owners = {}
        self.queue = []

    def acquire(self, owner, resources):
        if owner not in self.queue:
            self.queue.append(owner)
        if any(self.owners.get(r, owner) != owner for r in resources):
            return False
        if self.queue[0] != owner and not all(self.owners.get(r) == owner for r in resources):
            return False
        for resource in resources:
            self.owners[resource] = owner
        self.queue.remove(owner)
        return True

    def release(self, owner):
        self.owners = {r: o for r, o in self.owners.items() if o != owner}
        if owner in self.queue:
            self.queue.remove(owner)

    def release_resources(self, owner, resources):
        for resource in resources:
            if self.owners.get(resource) == owner:
                del self.owners[resource]
