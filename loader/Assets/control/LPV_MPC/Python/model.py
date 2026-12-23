"""Planar articulated loader. All controls use signed rear speed and hinge rate."""
from dataclasses import dataclass
import numpy as np

DT = 0.2
N = 10
Q = 8 * np.diag([4., 4., 3., 2.])
R = np.diag([.1, .5])
QF = 10 * Q


@dataclass(frozen=True)
class Vehicle:
    lf: float = .36871096
    lr: float = .3699187
    reverse: float = .18
    forward: float = .32
    rate: float = .25
    gamma: float = .40
    minimum_gamma: float = -.33


def dynamics(x, u, car, math=np):
    """Continuous no-slip model, rear axle state [x,y,theta,gamma]."""
    v, w = u[0], u[1]
    theta, g = x[2], x[3]
    yaw = (v * math.sin(g) - car.lf * w) / (car.lf + car.lr * math.cos(g))
    return v * math.cos(theta), v * math.sin(theta), yaw, w


def output(x, front, car, math=np):
    theta, g = x[2], x[3]
    dx = car.lr * math.cos(theta) + car.lf * math.cos(theta + g)
    dy = car.lr * math.sin(theta) + car.lf * math.sin(theta + g)
    return x[0] + front * dx, x[1] + front * dy, theta, g


def linearize(x, u, car):
    theta, g = x[2:]
    v, w = u
    s, c = np.sin(g), np.cos(g)
    d = car.lf + car.lr * c
    a = np.eye(4)
    b = np.zeros((4, 2))
    a[0, 2] = -DT * v * np.sin(theta)
    a[1, 2] = DT * v * np.cos(theta)
    a[2, 3] = DT * (v * c * d + (v*s - car.lf*w) * car.lr*s) / d**2
    b[:, 0] = DT * np.array([np.cos(theta), np.sin(theta), s/d, 0])
    b[:, 1] = DT * np.array([0, 0, -car.lf/d, 1])
    return a, b


def output_jacobian(x, front, car):
    # Output-coordinate transform. Propagating rear errors avoids a discontinuity
    # at zero velocity while applying the cost to the leading axle.
    t = np.eye(4)
    if front:
        theta, g = x[2:]
        t[:2, 3] = car.lf * np.array([-np.sin(theta+g), np.cos(theta+g)])
        t[:2, 2] = t[:2, 3] + car.lr * np.array([-np.sin(theta), np.cos(theta)])
    return t


def advance(x, u, car, dt=DT):
    return x + dt * np.array(dynamics(x, u, car))
