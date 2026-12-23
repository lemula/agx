"""Finite-horizon error MPC. Both QP modes share constraints and weights."""
import json
from pathlib import Path
import numpy as np
import osqp
from scipy import sparse
from model import DT, N, Q, QF, R, Vehicle, dynamics, linearize, output, output_jacobian


def read_route(name):
    data = json.loads((Path(__file__).resolve().parents[1]/'Routes'/f'{name}.json').read_text())
    if data['dt'] != DT:
        raise ValueError('incompatible sample time')
    return Vehicle(**data['car']), [(np.array(s['x']), np.array(s['u']), s['front'])
                                    for s in data['segments']]


def preview(segment, k, n=N):
    x, u, front = segment
    index = np.arange(k, k+n+1)
    states = x[np.minimum(index, len(u))]
    actions = np.zeros((n,2))
    count = max(0, min(n, len(u)-k))
    actions[:count] = u[k:k+count]
    return states, actions, front


def bounds(car, front):
    return (0 if front else -car.reverse, car.forward if front else 0)


class LinearMPC:
    def __init__(self, car, adaptive_lti=False, n=N, *, yaw_weight=1.):
        self.car = car
        self.lti = adaptive_lti
        self.n = n
        if not np.isfinite(yaw_weight) or yaw_weight <= 0.:
            raise ValueError('Invalid heading weight')
        self.q, self.qf = Q.copy(), QF.copy()
        self.q[2, 2] *= yaw_weight
        self.qf[2, 2] *= yaw_weight
        self.inputs = np.eye(2*n)
        self.gamma = np.tril(np.ones((n,n))).repeat(2, axis=1)*DT
        self.gamma[:,::2] = 0
        self.constraints = sparse.csc_matrix(np.vstack([self.inputs, self.gamma]))
        self.penalty = np.kron(np.eye(n), R)

    def solve(self, actual, segment, k):
        car, n = self.car, self.n
        x, u, front = preview(segment, k, n)
        lower, upper = bounds(car, front)
        # Condense the dynamics to 2N unknown input corrections.
        error = actual - x[0]
        error[2] = np.arctan2(np.sin(error[2]), np.cos(error[2]))
        sensitivity = np.zeros((4,2*n))
        h, g = self.penalty.copy(), np.zeros(2*n)
        if self.lti:
            a, b = linearize(actual,u[0],car)
            transform = output_jacobian(actual,front,car)
        for i in range(n):
            if not self.lti:
                a, b = linearize(x[i],u[i],car)
                transform = output_jacobian(x[i+1],front,car)
            error = a @ error
            sensitivity = a @ sensitivity
            sensitivity[:,2*i:2*i+2] += b
            weight = transform.T @ (self.qf if i == n-1 else self.q) @ transform
            weighted = sensitivity.T @ weight
            h += weighted @ sensitivity
            g += weighted @ error
        nominal_angle = actual[3] + self.gamma @ u.ravel()
        low = np.r_[([lower,-car.rate]-u).ravel(), car.minimum_gamma-nominal_angle]
        high = np.r_[([upper,car.rate]-u).ravel(), car.gamma-nominal_angle]
        qp = osqp.OSQP()
        qp.setup(P=sparse.triu(sparse.csc_matrix(h),format='csc'), q=g,
                 A=self.constraints, l=low, u=high, verbose=False,
                 eps_abs=1e-6, eps_rel=1e-6, max_iter=4000)
        result = qp.solve(raise_error=True)
        if result.info.status_val != 1 or not np.isfinite(result.x).all():
            raise RuntimeError(result.info.status)
        cmd = u[0] + result.x[:2]
        return np.clip(cmd, [lower,-car.rate], [upper,car.rate])


class NonlinearMPC:
    """Matching nonlinear baseline, built once. Real plant state is a parameter."""
    def __init__(self, car, n=N):
        import casadi as ca
        self.n = n
        opt = self.opt = ca.Opti()
        self.actual = opt.parameter(4)
        self.refs = opt.parameter(4,n+1)
        self.commands = opt.parameter(2,n)
        self.front = opt.parameter()
        self.u = opt.variable(2,n)
        state = self.actual
        cost = 0
        opt.subject_to(opt.bounded(-(1-self.front)*car.reverse,self.u[0,:],self.front*car.forward))
        opt.subject_to(opt.bounded(-car.rate,self.u[1,:],car.rate))
        for i in range(n):
            state = state + DT*ca.vertcat(*dynamics(state,self.u[:,i],car,ca))
            opt.subject_to(opt.bounded(car.minimum_gamma,state[3],car.gamma))
            target = ca.vertcat(*output(self.refs[:,i+1],self.front,car,ca))
            e = ca.vertcat(*output(state,self.front,car,ca))-target
            du = self.u[:,i]-self.commands[:,i]
            cost += ca.bilin(QF if i==n-1 else Q,e,e) + ca.bilin(R,du,du)
        opt.minimize(cost)
        opt.solver('ipopt',{'print_time':False},{'sb':'yes','print_level':0,'tol':1e-7})

    def solve(self, actual, segment, k):
        x, u, front = preview(segment,k,self.n)
        opt = self.opt
        opt.set_value(self.actual,actual)
        opt.set_value(self.refs,x.T)
        opt.set_value(self.commands,u.T)
        opt.set_value(self.front,float(front))
        opt.set_initial(self.u,u.T)
        return opt.solve().value(self.u)[:,0]
