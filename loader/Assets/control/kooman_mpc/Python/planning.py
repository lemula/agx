"""Front-axle RK4 planning, equations (2),(3),(15)-(21). Coordinates in Unity X,Z."""
from dataclasses import dataclass
import numpy as np
import casadi as ca

LF, LR = 1.5215, 1.6028
PAPER_LIMIT = np.deg2rad(35.)
DL300_LIMIT = np.deg2rad(25.)
# Approximate front-axle configurations read from Fig. 4. Order: X,Z,psi,vx,gamma.
START = np.array([-1.25, 0., 0., 0., 0.])
PILE = np.array([13.4, -7.6, -np.pi/4, 0., 0.])
TRUCK = np.array([5.5, 5.3, np.deg2rad(50.), 0., 0.])


def wrap(value, lib=np):
    return lib.arctan2(lib.sin(value),lib.cos(value)) if lib is np else ca.atan2(ca.sin(value),ca.cos(value))


def flow(x,u,lib=np):
    h,v,g=x[2],x[3],x[4]
    a,w=u[0],u[1]
    yaw=-(v*lib.sin(g)+LR*w)/(LF*lib.cos(g)+LR)
    values=(v*lib.cos(h),v*lib.sin(h),yaw,a,w)
    return np.array(values) if lib is np else ca.vertcat(*values)


def rk4(x,u,dt,lib=np):
    k1=flow(x,u,lib)
    k2=flow(x+dt*k1/2,u,lib)
    k3=flow(x+dt*k2/2,u,lib)
    k4=flow(x+dt*k3,u,lib)
    return x+dt*(k1+2*k2+2*k3+k4)/6


@dataclass(frozen=True)
class PlanOptions:
    dt: float = .2
    intervals: tuple = (65,52,52)
    max_speed: float = 2.5
    acceleration: tuple = (-1.3,1.3)
    max_rate: float = .30
    max_angle: float = DL300_LIMIT
    nominal_speed: float = 1.25
    switch_seed: tuple = (2.8,-5.6)
    pose_weights: tuple = (1200.,1200.,6000.,4000.)
    effort_weights: tuple = (1.,8.)
    running_weights: tuple = (1.,15.)
    smoothing: tuple = (1.,5.)
    low_speed: float = 1.
    epsilon: float = .15
    switch_weights: tuple = (18.,20.,2.)


@dataclass
class Leg:
    states: np.ndarray
    controls: np.ndarray
    target: np.ndarray
    gear: int


def sq(weights,errors):
    return sum(w*ca.sumsqr(e) for w,e in zip(weights,errors))


class Planner:
    def __init__(self,options=PlanOptions()):
        self.p=options
        x=ca.SX.sym('x',5)
        u=ca.SX.sym('u',2)
        self.step=ca.Function('step',[x,u],[rk4(x,u,options.dt,ca)])

    def _arc(self,opt,n,d,first,last):
        p=self.p
        x,u=opt.variable(5,n+1),opt.variable(2,n)
        opt.subject_to(x[:,1:]==self.step.map(n)(x[:,:-1],u))
        opt.subject_to(opt.bounded(0,d*x[3,:],p.max_speed))
        opt.subject_to(opt.bounded(-p.max_angle,x[4,:],p.max_angle))
        opt.subject_to(opt.bounded(p.acceleration[0],u[0,:],p.acceleration[1]))
        opt.subject_to(opt.bounded(-p.max_rate,u[1,:],p.max_rate))
        seed=np.linspace(first,last,n+1)
        seed[1:-1,3]=d*p.nominal_speed
        opt.set_initial(x,seed.T)
        return x,u

    def _pose(self,x,goal):
        return sq(self.p.pose_weights,(x[0,-1]-goal[0],x[1,-1]-goal[1],
                                      wrap(x[2,-1]-goal[2],ca),x[4,-1]-goal[4]))

    @staticmethod
    def _solve(opt,cost):
        opt.minimize(cost)
        opt.solver('ipopt',{'print_time':False,'expand':True},
                   {'print_level':0,'sb':'yes','tol':1e-7,'max_iter':600})
        return opt.solve()

    def approach(self,measured,goal=PILE):
        p=self.p
        opt=ca.Opti()
        x,u=self._arc(opt,p.intervals[0],1,measured,goal)
        opt.subject_to(x[:,0]==measured)
        opt.subject_to(x[3,-1]==goal[3])
        sol=self._solve(opt,self._pose(x,goal)+sq(p.effort_weights,(u[0,:],u[1,:])))
        return Leg(sol.value(x).T,sol.value(u).T,goal.copy(),1)

    def _running(self,x,u,d):
        p=self.p
        delta=u[:,1:]-u[:,:-1]
        return (sq(p.running_weights,(x[4,:-1],x[3,:-1]-d*p.nominal_speed))
                +sq(p.effort_weights,(u[0,:],u[1,:]))
                +sq(p.smoothing,(delta[0,:],delta[1,:]))
                +p.low_speed*ca.sum2(u[1,:]**2/(x[3,:-1]**2+p.epsilon**2)))

    def transfer(self,measured,goal=TRUCK):
        # At a physical gearbox handover the loader has stopped. Use its actual pose.
        p=self.p
        opt=ca.Opti()
        seed=np.r_[p.switch_seed,np.arctan2(goal[1]-p.switch_seed[1],goal[0]-p.switch_seed[0]),0.,0.]
        r,b=self._arc(opt,p.intervals[1],-1,measured,seed)
        f,u=self._arc(opt,p.intervals[2],1,seed,goal)
        opt.subject_to(r[:,0]==measured)
        opt.subject_to(f[:,0]==r[:,-1])
        opt.subject_to(r[3,-1]==0)
        opt.subject_to(f[3,-1]==goal[3])
        ps=r[:2,-1]
        heading=ca.atan2(goal[1]-ps[1],goal[0]-ps[0])
        progress=ca.dot(ps-measured[:2],-np.array([np.cos(measured[2]),np.sin(measured[2])]))
        wg,wh,wp=p.switch_weights
        switch=wg*r[4,-1]**2+wh*wrap(r[2,-1]-heading,ca)**2-wp*progress
        sol=self._solve(opt,self._running(r,b,-1)+self._running(f,u,1)+switch+self._pose(f,goal))
        xr=sol.value(r).T
        return Leg(xr,sol.value(b).T,xr[-1].copy(),-1),Leg(sol.value(f).T,sol.value(u).T,goal.copy(),1)
