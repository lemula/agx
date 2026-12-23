"""Arc-length tracking, frozen bilinear QP, measured-state phase transitions."""
from dataclasses import dataclass
import numpy as np
import osqp
from scipy import sparse
from planning import Planner, PILE, TRUCK, wrap, DL300_LIMIT, LF, LR
from koopman import NX

N=60
LOW=np.array([-.5,-.30])
HIGH=np.array([.8,.30])
TRACK=[0,1,2,5]


@dataclass(frozen=True)
class Stage:
    gear: int
    spacing: float
    q_gamma: float
    terminal: tuple
    gamma_tol_deg: int
    q_pose: tuple = (80.,80.,120.)


# Table I. Remaining running and input weights were not given.
STAGES=(Stage(1,.25,1e3,(1,1,100,1,1,100),5),
        Stage(-1,.15,5e4,(100,1000,10000,1,1,50000),10,q_pose=(400.,400.,1600.)),
        Stage(1,.11,1e5,(100,100,1000,1,1,1000),10,q_pose=(1600.,1600.,2400.)))


def local(points,pose):
    """Transform X,Z,heading. Keep unwrapped heading along the short path."""
    q=np.array(points,dtype=float,copy=True)
    c,s=np.cos(pose[2]),np.sin(pose[2])
    q[:,:2]=(q[:,:2]-pose[:2])@np.array([[c,-s],[s,c]])
    q[:,2]=np.unwrap(q[:,2]-pose[2])
    q[:,2]+=wrap(q[0,2])-q[0,2]
    return q


class Reference:
    def __init__(self,leg,stage,window=1.5):
        if leg.gear!=stage.gear:
            raise ValueError('Gear mismatch')
        self.stage=stage
        self.window=window
        self.path=leg.states[:,[0,1,2,4]].copy()
        self.path[:,2]=np.unwrap(self.path[:,2])
        self.s=np.r_[0,np.cumsum(np.linalg.norm(np.diff(self.path[:,:2],axis=0),axis=1))]
        self.anchor=None
        self.goal=np.r_[leg.target[:3],0.,0.,leg.target[4]]

    def sample(self,state):
        step=self.stage.spacing
        if self.anchor is None:
            lo,hi=0,len(self.s)
        else:
            lo=self.anchor
            hi=np.searchsorted(self.s,self.s[lo]+self.window*N*step,side='right')
        self.anchor=lo+np.argmin(np.linalg.norm(self.path[lo:hi,:2]-state[:2],axis=1))
        ahead=np.minimum(self.s[-1],self.s[self.anchor]+step*np.arange(1,N+1))
        points=np.column_stack([np.interp(ahead,self.s,col) for col in self.path.T])
        return local(points,state),local(self.goal[None],state)[0]

    def near_stop(self,x):
        return np.linalg.norm(x[:2]-self.goal[:2])<=2. and abs(x[3])<=.5

    def at_goal_area(self,x):
        return self.near_stop(x) and abs(wrap(x[2]-self.goal[2]))<=np.deg2rad(15)

    def align_at_stop(self,x):
        if not self.near_stop(x):
            return False
        # At low speed articulation changes front-frame heading even with the brakes held.
        delta=wrap(self.goal[5]-x[5])
        heading=x[2]-LR*delta/(LF*np.cos(x[5])+LR)
        return self.at_goal_area(x) or abs(wrap(heading-self.goal[2]))<=np.deg2rad(15)

    def complete(self,x):
        return (self.at_goal_area(x)
                and abs(wrap(x[5]-self.goal[5]))<=np.deg2rad(self.stage.gamma_tol_deg))


class MPC:
    def __init__(self,model,stage,max_angle=DL300_LIMIT):
        self.model=model
        self.limit=max_angle
        self.w=np.tile((*stage.q_pose,stage.q_gamma),N)
        self.terminal=np.array(stage.terminal)
        self.r=np.tile([2600.,50.],N)
        self.rd=np.tile([500.,170.],N)
        self.scale=np.tile(model.su,N)
        self.offset=np.tile(model.mu,N)
        self.lo=(np.tile(LOW,N)-self.offset)/self.scale
        self.hi=(np.tile(HIGH,N)-self.offset)/self.scale
        self.diag=np.diag(self.scale)
        self.delta=self.diag.copy()
        self.delta[2:]-=self.diag[:-2]
        self.penalty=self.diag.T@(self.r[:,None]*self.diag)+self.delta.T@(self.rd[:,None]*self.delta)
        self.i,self.j=np.tril_indices(N)
        self.warm=None

    def prediction(self,state):
        """Physical predicted x = free + response @ normalized command sequence."""
        m=self.model
        x=state.copy()
        x[:3]=0.
        z=m.lift(x)
        b=m.frozen(z)
        free=np.empty((N,NX))
        impulse=np.empty((N,NX,2))
        for i in range(N):
            z=m.A@z
            free[i]=m.decode(z)
            impulse[i]=m.sx[:,None]*b[:NX]
            b=m.A@b
        response=np.zeros((N,NX,N,2))
        response[self.i,:,self.j,:]=impulse[self.i-self.j]
        return free,response.reshape(N,NX,2*N)

    def solve(self,state,refs,goal,previous):
        free,H=self.prediction(state)
        M=H[:,TRACK].reshape(-1,2*N)
        err=(free[:,TRACK]-refs).ravel()
        end=H[-1]
        # Eq. (29): the decision vector is normalized, all costs are physical.
        P=M.T@(self.w[:,None]*M)+end.T@(self.terminal[:,None]*end)+self.penalty
        q=M.T@(self.w*err)+end.T@(self.terminal*(free[-1]-goal))
        q+=self.scale*self.r*self.offset
        q+=self.delta[:2].T@(self.rd[:2]*(self.offset[:2]-previous))
        gamma=free[:,5]
        constraints=sparse.vstack((sparse.eye(2*N),sparse.csc_matrix(H[:,5])),format='csc')
        qp=osqp.OSQP()
        qp.setup(P=sparse.triu(sparse.csc_matrix(P),format='csc'),q=q,A=constraints,
                 l=np.r_[self.lo,-self.limit-gamma],u=np.r_[self.hi,self.limit-gamma],
                 eps_abs=1e-5,eps_rel=1e-5,max_iter=6000,verbose=False)
        if self.warm is not None:
            qp.warm_start(x=self.warm)
        result=qp.solve(raise_error=True)
        if result.info.status_val!=1 or not np.isfinite(result.x).all():
            raise RuntimeError(result.info.status)
        if np.max(abs(gamma+H[:,5]@result.x))>self.limit+1e-4:
            raise RuntimeError('Predicted articulation infeasible')
        self.warm=np.r_[result.x[2:],result.x[-2:]]
        return np.clip(self.model.mu+self.model.su*result.x[:2],LOW,HIGH)


class Cycle:
    """One initial plan, one coupled transfer, no replanning at the switchback."""
    def __init__(self,models,planner=None,pile=PILE,truck=TRUCK):
        self.planner=planner or Planner()
        self.models=models
        self.pile,self.truck=pile,truck
        self.index=-1
        self.previous=np.zeros(2)
        self.pending=False
        self.remaining=None

    def _enter(self,state):
        self.index+=1
        x=state[[0,1,2,3,5]].copy()
        # The stopped driveline can have a small residual velocity of the previous sign.
        if abs(x[3])<.075:
            x[3]=0.
        x[4]=np.clip(x[4],-self.planner.p.max_angle,self.planner.p.max_angle)
        if self.index==0:
            leg=self.planner.approach(x,self.pile)
        elif self.index==1:
            leg,self.remaining=self.planner.transfer(x,self.truck)
        else:
            leg=self.remaining
        stage=STAGES[self.index]
        self.path=Reference(leg,stage)
        self.mpc=MPC(self.models[stage.gear],stage,self.planner.p.max_angle)
        self.pending=False
        return leg.states[:,:2].ravel().tolist()

    def update(self,state):
        x=np.asarray(state,dtype=float)
        if x.shape!=(6,) or not np.isfinite(x).all():
            raise ValueError('Invalid DL300 state')
        path=[]
        if self.index<0:
            path=self._enter(x)
        # Confirm the vicinity again at standstill before committing a gear change.
        self.pending=self.path.complete(x) or (self.pending and abs(x[3])>=.075)
        if self.pending and self.index<2 and abs(x[3])<.075:
            path=self._enter(x)
        aligning=not self.pending and self.path.align_at_stop(x)
        if self.pending:
            command=np.array([LOW[0],0.])
        elif aligning:
            rate=np.clip(2.*wrap(self.path.goal[5]-x[5]),LOW[1],HIGH[1])
            command=np.array([LOW[0],rate])
        else:
            refs,goal=self.path.sample(x)
            command=self.mpc.solve(x,refs,goal,self.previous)
        self.previous=command
        return dict(phase=self.index+1,gear=self.path.stage.gear,effort=float(command[0]),
                    rate=float(command[1]),path=path,braking=bool(self.pending or aligning),
                    done=bool(self.pending and self.index==2 and abs(x[3])<.075))
