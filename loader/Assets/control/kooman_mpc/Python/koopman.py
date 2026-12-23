"""Deep bilinear Koopman checkpoint loading, NumPy inference and loss evaluation."""
from pathlib import Path
import numpy as np
from planning import LF, LR

DT, NX, NZ, NU = .05, 6, 38, 2


def array(x, shape):
    a=np.asarray(x,dtype=float)
    if a.shape!=shape or not np.isfinite(a).all():
        raise ValueError(f'Expected finite array {shape}, got {a.shape}')
    return a


class Encoder:
    """Dense hidden layers and linear output. Topology is read from the checkpoint."""
    def __init__(self, weights, activation):
        self.activation={'tanh':np.tanh, 'relu':lambda x:np.maximum(x,0),
                         'silu':lambda x:x/(1+np.exp(-np.clip(x,-700,700)))}[activation]
        self.layers=[]
        width=NX
        for w,b in weights:
            out=len(b)
            if not out:
                raise ValueError('Empty encoder layer')
            self.layers.append((array(w,(out,width)),array(b,(out,))))
            width=out
        if len(self.layers)<2 or width!=NZ-NX:
            raise ValueError('Encoder requires hidden layers and 32 outputs')

    def __call__(self,x):
        for w,b in self.layers[:-1]:
            x=self.activation(w@x+b)
        w,b=self.layers[-1]
        return w@x+b


class Predictor:
    def __init__(self, encoder, A, B, Ne, Ng, mu_x, sigma_x, mu_u, sigma_u):
        self.encoder=encoder
        self.A=array(A,(NZ,NZ))
        self.B=array(B,(NZ,NU))
        self.Ne=array(Ne,(NZ,NZ))
        self.Ng=array(Ng,(NZ,NZ))
        self.mx,self.sx=array(mu_x,(NX,)),array(sigma_x,(NX,))
        self.mu,self.su=array(mu_u,(NU,)),array(sigma_u,(NU,))
        if np.any(self.sx<=0) or np.any(self.su<=0):
            raise ValueError('Non-positive normalization scale')

    @classmethod
    def load(cls, path, gear):
        with np.load(Path(path),allow_pickle=False) as f:
            if float(f['gear'])!=gear or not np.isclose(float(f['dt']),DT):
                raise ValueError('Checkpoint gear or timestep mismatch')
            layers=[(f[f'W{i}'],f[f'b{i}']) for i in range(int(f['layers']))]
            enc=Encoder(layers,str(f['activation'].item()))
            return cls(enc,*(f[k] for k in ('A','B','Ne','Ng','mu_x','sigma_x','mu_u','sigma_u')))

    def lift(self,x):
        t=(array(x,(NX,))-self.mx)/self.sx
        return np.r_[t,array(self.encoder(t),(NZ-NX,))]

    def decode(self,z):
        return self.mx+self.sx*z[..., :NX]

    def frozen(self,z):
        return self.B+np.column_stack((self.Ne@z,self.Ng@z))

    def step(self,z,u):
        v=(u-self.mu)/self.su
        return z@self.A.T+v@self.B.T+v[...,0:1]*(z@self.Ne.T)+v[...,1:2]*(z@self.Ng.T)

    def rollout(self,x,commands,freeze=False):
        z=self.lift(x)
        b=self.frozen(z)
        result=[]
        for u in commands:
            z=self.A@z+b@((u-self.mu)/self.su) if freeze else self.step(z,u)
            result.append(z)
        return np.asarray(result)

    def loss(self,states,commands,grid,weights):
        # Eq. (13). No optimizer, parameter updates or stored trajectories.
        return float(array(weights,(5,))@self.loss_terms(states,commands,grid))

    def loss_terms(self,states,commands,grid):
        """Evaluate (8)-(13) on supplied local states, without updating any parameters."""
        if not isinstance(self.encoder,Encoder):
            raise ValueError('Loss terms require a neural encoder')
        if len(states)!=len(commands)+1 or not len(commands) or not len(grid):
            raise ValueError('Invalid sequence or grid length')
        z=np.stack([self.lift(x) for x in states])
        one=np.stack([self.step(v,u) for v,u in zip(z,commands)])
        multi=self.rollout(states[0],commands)
        penalties=[]
        for u in grid:
            e,g=(u-self.mu)/self.su
            eig=np.linalg.eigvals(self.A+e*self.Ne+g*self.Ng)
            penalties.append(np.maximum(np.abs(eig)-1,0)**2)
        tensors=[self.A,self.B]+[p for layer in self.encoder.layers for p in layer]
        return np.array([np.mean((one-z[1:])**2),np.mean((multi-z[1:])**2),
                         np.mean(penalties),sum(np.mean(p*p) for p in tensors),
                         np.mean(self.Ne**2)+np.mean(self.Ng**2)])


def analytic(gear):
    """Explicit, untrained engineering proxy for hookup tests only.

    Local small-angle moments q=v*gamma and r=v*psi, with first-order speed
    response and v²*gamma closed by nominal signed speed times q. Pad unused
    coordinates so inference and QP dimensions match the neural interface.
    """
    gain,drag,nominal=gear*6.,1.,gear*1.55
    L=LF+LR
    def features(x):
        return np.r_[x[3]*x[5],x[3]*x[2],np.zeros(30)]
    a=np.zeros((NZ,NZ))
    b=np.zeros((NZ,NU))
    e,g=np.zeros_like(a),np.zeros_like(a)
    a[0,3]=a[1,4]=a[1,7]=1.
    a[2,6]=-1/L
    b[2,1]=-LR/L
    a[3,3]=-drag
    b[3,0]=gain
    a[4,4]=-4.
    b[5,1]=1.
    a[6,6]=a[7,7]=-drag
    e[6,5]=e[7,2]=gain
    g[6,3]=1.
    g[7,3]=-LR/L
    a[7,6]=-nominal/L
    return Predictor(features,np.eye(NZ)+DT*a,DT*b,DT*e,DT*g,
                     np.zeros(NX),np.ones(NX),np.zeros(NU),np.ones(NU))


def models(mode, folder):
    if mode=='Analytic':
        return {d:analytic(d) for d in (1,-1)}
    if mode!='Deep':
        raise ValueError('Select Deep or Analytic')
    return {d:Predictor.load(Path(folder)/name,d)
            for d,name in ((1,'forward.npz'),(-1,'reverse.npz'))}
