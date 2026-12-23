"""Fit independent forward and reverse DL300 bilinear Koopman models from AGX episodes."""
import argparse
from pathlib import Path
import json
import time

import numpy as np
import torch
from torch import nn

from dataset import DT, NX, NU, NZ, STEPS, read_episodes, split_ids, windows


def normalize(training):
    mean = [a.mean(axis=(0,1),dtype=np.float64).astype('f') for a in training]
    scale = [np.maximum(a.std(axis=(0,1),dtype=np.float64),1e-5).astype('f') for a in training]
    return mean,scale


class LiftedModel(nn.Module):
    def __init__(self, mean, scale, width):
        super().__init__()
        self.encoder = nn.Sequential(nn.Linear(NX,width),nn.Tanh(),nn.Linear(width,width),
                                     nn.Tanh(),nn.Linear(width,NZ-NX))
        with torch.no_grad():
            last = self.encoder[-1]
            last.weight.mul_(.1)
            last.bias.zero_()
            last.weight[0].zero_()
            last.bias[0] = 1.
        self.A = nn.Parameter(torch.diag(torch.tensor([1.]*NX+[.999]+[.96]*(NZ-NX-1))))
        self.B = nn.Parameter(torch.zeros(NZ,NU))
        self.Ne = nn.Parameter(torch.zeros(NZ,NZ))
        self.Ng = nn.Parameter(torch.zeros(NZ,NZ))
        # Seed a discrete planar integrator with a constant observable for centering.
        mx,mu = mean
        sx,su = scale
        with torch.no_grad():
            for pos,vel in ((0,3),(1,4)):
                self.A[pos,vel] = float(DT*sx[vel]/sx[pos])
                self.A[pos,NX] = float(DT*mx[vel]/sx[pos])
            self.A[3,3] = .97
            self.A[4,4] = .85
            self.B[5,1] = float(DT*su[1]/sx[5])
            self.B[2,1] = float(-.5*DT*su[1]/sx[2])
            self.A[5,NX] = float(DT*mu[1]/sx[5])
            self.A[2,NX] = float(-.5*DT*mu[1]/sx[2])

    def lift(self,x):
        return torch.cat((x,self.encoder(x)),dim=-1)

    def step(self,z,u):
        return z@self.A.T + u@self.B.T + (z@self.Ne.T)*u[...,0:1] + (z@self.Ng.T)*u[...,1:2]

    def rollout(self,z,u,frozen=False):
        initial = z
        values = []
        if frozen:
            b = self.B.unsqueeze(0) + torch.stack((initial@self.Ne.T,initial@self.Ng.T),dim=-1)
        for step in u.unbind(dim=1):
            z = z@self.A.T + (b@step[...,None]).squeeze(-1) if frozen else self.step(z,step)
            values.append(z)
        return torch.stack(values,dim=1)

    def spectral(self,grid):
        eigenvalues = torch.linalg.eigvals(self.A+grid[:,0,None,None]*self.Ne+grid[:,1,None,None]*self.Ng)
        return (eigenvalues.abs()-1).relu().square().mean()

    def loss(self,x,u,grid,spectral_weight,frozen_weight):
        z = self.lift(x)
        one = (self.step(z[:,:-1],u)-z[:,1:]).square().mean()
        error = (self.rollout(z[:,0],u)-z[:,1:]).square()
        reg = sum(v.square().mean() for v in (self.A,self.B,*self.encoder.parameters()))
        bil = self.Ne.square().mean()+self.Ng.square().mean()
        # Additional physical-state weight prevents accurate latent channels masking poor physical prediction.
        loss = (one + error.mean() + 2*error[...,:NX].mean()
                + spectral_weight*self.spectral(grid) + 1e-5*reg + .001*bil)
        if frozen_weight:
            n = min(len(u[0]),60)
            fixed = self.rollout(z[:,0],u[:,:n],frozen=True)
            loss = loss + frozen_weight*(fixed[...,:NX]-x[:,1:n+1]).square().mean()
        return loss


def normalized(data,mean,scale):
    return tuple(torch.from_numpy((a-m)/s) for a,m,s in zip(data,mean,scale))


def grid_input(mean,scale):
    grid = np.array([(e,r) for e in (-1.,0.,1.) for r in (-.3,0.,.3)],dtype='f')
    return torch.from_numpy((grid-mean[1])/scale[1])


@torch.no_grad()
def validate(model,data,scale,grid):
    x,u = data
    scores = []
    for a,b in zip(x.split(192),u.split(192)):
        lifted = model.lift(a)
        pred = model.rollout(lifted[:,0],b)
        fixed = model.rollout(lifted[:,0],b[:,:60],frozen=True)
        error = (pred-lifted[:,1:]).square()
        fixed_error = (fixed[...,:NX]-a[:,1:61]).square()
        terminal = (error[:,59,:2]*torch.from_numpy(scale[0][:2]).square()).sum(-1)
        scores.append(torch.stack((error[...,:NX].mean((1,2)),error.mean((1,2)),
                                   fixed_error.mean((1,2)),terminal),dim=1))
    physical,lifted,fixed,terminal = torch.cat(scores).mean(0).tolist()
    return (physical+.10*lifted+.35*fixed+.12*terminal
            +10*model.spectral(grid).item())


def export_model(model,target,gear,mean,scale):
    layers = [layer for layer in model.encoder if isinstance(layer,nn.Linear)]
    array = {k:getattr(model,k).detach().numpy() for k in ('A','B','Ne','Ng')}
    for i,layer in enumerate(layers):
        array[f'W{i}'] = layer.weight.detach().numpy()
        array[f'b{i}'] = layer.bias.detach().numpy()
    temporary = target.with_suffix('.tmp.npz')
    np.savez_compressed(temporary,gear=gear,dt=DT,activation='tanh',layers=len(layers),
                        mu_x=mean[0],mu_u=mean[1],sigma_x=scale[0],sigma_u=scale[1],**array)
    temporary.replace(target)


def train(args):
    rng = np.random.default_rng(args.seed)
    torch.manual_seed(args.seed)
    torch.set_num_threads(args.threads)
    torch.set_num_interop_threads(1)
    episodes = read_episodes(args.data,args.gear)
    population = range(args.population) if args.population else episodes
    if not set(episodes)<=set(population):
        raise ValueError('Episode outside configured population')
    splits = [list(ids) for ids in split_ids(population,rng)]
    # Pilot episode IDs may already have been inspected. Keep them out of the final test set.
    for pilot in range(args.pilot_ids):
        if pilot in splits[0]:
            continue
        held = next(group for group in splits[1:] if pilot in group)
        swap = next(key for key in splits[0] if key>=args.pilot_ids)
        held.remove(pilot)
        held.append(swap)
        splits[0].remove(swap)
        splits[0].append(pilot)
    train_ids,val_ids,test_ids = [sorted(set(group)&episodes.keys()) for group in splits]
    train_set = windows(episodes,train_ids)
    mean,scale = normalize(train_set)
    x,u = normalized(train_set,mean,scale)
    val = normalized(windows(episodes,val_ids,stride=30),mean,scale)
    grid = grid_input(mean,scale)
    model = LiftedModel(mean,scale,args.width)
    opt = torch.optim.Adam(model.parameters(),lr=args.lr)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(opt,patience=4,factor=.5)
    args.output.mkdir(parents=True,exist_ok=True)
    name = 'forward' if args.gear==1 else 'reverse'
    target = args.output/f'{name}.npz'
    info = dict(gear=args.gear,seed=args.seed,train=train_ids,validation=val_ids,test=test_ids,
                windows=len(x),width=args.width,lr=args.lr,spectral_weight=args.spectral,
                batch_size=args.batch,batches_per_epoch=args.batches,
                frozen_weight=args.frozen,population=args.population,pilot_ids=args.pilot_ids,history=[])
    print(f'{name}: episodes {[len(s) for s in (train_ids,val_ids,test_ids)]}, train windows {len(x)}',flush=True)
    best,stale = float('inf'),0
    start = time.monotonic()
    for epoch in range(1,args.epochs+1):
        losses = []
        horizon = 20 if epoch<=4 else 60 if epoch<=10 else STEPS
        batches = torch.randperm(len(x))[:args.batches*args.batch].split(args.batch)
        for ix in batches:
            opt.zero_grad(set_to_none=True)
            loss = model.loss(x[ix,:horizon+1],u[ix,:horizon],grid,args.spectral,args.frozen)
            if not torch.isfinite(loss):
                raise FloatingPointError(f'Nonfinite training loss, {name}, epoch {epoch}')
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(),1.)
            opt.step()
            losses.append(loss.item())
        if epoch%5 and epoch!=args.epochs:
            continue
        score = validate(model,val,scale,grid)
        scheduler.step(score)
        elapsed = round(time.monotonic()-start,2)
        info['history'].append(dict(epoch=epoch,loss=float(np.mean(losses)),score=score,elapsed_s=elapsed))
        print(f'{name} epoch {epoch:3} loss={np.mean(losses):.5f} val={score:.5f} t={elapsed:.0f}s',flush=True)
        if score<best:
            best,stale = score,0
            export_model(model,target,args.gear,mean,scale)
            info['best_epoch']=epoch
            info['score']=score
        else:
            stale+=1
        (args.output/f'{name}_training.json').write_text(json.dumps(info,indent=2)+'\n')
        if stale>=12:
            break
    if not np.isfinite(best):
        raise RuntimeError('No finite validation checkpoint')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('data',type=Path,nargs='+')
    parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--gear',type=int,choices=(-1,1),required=True)
    parser.add_argument('--epochs',type=int,default=100)
    parser.add_argument('--batch',type=int,default=64)
    parser.add_argument('--batches',type=int,default=40)
    parser.add_argument('--width',type=int,default=64)
    parser.add_argument('--lr',type=float,default=.0007)
    parser.add_argument('--spectral',type=float,default=30.)
    parser.add_argument('--frozen',type=float,default=0.)
    parser.add_argument('--population',type=int,help='Assign split IDs before collecting all episodes')
    parser.add_argument('--pilot-ids',type=int,default=0,help='Keep the first N inspected episodes in training')
    parser.add_argument('--seed',type=int,default=38721)
    parser.add_argument('--threads',type=int,default=1)
    train(parser.parse_args())


if __name__=='__main__':
    main()
