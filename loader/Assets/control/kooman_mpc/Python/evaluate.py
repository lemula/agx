"""Compare learned and analytic prediction on held-out AGX episodes."""
import argparse
import json
from pathlib import Path

import numpy as np

from dataset import read_episodes, windows
from koopman import Predictor, analytic
from planning import PILE, TRUCK, wrap

METRICS = ('position_m','heading_deg','vx_m_s','vy_m_s','articulation_deg')


def rollout(model,x,u,fixed=False):
    z = np.stack([model.lift(row) for row in x])
    frozen = np.stack([model.frozen(row) for row in z]) if fixed else None
    y = []
    for step in u.transpose(1,0,2):
        if fixed:
            v = (step-model.mu)/model.su
            z = z@model.A.T + (frozen@v[...,None]).squeeze(-1)
        else:
            z = model.step(z,step)
        y.append(model.decode(z))
    return np.stack(y,axis=1)


def errors(pred,true):
    diff = pred-true
    angles = np.rad2deg(wrap(diff[..., [2,5]]))
    position = np.linalg.norm(diff[...,:2],axis=-1)
    return np.stack((position,angles[...,0],diff[...,3],diff[...,4],angles[...,1]),axis=-1)


def metrics(diff,steps):
    window = diff[:,:steps]
    return dict(zip(METRICS,np.sqrt(np.mean(window**2,axis=(0,1))).tolist()),
                terminal_position_m=float(np.sqrt(np.mean(window[:,-1,0]**2))))


def report(files,models):
    summary,examples = {},{}
    for gear,name in ((1,'forward'),(-1,'reverse')):
        info = json.loads((models/f'{name}_training.json').read_text())
        episodes = read_episodes(files,gear)
        test = info['test']
        splits = [info[key] for key in ('train','validation','test')]
        ids = [i for group in splits for i in group]
        if len(ids)!=len(set(ids)) or not set(ids)<=episodes.keys():
            raise ValueError('Episode split overlaps or contains missing records')
        x,u = windows(episodes,test)
        fitted = Predictor.load(models/f'{name}.npz',gear)
        estimates = {
            'deep_bilinear':rollout(fitted,x[:,0],u),
            'deep_frozen':rollout(fitted,x[:,0],u,fixed=True),
            'analytic_bilinear':rollout(analytic(gear),x[:,0],u)
        }
        spectral = max(np.max(abs(np.linalg.eigvals(fitted.A + a*fitted.Ne + b*fitted.Ng)))
                       for a,b in ((np.array([e,r])-fitted.mu)/fitted.su
                                   for e in np.linspace(-1,1,9) for r in np.linspace(-.30,.30,9)))
        summary[name] = dict(
            episodes=len(ids), split=list(map(len,splits)), test_windows=len(x),
            transitions=sum(len(episodes[i][1]) for i in ids),
            max_spectral_radius_grid=float(spectral), best_epoch=info['best_epoch'],
            horizons={seconds:{key:metrics(errors(pred,x[:,1:]),steps) for key,pred in estimates.items()}
                      for seconds,steps in (('1s',20),('3s',60),('5s',100))}
        )
        error = errors(estimates['deep_bilinear'][:,:60],x[:,1:61])
        rms = np.sqrt(np.mean(error[...,0]**2,axis=1))
        k = int(np.argsort(rms)[len(rms)//2])
        examples[name] = dict(measured=x[k,:61].tolist(),
                              **{key:np.vstack((x[k,0],pred[k,:60])).tolist()
                                 for key,pred in estimates.items()})
    return summary,examples


def cycle_metrics(trace):
    rows = [json.loads(line) for line in trace.read_text().splitlines()]
    stages=[]
    for phase in (1,2,3):
        part = [row for row in rows if row['command']['phase']==phase]
        if not part:
            break
        plan = np.asarray(part[0]['command']['path']).reshape(-1,2)
        x = np.asarray([row['state'] for row in part])
        # Distance to geometric segments, independent of the optimizer's time parameter.
        d = np.diff(plan,axis=0)
        offset = x[:,None,:2]-plan[None,:-1,:]
        projection = (offset*d).sum(-1)/np.maximum((d*d).sum(-1),1e-12)
        residual = offset-np.clip(projection,0,1)[...,None]*d
        distance = np.linalg.norm(residual,axis=2).min(axis=1)
        # The stopped measurement triggering the next phase is also the end of this phase.
        handover = next((row for row in rows if row['command']['phase']==phase+1),part[-1])
        end = np.asarray(handover['state'])
        stage = dict(phase=phase,elapsed_s=handover['t']-part[0]['t'],samples=len(part),
                     rms_path_m=float(np.sqrt(np.mean(distance**2))),
                     endpoint_m=float(np.linalg.norm(end[:2]-plan[-1])),
                     speed_m_s=float(end[3]),articulation_deg=float(np.rad2deg(end[5])))
        if phase in (1,3):
            goal = PILE if phase==1 else TRUCK
            stage['target_distance_m']=float(np.linalg.norm(end[:2]-np.asarray(goal[:2])))
            stage['target_heading_error_deg']=float(np.rad2deg(wrap(end[2]-goal[2])))
        stages.append(stage)
    return dict(complete=bool(rows[-1]['command']['done']),stages=stages)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('data',type=Path,nargs='+')
    parser.add_argument('--models',type=Path,required=True)
    parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--trace',type=Path)
    args = parser.parse_args()
    summary,examples = report(args.data,args.models)
    if args.trace:
        summary['unity_deep'] = cycle_metrics(args.trace)
    args.output.mkdir(parents=True,exist_ok=True)
    (args.output/'metrics.json').write_text(json.dumps(summary,indent=2)+'\n')
    (args.output/'prediction_examples.json').write_text(json.dumps(examples)+'\n')
    for name in ('forward','reverse'):
        print(name,summary[name]['horizons']['3s'])
    if args.trace:
        print(summary['unity_deep'])


if __name__=='__main__':
    main()
