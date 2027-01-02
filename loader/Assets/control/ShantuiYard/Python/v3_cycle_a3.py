"""V3 E2 / A3. Independently train the same actor with a constant penetration goal.

Registered separately from the primary PPO versus zero-learning-rate experiment.
Only two actor parameter tensors differ at initialization. No online goal clamp,
oracle input, goal-dependent change to the scoring rule or reuse of U rollouts.
"""
import argparse
import math
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import torch

from v3_cycle_batch import ProcessExitError, assess
from v3_cycle_courses import GATES, SEEDS, CURRICULUM, acquire, draws
from v3_cycle_design import read_plan
from v3_cycle_objective import next_price, STAGES
from v3_cycle_ppo import HYPER, improve, prepare
from v3_cycle_recovery import duplicate_check, follow, quarantine
from v3_cycle_replay import load
from v3_cycle_reproduce import proof, same_state
from v3_cycle_run import CycleActor, digest, identity, write
from v3_cycle_torch import Value, export, load_actor
from v3_cycle_train import record_once
from v3_dataset import check
from shantui_yard.v3_cycle_actor import D_INITIAL, D_MAX, goal_value


LOCKED = ('goal_weight','goal_bias')
BIAS = np.float32(math.log(D_INITIAL/(D_MAX-D_INITIAL)))
TOL = 2.e-7
CODE = ('a3','a3_panel','torch','ppo','courses','design','batch','run','train','reproduce',
        'recovery','replay','audit','objective','testbench','contrast')


def fixed(arrays):
    check(arrays['goal_weight'].shape==(192,) and arrays['goal_weight'].dtype==np.float32 and
          arrays['goal_bias'].dtype==np.float32 and np.count_nonzero(arrays['goal_weight'])==0 and
          np.array_equal(arrays['goal_bias'],np.array([BIAS],dtype=np.float32)) and
          abs(float(goal_value(BIAS))-D_INITIAL)<TOL, 'Non-neutral goal')


def lock(policy):
    """Do not leak gradients of the fixed readout into global gradient clipping."""
    fixed({k:v.detach().numpy() for k,v in policy.named_parameters() if k in LOCKED})
    for k in LOCKED:
        getattr(policy,k).requires_grad_(False)
    return [p for p in policy.parameters() if p.requires_grad]


def initialize(original, dest, nominal, create=False):
    CycleActor(original,digest(nominal))
    with np.load(original,allow_pickle=False) as z:
        expected=dict(z)
    expected['goal_weight']=np.zeros_like(expected['goal_weight'])
    expected['goal_bias']=np.array([BIAS],dtype=np.float32)
    if create:
        with dest.open('xb') as out:
            np.savez_compressed(out,**expected)
    with np.load(dest,allow_pickle=False) as z:
        check(len(z.files)==len(expected) and set(z.files)==set(expected),'Replaced initialization')
        for k,v in expected.items():
            check(z[k].dtype==v.dtype and z[k].shape==v.shape and z[k].tobytes()==v.tobytes(),
                  'Mismatched initial tensor '+k)
        fixed(z)
    CycleActor(dest,digest(nominal))


def registration(book, nominal, create=False):
    primary=read_plan(book)
    original=load(book/'draws.json')
    out=book.parent/'neutral'
    if create:
        check(not (book.parent/'confirm').exists(), 'Register before exposure to any test result')
        out.mkdir(exist_ok=False)
    initialize(book/'start.npz',out/'start.npz',nominal,create)
    check(original['code']==identity() and original['nominal']==digest(nominal) and
          original['start']==primary['actor'] and original['seeds']==list(SEEDS) and
          D_INITIAL==1.16 and D_MAX==1.25 and original['steps']==list(map(list,CURRICULUM)),
          'Changed primary curriculum or software')
    check(original['gates']=={str(k):v for k,v in GATES.items()} and
          all(original['train'][str(s)][str(n)]==draws(n,s)for s in SEEDS for n in range(1,9)) and
          all(original['dev'][str(n)]==draws(n,SEEDS[0],True)for n in GATES),
          'Different training or development assignments')
    names=sorted(primary['groups']['unseen'])
    check(len(names)==24 and len({primary['cluster'][k]for k in names})==8, 'Unpaired allocation')
    rng=np.random.default_rng(603114)
    order=[[int(s),k] for k in rng.permutation(names).tolist() for s in rng.permutation(SEEDS)]
    value=dict(name='A3',primary=digest(book/'evaluation-plan.json'),draws=digest(book/'draws.json'),
               nominal=digest(nominal),initial=digest(out/'start.npz'),parent=primary['actor'],
               seeds=list(SEEDS),goal=D_INITIAL,bias=float(BIAS),tolerance=TOL,fixed=list(LOCKED),
               software={m:digest(Path(__file__).with_name('v3_cycle_'+m+'.py'))for m in CODE},
               hyper=HYPER,gates={str(k):v for k,v in GATES.items()},order=order,
               rationale='Use the original reset value as a constant throughout contact and release.',
               selection='All 8 updates required. Hold a seed on its first failed original development '
                         'gate. No extension, no substitution. Show incomplete coverage.',
               primary_outcome='Dual-value PPO with learned goal minus matched retrained A3, Qeff '
                               'in t/h over the 24 held-out assignments using a 155 s failure cost.',
               interpretation='Additional exploratory comparison. Pair only seeds meeting all gates. '
                              'Fewer than three eligible seeds means no full three-seed estimate.',
               resampling=dict(seed=4105,draws=10000,unit='cross training seed with 8 site/pose clusters'))
    if create:
        write(out/'plan.json',value)
    check(load(out/'plan.json')==value,'Registration mismatch')
    return out,original


def paths(root,s,n):
    check(s in SEEDS and 1<=n<=len(CURRICULUM),'Unassigned cell')
    track=root/str(s)
    prev=track/f'save{n-1:02}' if n>1 else None
    actor=prev/'actor.npz' if prev else root/'start.npz'
    return prev,actor,track/f'train{n:02}',track/f'dev{n:02}',track/f'save{n:02}'


def verify_protocol(folder,actor,nominal,n,s,development):
    p=load(folder/'protocol.json')
    check(p['scope']==STAGES[CURRICULUM[n-1][0]] and p['trials']==draws(n,s,development) and
          p['code']==identity() and p['nominal']==digest(nominal) and not p['teacher'] and
          p['role']==('dev' if development else 'train') and p['actor']==digest(actor) and
          p['max_ticks']==15500 and p['rate_hz']==20, 'Invalid assignment')


def audit_goals(rows):
    for k,r in rows.items():
        v=r['drive']['goal']
        if v:
            check(all(abs(v[x]-D_INITIAL)<TOL for x in ('low','high','first','last')),
                  'Variable goal at '+k)
        else:
            check(not r['course_pass'],'A successful trial requires an active contact goal')


def fit(root, original, nominal, folder, s, n, dest, jobs):
    """Reuse the original numerical training kernels and optimizer schedule unchanged."""
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    torch.manual_seed(s)
    prev,actor,_,_,_=paths(root,s,n)
    verify_protocol(folder,actor,nominal,n,s,False)
    stage,shaping=CURRICULUM[n-1]
    model=load_actor(actor,original['nominal'])
    parameters=lock(model)
    value=Value()
    policy_opt=torch.optim.Adam(parameters,lr=HYPER['lr'])
    critic_opt=torch.optim.Adam(value.parameters(),lr=HYPER['critic_lr'])
    parent=None
    price=original['price']
    if prev:
        parent=digest(prev/'update.json')
        record=load(prev/'update.json')
        check(record['plan']==digest(root/'plan.json') and record['number']==n-1 and
              record['seed']==s and record['actor']==digest(actor) and
              record['optimizer']==digest(prev/'optimizer.pt'), 'Invalid A3 parent')
        state=torch.load(prev/'optimizer.pt',map_location='cpu',weights_only=True)
        policy_opt.load_state_dict(state['actor_opt'])
        critic_opt.load_state_dict(state['value_opt'])
        value.load_state_dict(state['value'])
        price=record['price_next']
    report,arrays=assess(folder,actor,nominal,jobs,samples=True)
    audit_goals(report)
    check(all(np.isfinite(a['goals']).all() and np.max(np.abs(a['goals'].astype(float)-D_INITIAL))<TOL
              for a in arrays.values()), 'Behavior readout changed')
    episodes,accounting=prepare(report,arrays,model,value,stage,shaping,price)
    initial={k:v.clone()for k,v in model.state_dict().items()}
    stats=improve(episodes,model,value,policy_opt,critic_opt,np.random.default_rng([4379,s,n]))
    movement={k:float(torch.norm(x-initial[k])) for k,x in model.state_dict().items()}
    check(max(movement.values())>0 and all(movement[k]==0 for k in (*LOCKED,'slowdown','log_std')),
          'A3 parameter isolation failed')
    rho=next_price(price,stage,'adaptive',accounting['true_totals'])
    dest.mkdir(exist_ok=False)
    export(model,dest/'actor.npz',original['nominal'])
    with np.load(dest/'actor.npz',allow_pickle=False)as z:
        fixed(z)
    with (dest/'optimizer.pt').open('xb')as f:
        torch.save(dict(actor_opt=policy_opt.state_dict(),value_opt=critic_opt.state_dict(),
                        value=value.state_dict()),f)
    u=dict(method='A3',number=n,seed=s,stage=stage,shaping=shaping,parent=parent,
           plan=digest(root/'plan.json'),actor=digest(dest/'actor.npz'),optimizer=digest(dest/'optimizer.pt'),
           behavior=digest(actor),training=str(folder.relative_to(root)),proof=proof(folder),
           accounting=accounting,price=price,price_next=rho,stats=stats,changes=movement)
    write(dest/'update.json',u)
    return u


def verify(root,nominal,s,n):
    prev,actor,base,dev,saved=paths(root,s,n)
    u=load(saved/'update.json')
    folder=follow(base)
    verify_protocol(folder,actor,nominal,n,s,False)
    check(u['method']=='A3' and u['number']==n and u['seed']==s and u['behavior']==digest(actor) and
          u['plan']==digest(root/'plan.json') and u['actor']==digest(saved/'actor.npz') and
          u['optimizer']==digest(saved/'optimizer.pt') and u['proof']==proof(folder) and
          u['training']==str(folder.relative_to(root)) and
          u['parent']==(digest(prev/'update.json')if prev else None),'Changed A3 update')
    with np.load(saved/'actor.npz',allow_pickle=False)as z:
        fixed(z)
    step=dict(seed=s,number=n,update=digest(saved/'update.json'),actor=u['actor'],advance=True)
    if n in GATES:
        verify_protocol(dev,saved/'actor.npz',nominal,n,s,True)
        result=load(dev/'evaluation.json')
        check(len(result)==8 and all(r['actor']==u['actor'] and r['spec']==draws(n,s,True)[k]
                                   for k,r in result.items()),'Changed development result')
        audit_goals(result)
        passed=sum(r['course_pass']for r in result.values())
        step.update(passed=passed,total=8,threshold=GATES[n],advance=passed/8>=GATES[n],dev=proof(dev))
    return step


def replicate(root,original,nominal,s,n,jobs):
    _,_,base,dev,saved=paths(root,s,n)
    gate=verify(root,nominal,s,n)
    check(gate==load(saved/'step.json'),'Gate mismatch')
    path=saved/'replication.json'
    output=dict(step=digest(saved/'step.json'),plan=digest(root/'plan.json'),exact=True)
    if path.exists():
        check(load(path)==output,'Changed replication')
        return
    if n in GATES:
        assess(dev,saved/'actor.npz',nominal,jobs)
    with TemporaryDirectory(prefix='neutral-')as t:
        dest=Path(t)/'step'
        fit(root,original,nominal,follow(base),s,n,dest,jobs)
        a,b=[load(p/'update.json') for p in (saved,dest)]
        for p,item in zip((saved,dest),(a,b)):
            check(item.pop('optimizer')==digest(p/'optimizer.pt'),'Unpaired optimizer')
        check(a==b and same_state(*(torch.load(p/'optimizer.pt',map_location='cpu',weights_only=True)
                                     for p in (saved,dest))), 'Different policy, critic or optimizer')
    record_once(path,output)


def stage(book,root,original,nominal,s,n,projects,jobs):
    prev,actor,base,dev,saved=paths(root,s,n)
    check(not prev or load(prev/'step.json')['advance'],'Held A3 seed')
    folder=follow(base)
    if not saved.exists():
        for retry in range(2):
            acquire(book,folder,actor,nominal,projects,n,s)
            try:
                with TemporaryDirectory(prefix='.fit-',dir=base.parent)as tmp:
                    pending=Path(tmp)/'step'
                    fit(root,original,nominal,folder,s,n,pending,jobs)
                    check(not saved.exists(),'Concurrent fit')
                    pending.rename(saved)
                break
            except ProcessExitError:
                quarantine(folder,actor,nominal,jobs)
                if retry:
                    raise
                folder=follow(folder)
    duplicate_check(folder)
    if n in GATES:
        acquire(book,dev,saved/'actor.npz',nominal,projects,n,s,True)
        if not (dev/'evaluation.json').exists():
            assess(dev,saved/'actor.npz',nominal,jobs)
    result=verify(root,nominal,s,n)
    record_once(saved/'step.json',result)
    return result


def run(book,nominal,projects,through,jobs,mode):
    root,original=registration(book,nominal)
    check(jobs>0 and through in range(1,9),'Invalid worker or stage count')
    for s in SEEDS:
        for n in range(1,through+1):
            if mode=='train':
                check(projects and not (root/'sealed.json').exists(),'Not an open training campaign')
                result=stage(book,root,original,nominal,s,n,projects,jobs)
            else:
                check(mode=='replicate' and not projects,'Invalid replication mode')
                replicate(root,original,nominal,s,n,jobs)
                result=load(paths(root,s,n)[-1]/'step.json')
            print('A3',mode,s,n,'gate',result.get('passed'),result['advance'],flush=True)
            if not result['advance']:
                break


if __name__=='__main__':
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument('book',type=Path)
    cli.add_argument('nominal',type=Path)
    cli.add_argument('projects',nargs='*',type=Path)
    cli.add_argument('--mode',required=True,choices=('prepare','train','replicate'))
    cli.add_argument('--through',type=int,default=8)
    cli.add_argument('--jobs',type=int,default=4)
    opt=cli.parse_args()
    if opt.mode=='prepare':
        check(not opt.projects,'No simulators during registration')
        root,_=registration(opt.book,opt.nominal,True)
        print('A3 registered',digest(root/'plan.json'))
    else:
        run(opt.book,opt.nominal,opt.projects,opt.through,opt.jobs,opt.mode)
