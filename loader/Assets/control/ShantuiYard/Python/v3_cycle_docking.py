"""Reconstruct the simultaneous stop, posture and permission checks before tipping.

Only accepted 100 Hz ticks are opportunities. The independent dispatch
pose is sampled at 20 Hz here. Its span is a lower bound on the unrounded
100 Hz span up to CSV precision. Do not substitute this into the actual gate.
"""
import argparse
from collections import deque
from concurrent.futures import ProcessPoolExecutor
from math import hypot, pi
from pathlib import Path

import numpy as np

from v3_cycle_archive import open_prefix
from v3_cycle_audit import _read
from v3_cycle_replay import file, load
from v3_cycle_run import digest
from v3_cycle_testbench import grid
from v3_cycle_train import record_once
from v3_dataset import check


def span(poses):
    check(len(poses)>=2,'Missing window')
    a=np.asarray(poses,float)
    check(a.shape==(len(poses),3) and np.isfinite(a).all(),'Invalid 3D pose')
    spread=np.ptp(a[:,:2],axis=0)
    return float(hypot(*spread)),float(np.ptp(np.unwrap(a[:,2])))


def readiness(seq, measured, truth, dock_y, hopper, kg):
    """Replay the stop and permit latches, with no access to subsequent events."""
    check(seq and kg>=600. and len(measured)==sum(q['tick']%5==0 for q in seq),
          'Missing dock observations or weight')
    count=dict.fromkeys(('x_ok','xy_ok','inside_edges','hold_edges','permit_edges','slow_edges',
                         'translation_ok','rotation_ok','stable_edges','combined_edges',
                         'permit_hold_slow','permit_hold_xy','permit_hold_yaw','trigger'),0)
    ready=0
    permit=False
    window=deque(maxlen=30)
    details=[]
    positions=[]
    x_ticks=[]
    def pose(m):
        return [m['x'],m['y'],m['yaw']]
    for i,q in enumerate(seq):
        m,c,t=q['obs'],q['cmd'],q['tick']
        check(q['stage_pre']=='Dock' and t==seq[0]['tick']+i and
              q['supervisor']['dock_y']==dock_y,'Wrong docking window')
        age=t-q['sensor_ticks']['free_height']
        check(m['valid'] and m['enabled'] and m['clear'] and not m['stop'] and
              m['hopper_id']==hopper and 0<=age<=1800 and
              q['sensor_ticks']['imu']==t and 0<=t-q['sensor_ticks']['scan']<=15,
              'Unverified docking data')
        x=abs(m['x']-8.70)
        dy=abs(m['y']-dock_y)
        yaw=abs(m['yaw'])
        still=abs(m['speed'])<.025
        low=min(m['heel_height'],m['lip_height'])
        allowed=(q['supervisor']['hopper_verified'] and abs(m['speed'])<=.04 and
                 abs(m['wheel_speed'])<=.045 and m['free_height']>=.07 and low-1.45>=.30 and
                 x<=.10 and dy<=.10 and yaw<=pi/60 and abs(m['gamma'])<=.07)
        posture=abs(m['lift']-.40)<.0015 and abs(m['curl']-.095)<.002
        ready=ready+1 if allowed else 0
        permit=bool(allowed and (permit or (ready>=30 and posture)))
        if t%5==0:
            check(measured[t]==float(permit),'Different tip permission at tick '+str(t))
            positions.append((t,pose(m),pose(truth[t])))
        if x<=.025:
            x_ticks.append(t)
            count['x_ok']+=1
            count['xy_ok']+=int(dy<=.10)
        if still and x<=.025:
            window.append(pose(m))
        else:
            window.clear()
        edge=t%5==4
        hold=abs(c['speed'])<=.001 and abs(c['rate'])<=.01
        trigger=False
        if edge and x<=.025:
            count['inside_edges']+=1
            count['permit_edges']+=int(permit)
            count['hold_edges']+=int(hold)
            if len(window)==30:
                dist,rotation=span(window)
                pos_ok=dist<.005
                rot_ok=rotation<.002
                count['slow_edges']+=1
                count['translation_ok']+=int(pos_ok)
                count['rotation_ok']+=int(rot_ok)
                count['stable_edges']+=int(pos_ok and rot_ok)
                count['permit_hold_slow']+=int(permit and hold)
                count['permit_hold_xy']+=int(permit and hold and pos_ok)
                count['permit_hold_yaw']+=int(permit and hold and rot_ok)
                condition=pos_ok and rot_ok and hold and permit
                count['combined_edges']+=int(condition)
                room=-25.<=m['hopper_kg']<=3150. and m['free_height']>=.26
                trigger=condition and room and posture and dy<=.10 and yaw<=pi/60
                count['trigger']+=int(trigger)
                segment=positions[-6:]
                check(len(segment)==6 and segment[0][0]==t-29,'Unpaired 20 Hz spans')
                odom=span([p for _,p,_ in segment])
                native=span([p for _,_,p in segment])
                residual=span([np.subtract(p,r)for _,p,r in segment])
                details.append(dict(tick=t,stop_request=hold,permit=permit,trigger=trigger,
                    dist_mm=1000.*dist,yaw_mrad=1000.*rotation,
                    rate_mrad_s=1000.*c['rate'],velocity_mm_s=1000.*c['speed'],
                    gamma_mrad=1000.*m['gamma'],lateral_mm=1000.*dy,
                    obs20_mm=1000.*odom[0],obs20_mrad=1000.*odom[1],
                    truth20_mm=1000.*native[0],truth20_mrad=1000.*native[1],
                    residual20_mm=1000.*residual[0],residual20_mrad=1000.*residual[1]))
        check((c['stage']=='Tip')==trigger and (not trigger or i==len(seq)-1),
              'Incomplete stop before discharge or missed trigger')
    first,last=seq[0]['tick'],seq[-1]['tick']
    candidates=[s for s in details if s['permit'] and s['stop_request']]
    closest=min(candidates, key=lambda v:max(v['dist_mm']/5.,v['yaw_mrad']/2.), default=None)
    return dict(count, first=first,last=last,steps=len(seq),
                observation_permits=int(sum(measured.values())),
                x_first=x_ticks[0] if x_ticks else None,x_last=x_ticks[-1] if x_ticks else None,
                max_depth_age=max(q['tick']-q['sensor_ticks']['free_height'] for q in seq),
                last_x=seq[-1]['obs']['x'],last_y=seq[-1]['obs']['y'],
                min_y_mm=min((1000.*abs(seq[t-first]['obs']['y']-dock_y)for t in x_ticks),default=None),
                min_dist_mm=min((w['dist_mm'] for w in details),default=None),
                min_yaw_mrad=min((w['yaw_mrad'] for w in details),default=None),
                first_permitted_hold=candidates[0] if candidates else None,closest=closest,
                transition=details[-1] if count['trigger'] else None)


def handover(rows,n):
    """Audit one-tick reachability of zero speed and rate on entering Parking.

    Travel accepts up to 18 mm/s. The first stationary action is subject
    to 8.5 mm/s slew, as well as exact zero traction. The final hold does
    not constitute an accepted zero command.
    """
    ticks=[j for j,r in enumerate(rows[:n])
           if r['stage_pre']=='ReturnPark' and r['cmd']['stage']=='Parking']
    check(len(ticks)<=1, 'Repeated parking event')
    if not ticks:
        return None
    j=ticks[0]
    c=rows[j]['cmd']
    speed,rate=abs(c['speed']),abs(c['rate'])
    check(j%5==4 and speed<=.018001 and rate<=.014001, 'Invalid travel exit')
    infeasible=speed>.008501 or rate>.014001
    accepted=j+1<n
    if accepted:
        nxt=rows[j+1]
        check(nxt['stage_pre']=='Parking' and not infeasible and
              abs(nxt['cmd']['speed'])<=1.e-6 and abs(nxt['cmd']['rate'])<=1.e-6,
              'Invalid parking command')
    return dict(final_travel_tick=j,speed_mm_s=1000.*c['speed'],rate_mrad_s=1000.*c['rate'],
                margin_mm_s=1000.*(.0085-speed),rate_margin_mrad_s=1000.*(.014-rate),
                infeasible=infeasible,next_accepted=accepted)


def audit(folder,k,r):
    proto=load(folder/'protocol.json')
    check(r['name']==k and proto['actor']==r['actor'] and r['actor'] is not None and
          r['spec']==proto['trials'][k] and r['physical']['lpv_solves']==0,
          'Changed controller or assignment')
    n=r['ticks']
    if not r['drive']['stage_steps'].get('Dock'):
        check(not r['drive']['stage_steps'].get('Tip'),'Missing approach')
        return None,None
    with open_prefix(folder,k) as prefix:
        plan=folder/('plan_'+r['spec']['program']+'.json')
        step,rows,exe,truth,_,_= _read(prefix,plan)
        check(n+1==len(exe),'Inconsistent duration')
        seq=[q for q in rows[:n] if q['stage_pre']=='Dock']
        check(len(seq)==r['drive']['stage_steps']['Dock'],'Missing approach samples')
        with np.load(file(prefix,'shadow.npz'),allow_pickle=False)as z:
            check(str(z['actor_sha256'])==r['actor'] and
                  np.array_equal(z['tick'],np.arange(0,len(rows),5)),'Changed policy stream')
            measured={q['tick']:float(z['observation'][q['tick']//5,74]) for q in seq if q['tick']%5==0}
    poses={int(x['tick']):x for x in truth}
    result=readiness(seq,measured,poses,step['dock_y'],step['hopper'],r['physical']['estimate_kg'])
    check(not r['passed'] or result['trigger']==1,'Passed without tipping')
    return dict(result,hopper=step['hopper'],passed=r['passed'],final=r['physical']['final']),handover(rows,n)


def episode(folder,k,r):
    return audit(folder,k,r)[0]


def _one(args):
    arm,folder,k,r=args
    return arm,k,audit(folder,k,r)


def summary(records):
    valid=[r for r in records if r is not None]
    triggered=[r for r in valid if r['trigger']]
    return dict(n=len(records),observed=len(valid),triggered=len(triggered),
                max_age=max((r['max_depth_age'] for r in valid),default=None),
                worst_rad_milli=max((r['transition']['yaw_mrad'] for r in triggered),default=None),
                worst_dist_mm=max((r['transition']['dist_mm'] for r in triggered),default=None),
                mean_sec=float(np.mean([r['steps'] for r in triggered])*.01) if triggered else None)


def summarize(book,test,nominal,out,jobs):
    panel,plan=grid(book,test,nominal)
    tasks=[(a,test/k[:2]/a,k,r)for a,data in panel.items() if a!='reference' for k,r in data.items()]
    result,parking={},{}
    with ProcessPoolExecutor(jobs) as pool:
        for arm,k,(item,end) in pool.map(_one,tasks):
            result.setdefault(arm,{})[k]=item
            parking.setdefault(arm,{})[k]=end
    groups={label:{a:summary([data[k]for k in names])for a,data in result.items()}
            for label,names in plan['groups'].items()}
    record_once(out,dict(seal=digest(test/'sealed.json'),groups=groups,details=result,parking=parking))
    print('Accepted intervals only. Triggered before terminal check:',
          summary([x for data in result.values()for x in data.values()]))


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    for arg in ('book','test','nominal','out'):
        parser.add_argument(arg,type=Path)
    parser.add_argument('--jobs',type=int,default=4)
    args=parser.parse_args()
    summarize(args.book,args.test,args.nominal,args.out,args.jobs)
