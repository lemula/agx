"""Observe post-admission movement during release, without changing the Tip latch.

Body speed in the physical execution stream, wheel speed and the estimator
are distinct. Rear-axle truth is sampled at 20 Hz and phase transitions.
The 100 mm bound is relative to the berth, never to the first Tip position.
"""
import argparse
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


def violations(q, dock_y):
    """Conditions to retain a previously granted permit. No load re-test while tipping."""
    k, m, t = q['tick'], q['obs'], q['sensor_ticks']
    live = m['valid'] and m['enabled'] and m['clear'] and not m['stop']
    valid = dict(status=live, scan=0 <= k-t['scan'] <= 15, imu=k == t['imu'],
                 depth=0 <= k-t['free_height'] <= 1800, hopper=q['supervisor']['hopper_verified'],
                 speed=abs(m['speed']) <= .04, wheel=abs(m['wheel_speed']) <= .045,
                 room=m['free_height'] >= .07, rim=min(m['lip_height'],m['heel_height'])-1.45 >= .30,
                 x=abs(m['x']-8.70) <= .10, y=abs(m['y']-dock_y) <= .10,
                 yaw=abs(m['yaw']) <= pi/60, hinge=abs(m['gamma']) <= .07)
    return [k for k, v in valid.items() if not v]


def movement(points):
    """Matched positions including the last recorded sample. No inferred missing poses."""
    check(len(points) > 0, 'Missing body positions')
    a = np.asarray(points, dtype=float)
    check(a.ndim == 2 and a.shape[1] == 6 and np.isfinite(a).all() and
          np.all(np.diff(a[:,0]) > 0), 'Unordered or non-finite observations')
    k, x, y, ux, uy, y0 = a.T
    check(np.all(y0 == y0[0]), 'Changed receiver')
    return dict(first_tick=int(k[0]), last_tick=int(k[-1]), n=len(k),
                first_x_m=x[0], last_x_m=x[-1], first_y_m=y[0], last_y_m=y[-1],
                last_est_x_m=ux[-1], last_est_y_m=uy[-1], dock_y=y0[0],
                change_mm=1000.*hypot(x[-1]-x[0], y[-1]-y[0]),
                max_change_mm=1000.*np.hypot(x-x[0], y-y[0]).max(),
                max_abs_x_mm=1000.*abs(x-8.70).max(), max_abs_y_mm=1000.*abs(y-y0).max(),
                max_est_x_mm=1000.*abs(ux-8.70).max(), max_est_y_mm=1000.*abs(uy-y0).max(),
                max_estimation_mm=1000.*np.hypot(x-ux,y-uy).max())


def speeds(v, estimated, wheel, commands):
    """Statistics on accepted 10 ms steps only. No terminal hold or post-release velocity."""
    n = len(v)
    check(n > 0 and v.shape == estimated.shape == wheel.shape == (n,) and commands.shape == (n,2)
          and np.isfinite([v,estimated,wheel]).all() and np.isfinite(commands).all(),
          'Invalid locked-action speed interval')
    stopped = abs(estimated) < .025
    return dict(steps=n, maximum_command_mps=float(abs(commands[:,0]).max()),
                maximum_rate_rad_s=float(abs(commands[:,1]).max()),
                peak_body_mps=float(abs(v).max()), peak_estimated_mps=float(abs(estimated).max()),
                peak_wheel_mps=float(abs(wheel).max()), masked_25=int(np.sum(stopped & (abs(v) >= .025))),
                masked_40=int(np.sum(stopped & (abs(v) > .04))),
                gap_peak_mps=float(abs(estimated-v).max()))


def berth_displacement(x):
    """Displacement over a trailing 300 ms using only the policy's relative geometry.

    Return a value at the END of each valid interval. The sign of feature 114
    is minus sin(yaw). Resolve into berth axes before taking a difference so
    pure rotation about the rear axle does not appear as translation.
    """
    check(x.ndim == 2 and x.shape[1] == 160 and np.isfinite(x).all() and
          np.isin(x[:,150],[0.,1.]).all(), 'Invalid localization quality')
    dx, dy, s, c = x[:,112:116].astype(float).T
    valid = x[:,150] == 1.
    check(np.all(abs(s[valid]**2+c[valid]**2-1.) < 1.e-5),'Invalid mouth orientation')
    target = 30.*np.column_stack([c*dx+s*dy, -s*dx+c*dy])
    i = np.arange(6,len(x))
    i = i[np.all(valid[i[:,None]-np.arange(7)],axis=1)]
    return i, 1000.*(target[i-6]-target[i])


def compare_history(x, ticks, xy):
    """Physical positions only grade the precomputed, causal displacement."""
    check(ticks.shape == (len(x),) and xy.shape == (len(x),2)
          and np.all(ticks%5 == 0) and np.all(np.diff(ticks) == 5)
          and np.isfinite(xy).all(), 'Changed pose history or clock')
    idx, delta = berth_displacement(x)
    if not len(idx):
        return dict(windows=0)
    report = np.linalg.norm(delta,axis=1)
    target = 1000.*np.linalg.norm(xy[idx]-xy[idx-6],axis=1)
    hi, real = report >= 5., target >= 5.
    def first(mask):
        return int(ticks[idx[mask][0]]) if mask.any() else None
    return dict(windows=len(idx), first_observed=first(hi), first_physical=first(real),
                above=int(hi.sum()), physical_above=int(real.sum()), both=int((real & hi).sum()),
                peak_mm=float(report.max()), physical_peak_mm=float(target.max()),
                max_abs_error_mm=float(abs(report-target).max()))


def audit(folder, name, result, *, history=False):
    proto = load(folder/'protocol.json')
    n = result['ticks']
    check(name == result['name'] and proto['trials'][name] == result['spec']
          and proto['actor'] == result['actor'] and result['actor'] is not None
          and result['physical']['lpv_solves'] == 0, 'Different policy or assignment')
    out = dict(name=name, actor=result['actor'], source=digest(folder/(name+'.index.json')),
               ticks=n, passed=result['passed'], terminal=result['physical']['final'],
               accepted=result['drive']['stage_steps'].get('Tip',0))
    with open_prefix(folder,name) as prefix:
        step, rows, exe, truth, _, _ = _read(prefix,folder/('plan_'+result['spec']['program']+'.json'))
        check(len(exe) == n+1, 'Inconsistent duration')
        frames = [r for r in rows if r['stage_pre'] == 'Tip']
        count = sum(q['tick'] < n for q in frames)
        check(out['accepted'] == count, 'Tip samples missing')
        if not frames:
            check(not out['passed'], 'Task finished without permission')
            return out
        with np.load(file(prefix,'shadow.npz'), allow_pickle=False) as z:
            check(str(z['actor_sha256']) == proto['actor'] and
                  np.array_equal(z['tick'], np.arange(0,len(rows),5)), 'Policy timing')
            permits = z['observation'][:,74]
            if history:
                observation = z['observation']
    y0 = step['dock_y']
    first = frames[0]['tick']
    check(first % 5 == 0 and first > 0 and rows[first-1]['stage_pre'] == 'Dock' and
          rows[first-1]['cmd']['stage'] == 'Tip', 'Unverified permission transition')
    poses = {int(v['tick']):v for v in truth}
    points, lost = [], []
    for i,q in enumerate(frames):
        k = q['tick']
        check(k == first+i and q['supervisor']['dock_y'] == y0, 'Discontinuous Tip interval')
        m = q['obs']
        reasons = violations(q,y0)
        if reasons:
            check(k == n and exe[k]['accepted'] == '0' and not result['passed'],
                  'Authority loss with continued actuation')
            lost = reasons
        if not k % 5:
            check(permits[k//5] == float(not lost), 'Shadow permission mismatch')
        if k in poses:
            points.append([k,poses[k]['x'],poses[k]['y'],m['x'],m['y'],y0])
    if 'Lost tip permission' in result['reason']:
        check(lost, 'Unexplained revocation')
    out.update(end=frames[-1]['tick'], lost=lost, terminal_observed=frames[-1]['tick'] == n,
               position=movement(points), withdrew=frames[-1]['cmd']['stage'] == 'RollBack')
    if count:
        region = exe[first:first+count]
        out['speed'] = speeds(np.array([v['speed'] for v in region]),
                              np.array([q['obs']['speed'] for q in frames[:count]]),
                              np.array([v['wheel_speed'] for v in region]),
                              np.array([[v['speed_cmd'], v['rate_cmd']] for v in region]))
        if history:
            ticks = np.arange(first,first+count,5)
            truth_xy = np.array([[poses[i]['x'],poses[i]['y']] for i in ticks])
            out['history'] = compare_history(observation[ticks//5], ticks, truth_xy)
    return out


def _one(job):
    label, folder, name, report = job
    return label+'/'+name, audit(folder,name,report)


def with_history(job):
    label, folder, name, report = job
    return label+'/'+name, audit(folder,name,report,history=True)


def summarize(book, test, nominal, out, jobs=4):
    panel, _ = grid(book,test,nominal)
    tasks = [(a, test/k[:2]/a, k, r) for a, row in panel.items() if a != 'reference' for k,r in row.items()]
    check(len(tasks) == 440 and jobs > 0,'Incomplete policy panel')
    with ProcessPoolExecutor(jobs) as pool:
        cases = dict(pool.map(with_history,tasks))
    record_once(out,dict(seal=digest(test/'sealed.json'), cases=cases,
                         units='Position in millimeters except keys ending _m. Speed in m/s. Ticks at 100 Hz.'))
    print('Policy cases',len(cases),'with Tip',sum(bool(x['accepted']) for x in cases.values()),
          'revoked',sum(bool(x.get('lost')) for x in cases.values()))


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    for key in ('book','test','nominal','output'):
        cli.add_argument(key,type=Path)
    cli.add_argument('--jobs',type=int,default=4)
    args=cli.parse_args()
    summarize(args.book,args.test,args.nominal,args.output,args.jobs)
