"""Opt-in wheel/particle evidence for eight already scored AGX trials.

No measurements from this module enter a policy or a training score. A match
means exact archived inputs, commands, independent states, and drive records.
A different repeat is retained separately, never substituted for the original.
"""
import argparse
import csv
import json
import os
from pathlib import Path

import numpy as np

from v3_collect import write
from v3_trace import check
from v3_travel_data import validate
from v3_travel_report import csv_rows
from v3_travel_run import YARD, digest, freeze, run_queue


AUDIT = 'Editor/V3WheelAudit.cs'
HISTORY = 'Editor/V3TerrainHistory.cs'
CASES = {
    'primary/haul': ('shock/test/primary/haul', 'selected', ('h2', 'h12')),
    'candidate/haul': ('shock/test/candidate/haul', 'shock/selected', ('h2', 'h12')),
    'primary/noise': ('shock/test/primary/noise', 'selected', ('h8',)),
    'candidate/noise': ('shock/test/candidate/noise', 'shock/selected', ('h8',)),
    'primary/route': ('approach/main-route', 'selected', ('l3',)),
    'primary/loop': ('approach/main-loop', 'selected', ('c5',)),
}
FIRST, LAST = 4050, 5800


def read(file):
    return json.loads(file.read_text())


def groups(root, nominal, create=False, *, history=False):
    check(digest(nominal) == digest(root/'selected/nominal.json'), 'Changed nominal response')
    base = root/('terrain' if history else 'wheels')
    if create:
        base.mkdir()
    entries, proof = [], dict(observer=digest(YARD/AUDIT), window=[FIRST, LAST], protocols={})
    if history:
        proof.update(grid=digest(YARD/HISTORY), reference=digest(root/'wheels/plan.json'))
    for label, (original, actor, keys) in CASES.items():
        path = root/actor/'actor.npz'
        parent = root/original
        source = read(parent/'protocol.json')
        folder = base/label
        specs = {k: source['trials'][k] for k in keys}
        if create:
            folder.parent.mkdir(exist_ok=True)
            freeze(folder, path, nominal, specs, source['role'])
        proposal = read(folder/'protocol.json')
        check(proposal == dict(source, trials=specs) and digest(path) == proposal['actor_sha256'],
              'Changed wheel replay')
        proof['protocols'][label] = dict(parent=digest(parent/'protocol.json'),
                                        replay=digest(folder/'protocol.json'))
        entries.append((parent, folder, path, keys))
    if create:
        write(base/'plan.json', proof)
    check(proof == read(base/'plan.json'), 'Altered wheel test plan')
    return entries


def execute(root, nominal, projects, domain, *, history=False):
    jobs = groups(root, nominal, history=history)
    for p in projects:
        check(digest(p/'Assets/control/ShantuiYard'/AUDIT) == digest(YARD/AUDIT), 'Wrong observer')
        if history:
            check(digest(p/'Assets/control/ShantuiYard'/HISTORY) == digest(YARD/HISTORY), 'Wrong grid')
    queue = [(f, actor, k) for _, f, actor, keys in jobs for k in keys
             if not (f/(k+'.run.json')).exists()]
    if queue:
        switches = {'SHANTUI_WHEEL_REPLAY':'1', 'SHANTUI_GRID_REPLAY':str(int(history))}
        old = {name:os.environ.get(name) for name in switches}
        try:
            os.environ.update(switches)
            run_queue(queue, nominal, projects, domain)
        finally:
            for name, val in old.items():
                if val is None:
                    del os.environ[name]
                else:
                    os.environ[name] = val
    for _, f, actor, _ in jobs:
        validate(f, actor, nominal)


def identical(parent, folder, key):
    physical = {}
    for suffix in ('csv', 'exec.csv', 'drive.csv', 'obs.jsonl', 'fixture.csv', 'plan.json'):
        name = key+'.'+suffix
        physical[suffix] = digest(parent/name) == digest(folder/name)
    with np.load(parent/(key+'.shadow.npz')) as a, np.load(folder/(key+'.shadow.npz')) as b:
        check(set(a.files) == set(b.files), 'Changed policy ledger')
        physical['policy'] = all(np.array_equal(a[k], b[k]) for k in a.files
                                 if k not in ('elapsed_ms', 'inference_ms'))
    return physical


def rows(folder, key, suffix):
    with (folder/(key+'.'+suffix+'.csv')).open() as f:
        return list(csv.DictReader(f))


def wheel_array(raw, field):
    return np.asarray([float(r[field]) for r in raw]).reshape(-1, 4)


def clock(raw, lo=FIRST, hi=LAST):
    tick = wheel_array(raw, 'tick')
    which = wheel_array(raw, 'wheel')
    check(len(tick) == hi-lo+1 and np.all(tick == np.arange(lo, hi+1)[:, None])
          and np.all(which == np.arange(4)[None]), 'Incomplete or reordered wheel measurements')
    check(all(np.isfinite(wheel_array(raw, field)).all() for field in raw[0]), 'Non-finite wheel row')
    return np.arange(lo, hi+1)


def compare_receipts(wheels, ticks, commands):
    """The synchronized next pose, four-wheel mean and pre-action samples must agree."""
    check(ticks[-1] < len(commands) and all(int(commands[k]['tick']) == k for k in ticks),
          'Wheel ticks outside physical execution')
    for measure, field in (('speed', 'speed'), ('lip_y', 'lip_y'), ('spin_mps', 'wheel_speed')):
        a = wheel_array(wheels, measure)
        b = np.array([float(commands[k][field]) for k in ticks])
        check(np.isfinite(b).all() and abs(a.mean(1)-b).max() < 2.e-6,
              'Unexpected post-step clock for '+measure)
        if measure != 'spin_mps':
            check((a == a[:, :1]).all(), 'Inconsistent duplicate frame')


def same_shadow(folder, key, ticks, wheels):
    """The independent rear-axle signal in the policy uses only wheels 2+3."""
    with np.load(folder/(key+'.shadow.npz')) as data:
        grid = ticks % 5 == 0
        check(np.array_equal(data['tick'][ticks[grid]//5], ticks[grid]), 'Policy clock mismatch')
        observed = 1.5*data['observation'][ticks[grid]//5, 77]
        measured = wheel_array(wheels, 'spin_mps')[grid, 2:].mean(1)
        check(abs(observed-measured).max() < 2.e-6, 'Rear wheel signal mismatch')


def impulses(v, ticks):
    """All longitudinal losses exceeding 0.10 m/s between adjacent 10 ms frames."""
    check(len(v) == len(ticks) and np.isfinite(v).all() and np.all(np.diff(ticks) == 1),
          'Discontinuous velocity sampling')
    return np.flatnonzero(v[:-1]-v[1:] > .10)+1


def audit_contacts(raw, grains, pairs):
    check(raw and all(FIRST <= int(p['tick']) <= LAST and 0 <= int(p['wheel']) < 4
                      for p in raw+pairs), 'Invalid wheel contact indices')
    for recs, fields in ((raw, ('x', 'y', 'z', 'nx', 'ny', 'nz', 'depth', 'normal_n',
                                'tangent_n', 'patch_n')),
                         (grains, ('x', 'y', 'z', 'vx', 'vy', 'vz', 'mass', 'radius')),
                         (pairs, ('x', 'y', 'z', 'depth', 'force_n', 'impact_normal_n'))):
        check(all(np.isfinite(float(r[k])) for r in recs for k in fields), 'Invalid contact value')
    check(all(FIRST <= int(r['tick']) <= LAST for r in grains), 'Particle time out of range')
    return {s: sum(v['component'] == s for v in raw) for s in sorted({v['component'] for v in raw})}


def record(parent, folder, key, item):
    match = identical(parent, folder, key)
    wheels = rows(folder, key, 'wheel')
    ticks = clock(wheels)
    drive = rows(folder, key, 'exec')
    compare_receipts(wheels, ticks, drive)
    same_shadow(folder, key, ticks, wheels)
    geometry = rows(folder, key, 'geometry')
    grains = rows(folder, key, 'grains')
    pairs = rows(folder, key, 'interactions')
    kinds = audit_contacts(geometry, grains, pairs)
    r = item['sections']['haul'] if 'sections' in item else item
    start = r['legs'][1]['start_tick']
    with np.load(folder/(key+'.shadow.npz')) as log:
        prelift = 30.*log['observation'][ticks//5, 68] >= 5.
    use = (ticks >= start) & (ticks <= r['t1']) & prelift
    t = ticks[use]
    check(len(t) and t[0] == start and np.all(np.diff(t) == 1), 'Missing inbound carry interval')
    for k in t:
        check(drive[k]['accepted'] == '1' and drive[k]['stage'] == 'EnterDock', 'Wrong task stage')

    def signals(key):
        return wheel_array(wheels, key)[use]

    speed = signals('speed')[:, 0]
    rigid, altitude = signals('rigid_normal_n'), signals('y')
    pitch = signals('front_pitch_rad')[:, 0]
    lip = signals('lip_y')[:, 0]
    shaft = np.maximum(abs(signals('left_mps')[:, 0]), abs(signals('right_mps')[:, 0]))
    lift = np.array([float(drive[k]['lift']) for k in t])
    cmd = np.array([float(drive[k-1]['lift_cmd']) for k in t])
    force = np.array([[float(drive[k][axis]) for axis in ('left_n', 'right_n')] for k in t])
    from v3_travel_capacity import LIFT_FORCE
    both = (np.abs(force) >= LIFT_FORCE-1.).all(1)
    absolute = abs(lift-.07)*1000.
    peak = int(absolute.argmax())
    onset = np.flatnonzero(absolute > 2.)
    keys = dict(group=str(folder.parent.name)+'/'+folder.name, trial=key,
                original=str(parent.relative_to(folder.parents[2]))+'/'+key)
    events = []
    for i in impulses(speed, t):
        w = int(rigid[i].argmax())
        points = [p for p in geometry if int(p['tick']) == t[i] and int(p['wheel']) == w]
        check(points, 'Missing geometry contact details')
        p = max(points, key=lambda v: float(v['normal_n']))
        check(float(p['patch_n']) <= rigid[i, w]+.1, 'Different contact clocks')
        end = min(i+81, len(t))
        nxt = i+int(absolute[i:end].argmax())
        post = np.flatnonzero(both[i:end])
        events.append(dict(**keys, tick=int(t[i]), loss_mps=float(speed[i-1]-speed[i]),
                           wheel=w, normal_n=rigid[i, w], other=p['other'], kind=p['component'],
                           point_y_m=float(p['y']), normal_y=float(p['ny']),
                           depth_m=float(p['depth']), contact_point_n=float(p['normal_n']),
                           peak_wheel_y_m=float(altitude[i:end, w].max()),
                           pitch_min=float(pitch[i:end].min()), pitch_max=float(pitch[i:end].max()),
                           lip_rise_mm=float(1000.*(lip[i:end].max()-lip[i-1])),
                           first_both=int(t[i+post[0]]) if len(post) else None,
                           horizon=int(end-i-1), later_max_mm=float(absolute[nxt]), later_tick=int(t[nxt])))
    info = dict(**keys, **{'same_'+k:v for k, v in match.items()}, exact=all(match.values()),
                start=int(t[0]), end=int(t[-1]), material=r['material'], passed=item['passed'],
                wheel_peak_n=float(rigid.max()), cylinder_peak_mm=float(absolute[peak]),
                peak_tick=int(t[peak]), first_outside=int(t[onset[0]]) if len(onset) else None,
                target_mm=float(1000.*(cmd[peak]-.07)), tracking_mm=float(1000.*(lift[peak]-cmd[peak])),
                shaft_max_mps=float(shaft.max()), both_n=int(both.sum()), impacts=len(events),
                all_geom_points=len(geometry), particle_frames=len(grains), particle_contacts=len(pairs),
                active_particle_contacts=sum(v['enabled'] == '1' for v in pairs))
    return info, events, kinds


def timeline(folder, key, item):
    """Synchronized 100 Hz wheel, frame and cylinder series for the contact replay."""
    shots = rows(folder, key, 'wheel')
    act = rows(folder, key, 'exec')
    ticks = clock(shots)
    compare_receipts(shots, ticks, act)
    start, end = int(item['start']), int(item['end'])
    check(ticks[0] <= start <= end <= ticks[-1], 'Invalid contact interval')
    for k in range(start, end+1):
        p = 4*(k-int(ticks[0]))
        body = shots[p]
        check(int(body['tick']) == k, 'Wheel clock changed')
        maximum = max(float(u['rigid_normal_n']) for u in shots[p:p+4])
        yield dict(original=item['original'], tick=k, max_normal_kn=maximum/1000.,
                   speed_mps=float(body['speed']), pitch_mrad=1000.*float(body['front_pitch_rad']),
                   lip_mm=1000.*float(body['lip_y']), left_kn=abs(float(act[k]['left_n']))/1000.,
                   right_kn=abs(float(act[k]['right_n']))/1000., lift_mm=1000.*float(act[k]['lift'])-70.,
                   target_mm=1000.*float(act[k-1]['lift_cmd'])-70.)


def report(root, nominal, target):
    ledgers, impacts, sources, series = [], [], {}, []
    for parent, folder, actor, keys in groups(root, nominal):
        trials = read(folder/'evaluation.json')
        check(set(trials) == set(keys), 'Wrong wheel trials')
        for k in keys:
            info, events, counts = record(parent, folder, k, trials[k])
            ledgers.append(info)
            series.extend(timeline(folder, k, info))
            impacts.extend(events)
            sources[info['original']] = counts
    target.mkdir(parents=True, exist_ok=False)
    write(target/'summary.json', dict(n=len(ledgers), identical=sum(r['exact'] for r in ledgers),
                                      tallies=sources, losses=len(impacts)))
    csv_rows(target/'episodes.csv', ledgers)
    csv_rows(target/'impacts.csv', impacts)
    csv_rows(target/'timeline.csv', series)


def run_cli():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('root', type=Path)
    cli.add_argument('nominal', type=Path)
    cli.add_argument('--domain', type=int, default=71)
    action = cli.add_mutually_exclusive_group(required=True)
    action.add_argument('--freeze', action='store_true')
    action.add_argument('--run', type=Path, nargs='+')
    action.add_argument('--report', type=Path)
    args = cli.parse_args()
    if args.freeze:
        groups(args.root, args.nominal, create=True)
    elif args.run:
        execute(args.root, args.nominal, args.run, args.domain)
    else:
        report(args.root, args.nominal, args.report)


if __name__ == '__main__':
    run_cli()
