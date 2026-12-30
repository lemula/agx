"""Third diagnostic replay: follow selected and low-lying particles from weighing.

A continuous ID and presence inside the weighing envelope provide evidence
of transport. Position near a raised cell does not identify its voxel mass.
No observer data, index or site is used as a driving input.
"""
import argparse
from collections import defaultdict
import csv
import os
from pathlib import Path

import numpy as np

from v3_collect import write
from v3_trace import check
from v3_travel_data import validate
from v3_travel_report import csv_rows
from v3_travel_run import YARD, digest, freeze, run_queue
from v3_travel_terrain import SITES, grid
from v3_travel_wheels import LAST, groups, identical, read, rows

BEGIN = 2700
OBSERVER = 'Editor/V3GrainTrace.cs'
CELLS = np.vstack((SITES, [[20, -75]]))
SPOTLIGHT = [427, 529, 568, 654, 657, 661]
KEYS = ('tick', 'particle', 'x', 'y', 'z', 'vx', 'vy', 'vz', 'mass',
        'along', 'side', 'dy', 'inside')


REPEATS = ('grains', 'grains2', 'grains3')


def studies(root, nominal, create=False, *, repeat='grains'):
    check(repeat in REPEATS, 'Unknown grain replication')
    base = root/repeat
    if create:
        base.mkdir()
    plan = dict(observer=digest(YARD/OBSERVER), grid=digest(root/'terrain/plan.json'),
                impacts=digest(root/'terrain/results/impacts.csv'),
                start=BEGIN, end=LAST, cells=CELLS.tolist(), watch=SPOTLIGHT, trials={})
    if repeat != REPEATS[0]:
        plan.update(first=digest(root/'grains/plan.json'), repeat=repeat, replications=list(REPEATS[1:]))
    jobs = []
    for parent, reference, model, keys in groups(root, nominal, history=True):
        label = str(reference.relative_to(root/'terrain'))
        target = base/label
        spec = read(reference/'protocol.json')
        if create:
            freeze(target, model, nominal, spec['trials'], spec['role'])
        check(spec == read(target/'protocol.json'), 'Changed loaded conditions')
        plan['trials'][label] = digest(target/'protocol.json')
        jobs.append((parent, reference, target, model, keys))
    if create:
        write(base/'plan.json', plan)
    check(read(base/'plan.json') == plan, 'Altered tracing setup')
    return jobs


def execute(root, nominal, projects, domain, repeat):
    batch = [job for label in repeat for job in studies(root, nominal, repeat=label)]
    for project in projects:
        check(digest(project/'Assets/control/ShantuiYard'/OBSERVER) == digest(YARD/OBSERVER),
              'Grain recorder mismatch')
    queue = [(f, actor, k) for _, _, f, actor, keys in batch for k in keys
             if not (f/(k+'.run.json')).exists()]
    if queue:
        flag = 'SHANTUI_GRAIN_REPLAY'
        prior = os.environ.get(flag)
        try:
            os.environ[flag] = '1'
            run_queue(queue, nominal, projects, domain)
        finally:
            if prior is None:
                os.environ.pop(flag, None)
            else:
                os.environ[flag] = prior
    for _, _, folder, model, _ in batch:
        validate(folder, model, nominal)


def envelope(trace, commands, weigh):
    check(len(trace) == LAST-BEGIN+1 and len(commands) > LAST, 'Missing tracking window')
    fields = ('tick', 'x', 'y', 'z', 'fx', 'fz', 'count', 'inside', 'kg',
              *(f'h{i}' for i in range(len(CELLS))))
    a = np.asarray([[float(s[c]) for c in fields] for s in trace])
    check(np.isfinite(a).all() and np.all(a[:, 0] == np.arange(BEGIN, LAST+1))
          and np.all(a[:, 6] >= a[:, 7]) and (a[:, 7:9] >= 0).all(), 'Invalid retained mass or clock')
    ref = np.asarray([[float(commands[k][c]) for c in ('tick', 'lip_x', 'lip_y', 'lip_z')]
                      for k in range(BEGIN, LAST+1)])
    check(np.array_equal(a[:, :4], ref) and abs((a[:, 4:6]**2).sum(1)-1.).max() < 2.e-6,
          'Bucket position or timestamp not synchronized')
    check(len(weigh) > 0 and all(BEGIN <= t <= LAST and abs(a[t-BEGIN, 8]-kg) < .0052
                                for t, kg in weigh.items()), 'Geometric weighing mismatch')
    return a


def inside(a, s, h):
    return (-1.65 <= a) & (a <= .30) & (np.abs(s) <= 1.28) & (-.64 <= h) & (h <= 1.15)


def particles(samples, frame):
    tracks = defaultdict(list)
    for s in samples:
        tracks[int(s['particle'])].append([float(s[k]) for k in KEYS])
    out = {}
    for identifier, trajectory in tracks.items():
        q = np.array(trajectory)
        t = q[:, 0].astype(int)
        check(np.isfinite(q).all() and np.all(t == q[:, 0]) and t.min() >= BEGIN and t.max() <= LAST
              and np.all(np.diff(t) > 0) and (q[:, 8] > 0).all(), 'Invalid particle record')
        check(identifier in SPOTLIGHT or ((q[:, 3] <= .200001) & (q[:, 4] < -4.999999)).any(),
              'Particle not in declared collection')
        local = frame[t-BEGIN]
        dx, dy, dz = (q[:, 2:5]-local[:, 1:4]).T
        fx, fz = local[:, 4:6].T
        check(np.max(abs(q[:, 9:12]-np.stack([fx*dx+fz*dz, fz*dx-fx*dz, dy], axis=1))) < 8.e-6,
              'Relative bucket geometry mismatch')
        check((inside(*q[:, 9:12].T) == q[:, 12]).all(), 'Particle outside recorded envelope')
        out[identifier] = q
    return out


def itinerary(q, weigh):
    """Only a gap-free path from a recorded weighing pose supports association."""
    t = q[:, 0].astype(int)
    on = int(np.argmax(t >= weigh))
    off = np.flatnonzero((t > weigh) & (q[:, 3] <= .2) & (q[:, 4] < -5.))
    landing = int(off[0]) if len(off) else None
    result = dict(weigh_tick=weigh, present=bool(t[on] == weigh),
                  in_bucket=bool(t[on] == weigh and q[on, 12] == 1), continuous=False,
                  end=int(t[-1]), first_low=None, last_inside=None, depart_tick=None,
                  depart_side_m=None, depart_dy_m=None, depart_along_m=None, max_step_m=None,
                  landing_mass_kg=None, landing_x_m=None, landing_z_m=None, min_mass_kg=None)
    if landing is None:
        return result
    j = landing
    result.update(first_low=int(t[j]), landing_mass_kg=q[j, 8], landing_x_m=q[j, 2], landing_z_m=q[j, 4])
    if not result['present']:
        return result
    strand = q[on:j+1]
    step = float(np.linalg.norm(np.diff(strand[:, 2:5], axis=0), axis=1).max())
    # Numeric IDs may recur. Require both a complete clock and spatial continuity.
    continuous = np.all(np.diff(strand[:, 0]) == 1) and step <= .15
    result.update(continuous=bool(continuous), max_step_m=step)
    if continuous:
        uninterrupted = np.flatnonzero(np.diff(t[j:]) != 1)
        last = j+int(uninterrupted[0]) if len(uninterrupted) else len(t)-1
        result.update(end=int(t[last]), min_mass_kg=float(q[j:last+1, 8].min()))
    if not (result['in_bucket'] and continuous):
        return result
    k = on+int(np.flatnonzero(strand[:, 12] == 1)[-1])
    result['last_inside'] = int(t[k])
    if k < j:
        result.update(depart_tick=int(t[k+1]), depart_side_m=q[k+1, 10], depart_dy_m=q[k+1, 11],
                      depart_along_m=q[k+1, 9])
    return result


def preceding(q, x, z, onset):
    distance = np.hypot(q[:, 2]-x, q[:, 4]-z)
    hit = (q[:, 0] >= onset-50) & (q[:, 0] < onset) & (q[:, 3] <= .2) & (distance <= .12)
    if not hit.any():
        return None
    pos = int(np.flatnonzero(hit)[-1])
    return int(q[pos, 0]), float(distance[pos])


def match_sites(tracks, frame, items, commands, original, aligned, first):
    results = []
    for item in items:
        if item['original'] != original or float(item['point_y_m']) < .03:
            continue
        xy = [float(item[c]) for c in ('contact_x', 'contact_z')]
        d = np.linalg.norm(CELLS*.1-xy, axis=1)
        site = int(d.argmin())
        check(d[site] <= .03, 'No local coverage of high contact')
        x, z = CELLS[site]*.1
        impact = int(item['tick'])
        h = frame[:impact-BEGIN, site+9]
        peak = np.flatnonzero(h > .01)
        row = dict(original=original, exact=aligned, contact=impact, contact_height_mm=float(item['point_y_m'])*1000,
                   site=site, x=x, z=z, site_offset_mm=float(1000*d[site]), initial_mm=1000*h[0],
                   prior_mm=1000*h[-1], onset=None, stage=None, candidates=0, particle=None,
                   previous_tick=None, gap_mm=None, previously_weighed=False, overlap_samples=0)
        if not (aligned and len(peak)):
            results.append(row)
            continue
        onset = BEGIN+int(peak[0])
        row.update(onset=onset, stage=commands[onset]['stage'])
        matches = []
        for key, q in tracks.items():
            hit = preceding(q, x, z, onset)
            if hit:
                matches.append((-hit[0], hit[1], key))
        row['candidates'] = len(matches)
        if matches:
            tick, gap, pid = min(matches)
            journey = itinerary(tracks[pid], first)
            known = (journey['continuous'] and journey['in_bucket']
                     and journey['first_low'] <= -tick <= journey['end'])
            row.update(particle=pid, previous_tick=-tick, gap_mm=1000.*gap, previously_weighed=bool(known))
        results.append(row)
    return results


def one(parent, previous, folder, key, items):
    origin = str(parent.relative_to(folder.parents[2]))+'/'+key
    same = all(identical(parent, folder, key).values())
    matched = all(identical(previous, folder, key).values())
    commands = rows(folder, key, 'exec')
    with (folder/f'{key}.csv').open() as src:
        weigh = {int(c['tick']):float(c['carried_kg']) for c in csv.DictReader(src) if c['stage'] == 'Weigh'}
    trace = envelope(rows(folder, key, 'envelope'), commands, weigh)
    tracks = particles(rows(folder, key, 'track'), trace)
    first = max(weigh)
    cases = match_sites(tracks, trace, items, commands, origin, same and matched, first)
    if matched:
        heights = grid(rows(previous, key, 'terrain'))[BEGIN-1:]
        check(np.array_equal(heights, trace[:, 9:16]*1000.), 'Replayed terrain profile differs')
        prior = {(int(z['particle']), int(z['tick'])):
                 [float(z[f]) for f in KEYS[2:9]] for z in rows(previous, key, 'loose')}
        for case in cases:
            if case['particle'] is None:
                continue
            ix = case['particle']
            for z in tracks[ix]:
                prev = prior.get((ix, int(z[0])))
                if prev is not None:
                    check(np.array_equal(z[2:9], prev), 'Overlapping particle history differs')
                    case['overlap_samples'] += 1
    summary = [dict(original=origin, exact=same, particle=i, **itinerary(q, first)) for i, q in tracks.items()]
    overview = dict(original=origin, exact=same, exact_terrain=matched, weigh_samples=len(weigh),
                    final_weigh=first, weighed_kg=weigh[first], tracks=len(summary),
                    near_ground=sum(v['first_low'] is not None for v in summary),
                    high_contacts=len(cases), associated=sum(k['previously_weighed'] for k in cases))
    return overview, summary, cases


def report(root, nominal, target, *, repeat='grains'):
    with (root/'terrain/results/impacts.csv').open(encoding='utf-8-sig') as src:
        drops = list(csv.DictReader(src))
    full, summary, cases = [], [], []
    for parent, previous, folder, _, keys in studies(root, nominal, repeat=repeat):
        check(set(keys) == set(read(folder/'evaluation.json')), 'Missing grain trace')
        for key in keys:
            episode, trips, locations = one(parent, previous, folder, key, drops)
            full.append(episode)
            summary.extend(trips)
            cases.extend(locations)
    target.mkdir(parents=True, exist_ok=False)
    csv_rows(target/'episodes.csv', full)
    csv_rows(target/'tracks.csv', summary)
    csv_rows(target/'locations.csv', cases)
    write(target/'summary.json', dict(n=len(full), repetitions=sum(k['exact'] for k in full),
                                      high=len(cases), matched=sum(k['exact'] for k in cases),
                                      associated=sum(k['previously_weighed'] for k in cases)))


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('root', type=Path)
    cli.add_argument('nominal', type=Path)
    cli.add_argument('--domain', type=int, default=71)
    cli.add_argument('--repeat', nargs='+', choices=REPEATS, default=['grains'])
    arg = cli.add_mutually_exclusive_group(required=True)
    arg.add_argument('--freeze', action='store_true')
    arg.add_argument('--run', type=Path, nargs='+')
    arg.add_argument('--report', type=Path)
    args = cli.parse_args()
    if len(set(args.repeat)) != len(args.repeat):
        cli.error('Duplicate replay group')
    if args.freeze:
        for part in args.repeat:
            studies(args.root, args.nominal, create=True, repeat=part)
    elif args.run:
        execute(args.root, args.nominal, args.run, args.domain, args.repeat)
    elif len(args.repeat) > 1:
        cli.error('Choose one report per replay group')
    else:
        report(args.root, args.nominal, args.report, repeat=args.repeat[0])
