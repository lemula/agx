"""Track the history of seven local terrain cells, apart from the controller.

Locations were chosen from elevated front-wheel contacts in prior recordings.
An increase in ground height and a nearby free particle are separate pieces
of evidence. An association is not a particle-to-voxel mass-transfer label.
"""
import argparse
from pathlib import Path

import numpy as np

from v3_collect import write
from v3_trace import check
from v3_travel_report import csv_rows
from v3_travel_wheels import LAST, execute, groups, identical, read, record, rows

SITES = np.array([[-118, -138], [-111, -132], [-119, -138], [-120, -138],
                  [-100, -125], [-79, -121], [12, -79]])


def grid(history, n=LAST):
    keys = ('tick', 'site', 'ix', 'iz', 'height', 'particles')
    x = np.array([[float(v[k]) for k in keys] for v in history])
    check(x.shape == (n*len(SITES), len(keys)) and np.isfinite(x).all(), 'Incomplete cell history')
    t = x.reshape(n, len(SITES), -1)
    check(np.all(t[:, :, 0] == np.arange(1, n+1)[:, None]) and
          np.all(t[:, :, 1] == np.arange(len(SITES))[None]) and
          np.all(t[:, :, 2:4] == SITES[None]) and
          np.all(t[:, :, 5] == t[:, :1, 5]), 'Shifted terrain or sample clock')
    return 1000.*t[:, :, 4]


def change(trace, entry):
    check(2 <= entry <= len(trace) and np.isfinite(trace).all(), 'Missing entry history')
    target = trace[:entry-1]
    high = np.flatnonzero(target > 10.)
    return int(high[0]+1) if len(high) else None


def episode(parent, folder, key, entry):
    info, impacts, _ = record(parent, folder, key, entry)
    previous = folder.parents[2]/'wheels'/folder.parent.name/folder.name
    same = identical(previous, folder, key)
    info.update(same_wheel_repeat=all(same.values()))
    terrain = grid(rows(folder, key, 'terrain'))
    command = rows(folder, key, 'exec')
    particles = rows(folder, key, 'loose')
    cols = ('tick', 'x', 'y', 'z', 'particle', 'radius', 'mass')
    q = np.asarray([[float(p[k]) for k in cols] for p in particles]).reshape(-1, len(cols))
    check(np.isfinite(q).all() and ((q[:, 0] >= 1) & (q[:, 0] <= LAST) &
          (q[:, 5] > 0.) & (q[:, 6] > 0.)).all(), 'Invalid loose particle')
    r = entry['sections']['haul'] if 'sections' in entry else entry
    start, end = r['legs'][0]['start_tick'], r['legs'][1]['start_tick']
    overview = []
    for j, (i, k) in enumerate(SITES):
        series = terrain[:, j]
        early = change(series, end)
        onset = change(series, len(series))
        x, z = i/10., k/10.
        data = dict(original=info['original'], exact=info['exact'], site=j, x=x, z=z,
                    initial_mm=float(series[0]), reverse_tick=start, reverse_mm=float(series[start-1]),
                    entry_tick=end, entry_mm=float(series[end-1]), max_pre_mm=float(series[:end-1].max()),
                    before_entry_tick=early, raised_tick=onset, stage=None,
                    max_mm=float(series.max()), dx_lip_m=None, dz_lip_m=None, prior_grain_tick=None,
                    prior_grain_id=None, prior_distance_m=None, prior_y_m=None)
        if onset is not None:
            row = command[onset]
            check(int(row['tick']) == onset, 'Missing prior-stage alignment')
            data.update(stage=row['stage'], dx_lip_m=x-float(row['lip_x']), dz_lip_m=z-float(row['lip_z']))
            # The last nearby appearance prior to the rise, within 0.12 m
            # horizontally and 0.20 m vertically. Do not infer mass identity.
            near = np.hypot(q[:, 1]-x, q[:, 3]-z)
            mask = (q[:, 0] >= onset-50) & (q[:, 0] < onset) & (q[:, 2] <= .20) & (near <= .12)
            if mask.any():
                last = int(q[mask, 0].max())
                closest = int(np.argmin(np.where(mask & (q[:, 0] == last), near, np.inf)))
                data.update(prior_grain_tick=last, prior_grain_id=int(q[closest, 4]),
                            prior_distance_m=float(near[closest]), prior_y_m=float(q[closest, 2]))
        overview.append(data)
    geometry = rows(folder, key, 'geometry')
    for item in impacts:
        contact = max((p for p in geometry if int(p['tick']) == item['tick'] and
                       int(p['wheel']) == item['wheel']), key=lambda p:float(p['normal_n']))
        x, z = float(contact['x']), float(contact['z'])
        distance = np.linalg.norm(SITES*.10-np.array([x,z]), axis=1)
        site = int(distance.argmin())
        onset = overview[site]['raised_tick']
        item.update(contact_x=x, contact_z=z, site=site, distance_m=float(distance[site]),
                    before_mm=float(terrain[item['tick']-2, site]), entry_mm=overview[site]['entry_mm'],
                    raised_tick=onset if onset is not None and onset < item['tick'] else None,
                    exact=info['exact'])
    return info, overview, impacts


def report(root, nominal, target):
    all_sites, impacts, results = [], [], []
    for parent, folder, actor, keys in groups(root, nominal, history=True):
        scores = read(folder/'evaluation.json')
        check(set(keys) == set(scores), 'Missing terrain trial')
        for k in keys:
            info, views, events = episode(parent, folder, k, scores[k])
            all_sites.extend(views)
            impacts.extend(events)
            results.append(info)
    target.mkdir(parents=True, exist_ok=False)
    write(target/'summary.json', dict(n=len(results), matched=sum(s['exact'] for s in results),
          matched_wheels=sum(s['same_wheel_repeat'] for s in results)))
    csv_rows(target/'episodes.csv', results)
    csv_rows(target/'impacts.csv', impacts)
    csv_rows(target/'sites.csv', all_sites)


if __name__ == '__main__':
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
        groups(args.root, args.nominal, create=True, history=True)
    elif args.run:
        execute(args.root, args.nominal, args.run, args.domain, history=True)
    else:
        report(args.root, args.nominal, args.report)
