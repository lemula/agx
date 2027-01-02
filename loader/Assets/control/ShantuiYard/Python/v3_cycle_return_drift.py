"""Post hoc check of movement with nearly stationary driveline at a reverse path end.

The screening function sees only a trailing window of the 160 normalized
inputs. Measured stage, rear-axle truth, terminal fault and payload are read
only for stratification and grading. No signal is sent to the controller.
"""
import argparse
import csv
import json
from concurrent.futures import ProcessPoolExecutor
from math import hypot, isfinite
from pathlib import Path

import numpy as np

from v3_cycle_archive import open_prefix
from v3_cycle_courses import SEEDS
from v3_cycle_replay import file, load
from v3_cycle_run import digest
from v3_cycle_testbench import grid
from v3_cycle_tip_drift import berth_displacement
from v3_cycle_train import record_once
from v3_cycle_weighing import sample
from v3_dataset import check


WINDOW = 6
SPEED = .005
MIN_MM = 5.


def candidates(x):
    """End indices and inferred rear-axle displacement, on the 20 Hz policy clock.

    Require seven consecutive valid near-zero wheel, estimated and last
    acknowledged speed readings. A displacement uses exactly six intervals.
    No position, velocity or stage from the grading stream enters this test.
    """
    idx, delta = berth_displacement(x)
    check(np.isin(x[:, [75, 126, 152]], [0., 1.]).all(), 'Invalid guidance or speed masks')
    valid = ((x[:, 75] == 1) & (x[:, 69] == -1) & (x[:, 68] >= 0) & (30.*x[:, 68] < .001)
             & (x[:, 126] == 1.) & (x[:, 152] == 1.)
             & (1.5*abs(x[:, 76]) < SPEED) & (1.5*abs(x[:, 77]) < SPEED)
             & (2.*abs(x[:, 122]) < SPEED))
    keep = valid[idx[:, None]-np.arange(WINDOW+1)].all(axis=1)
    return idx[keep], np.linalg.norm(delta[keep], axis=1)


def grade(points):
    """Each tuple is (ending tick, observed mm, physical mm). Do not extrapolate absent windows."""
    if not points:
        return dict(windows=0)
    a = np.asarray(points, dtype=float)
    check(a.ndim == 2 and a.shape[1] == 3 and np.isfinite(a).all()
          and np.all(np.diff(a[:, 0]) > 0) and np.all(a[:, 0] % 5 == 0)
          and np.all(a[:, 0] >= 30) and np.all(a[:, 1:] >= 0.), 'Invalid matched displacements')
    ticks, observed, physical = a.T
    pos, real = observed >= MIN_MM, physical >= MIN_MM

    def first(mask):
        return int(ticks[mask][0]) if np.any(mask) else None

    return dict(windows=len(a), first_eligible=int(ticks[0]), last_eligible=int(ticks[-1]),
                above=int(pos.sum()), physical=int(real.sum()), both=int((pos & real).sum()),
                first_signal=first(pos), first_physical=first(real), peak_mm=float(observed.max()),
                physical_peak_mm=float(physical.max()), error_mm=float(abs(observed-physical).max()))


def terminal(frame, truth, exe):
    """Separate end-distance violations from the alternative hinge threshold."""
    cmd = frame['cmd']
    if cmd.get('reason') != 'Travel overshoot or excessive hinge':
        return None
    m, path = frame['obs'], frame['path_pre']
    u, v = path['goal'][:2]
    distance = 1000.*hypot(m['x']-u, m['y']-v)
    remaining = path['length']-path['s']
    observed = remaining < .001 and distance > 180.
    hinge = abs(m['gamma']) > .414
    check((observed or hinge) and cmd['hold'] and exe['accepted'] == '0'
          and int(truth['tick']) == frame['tick'] == int(exe['tick']), 'Unexplained travel fault')
    return dict(tick=frame['tick'], stage=frame['stage_pre'], gamma_rad=m['gamma'], hinge=hinge,
                remaining_m=remaining, beyond=observed, distance_mm=distance,
                truth_mm=1000.*hypot(float(truth['x'])-u, float(truth['y'])-v),
                estimated_mps=m['speed'], wheel_mps=float(exe['wheel_speed']), body_mps=float(exe['speed']))


def coverage(n, count, ticks, row):
    """A rejected final sensor frame has no corresponding policy decision."""
    check(n > 0 and (count == n+1 or (count == n and not row['passed'] and
          row['physical']['final'] == 'Fault' and 'sensor frame rejected' in row['reason'])),
          'Truncated observation')
    check(np.array_equal(ticks, np.arange(0, count, 5)), 'Missing shadow time')
    return count == n+1


def audit(folder, key, row):
    proto = load(folder/'protocol.json')
    check(proto['actor'] == row['actor'] and row['actor'] and row['name'] == key
          and proto['trials'][key] == row['spec'] and row['physical']['lpv_solves'] == 0,
          'Unmatched trajectory')
    n = row['ticks']
    with open_prefix(folder, key) as base:
        with np.load(file(base, 'shadow.npz'), allow_pickle=False) as z:
            ticks = z['tick']
            check(str(z['actor_sha256']) == row['actor'] and len(ticks) == len(z['observation']),
                  'Missing or changed shadow inputs')
            # Exclude a proposal at the fault/success boundary itself.
            idx, movement = candidates(z['observation'][ticks < n])
            all_ticks, ticks = ticks, ticks[idx]
        with file(base, 'csv').open() as f:
            truth = {int(v['tick']): v for v in csv.DictReader(f)}
        frames = {}
        need = {int(k)-j for k in ticks for j in range(0, 31, 5)}
        count = 0
        with file(base, 'obs.jsonl').open() as f:
            for i, line in enumerate(f):
                count += 1
                if i in need or i == n:
                    q = json.loads(line)
                    check(q['tick'] == i, 'Changed observation clock')
                    frames[i] = q
        end = coverage(n, count, all_ticks, row)
        check(need.issubset(frames), 'Missing measurement window')
        reason = frames[n]['cmd'].get('reason') if end else None
        fault = None
        if reason == 'Travel overshoot or excessive hinge':
            with file(base, 'exec.csv').open() as f:
                last = next(q for q in csv.DictReader(f) if int(q['tick']) == n)
            fault = terminal(frames[n], truth[n], last)
            check(fault is not None and not row['passed'], 'Fault missing from terminal receipt')
        check('Travel overshoot or excessive hinge' not in row['reason'] or fault is not None,
              'Missing raw terminal reason')
    groups = {'return': [], 'other': []}
    for k, mm in zip(ticks, movement):
        k = int(k)
        # Receiver frame must be fixed before using it as an inertial reference.
        window = [frames[k-j] for j in range(0, 31, 5)]
        check(len({q['supervisor']['dock_y'] for q in window}) == 1, 'Moving reference')
        band = 'return' if all(q['stage_pre'] == 'ReturnPark' for q in window) else 'other'
        a, b = truth[k], truth[k-30]
        actual = 1000.*hypot(float(a['x'])-float(b['x']), float(a['y'])-float(b['y']))
        check(isfinite(actual), 'Non-finite physical position')
        groups[band].append((k, mm, actual))
    return dict(ticks=n, passed=row['passed'], actor=row['actor'], goal=row['drive']['goal'],
                index=digest(folder/(key+'.index.json')), fault=fault, mass=sample(row),
                estimate_stop=reason == 'Insufficient load from lift-force estimate',
                terminal_seen=end,
                observed_return=bool(row['physical']['stage_steps'].get('ReturnPark', 0)),
                windows={label: grade(items) for label, items in groups.items()})


def work(entry):
    label, folder, key, r, parent = entry
    return label+'/'+key, dict(audit(folder, key, r), source=str(folder.relative_to(parent)))


def software():
    return {name: digest(Path(__file__).with_name(name+'.py')) for name in
            ('v3_cycle_return_drift', 'v3_cycle_tip_drift', 'v3_cycle_weighing')}


def jobs(root, book, nominal, deployment):
    if not deployment:
        for s in SEEDS:
            p = root/'neutral'/str(s)/'save03'
            check(load(p/'replication.json')['exact'], 'Missing A3 replication')
            a = root/'neutral'/load(p/'update.json')['training']
            b = book/load(book/str(s)/'adaptive/save03/step.json')['train']
            left = load(a/'evaluation.json')
            right = load(b/'evaluation.json')
            check(len(left) == 16 and left.keys() == right.keys(), 'Incomplete L3 cohort')
            for k, r in left.items():
                check(r['spec'] == right[k]['spec'] and r['spec']['medium'] in ('rock', 'sand')
                      and r['spec']['sample'] is not None, 'Different L3 tasks')
                yield 'A3'+str(s), a, k, r, root
                yield 'adaptive'+str(s), b, k, right[k], root
    else:
        panel, _ = grid(book, root/'confirm', nominal)
        for arm, rows in panel.items():
            if arm != 'reference':
                for k, r in rows.items():
                    yield arm, root/'confirm'/k[:2]/arm, k, r, root


def report(book, nominal, deployment, output, workers):
    root = book.parent
    source = root/'return-known-v2.json'
    if deployment:
        check(load(source)['software'] == software(), 'Changed diagnostic after known cohort')
    else:
        check(not (root/'confirm').exists() and output == source, 'Known check must precede deployment')
    tasks = list(jobs(root, book, nominal, deployment))
    with ProcessPoolExecutor(workers) as pool:
        cases = dict(pool.map(work, tasks))
    check(len(cases) == len(tasks) == (440 if deployment else 96), 'Missing drift cases')
    record_once(output, dict(cases=cases, software=software(), earlier=digest(source) if deployment else None,
                             scope='primary' if deployment else 'known L3', lag_ms=300,
                             speed_mps=SPEED, movement_mm=MIN_MM))
    for label in ('return', 'other'):
        n = [v['windows'][label] for v in cases.values()]
        print(label, 'eligible', sum(x['windows'] > 0 for x in n), 'above',
              sum(bool(x.get('above')) for x in n), 'physical', sum(bool(x.get('physical')) for x in n))


if __name__ == '__main__':
    ap = argparse.ArgumentParser(description=__doc__)
    for key in ('book', 'nominal', 'output'):
        ap.add_argument(key, type=Path)
    ap.add_argument('--deployment', action='store_true')
    ap.add_argument('--jobs', type=int, default=4)
    opt = ap.parse_args()
    report(opt.book, opt.nominal, opt.deployment, opt.output, opt.jobs)
