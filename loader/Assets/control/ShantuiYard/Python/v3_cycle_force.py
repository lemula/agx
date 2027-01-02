"""Audit bilateral lift-force saturation using only completed execution traces.

These force limits are distinct from the drive intervention and overload clocks.
The four-channel setpoint seen before a state is the preceding accepted command.
"""
import argparse
from concurrent.futures import ProcessPoolExecutor
import csv
import json
from pathlib import Path

import numpy as np

from v3_cycle_archive import open_prefix
from v3_cycle_factor import LABELS, checked, paths, verify_lesion
from v3_cycle_design import artifact
from v3_cycle_replay import file, load
from v3_cycle_run import digest
from v3_cycle_testbench import grid, signature, verify_part
from v3_cycle_train import record_once
from v3_dataset import check
from v3_travel_capacity import LIFT_FORCE, force_mask, runs
from shantui_yard.v3_geometry import LegCursor


def measure(t, stroke, commands, force, speed):
    check(len(t) and t[0] > 0 and np.all(np.diff(t) == 1) and len(stroke) == len(t) ==
          len(commands) == len(force) == len(speed) and np.isfinite([stroke, commands, speed]).all(),
          'Missing or discontinuous loaded window')
    limit = force_mask(force)
    both = limit[:, :2].all(1)
    any_lift = limit[:, :2].any(1)
    delta = 1000.*(stroke-.070)
    i = int(np.argmax(abs(delta)))
    episodes = runs(both)
    return dict(steps=len(t), both=int(both.sum()), either=int(any_lift.sum()),
                first_both=int(t[episodes[0][0]]) if episodes else None,
                maximum_continuous_both=int(max((end-start for start, end in episodes), default=0)),
                signed_mm=float(delta[i]), max_abs_mm=float(abs(delta[i])), peak_tick=int(t[i]),
                previous_command_mm=float(1000.*(commands[i]-.070)),
                following_error_mm=float(1000.*(stroke[i]-commands[i])),
                speed_mps=float(speed[i]), both_at_peak=bool(both[i]),
                smaller_absolute_n=float(abs(force[i, :2]).min()),
                over_two_steps=int((abs(delta) > 2.).sum()))


def episode(folder, name, r):
    """Recover the pre-action low-carry interval from the recorded path stream."""
    p = r['physical']
    size = p.get('carry_steps', 0)
    if not size:
        check(p.get('lift_mm') is None, 'Unexpected loaded peak')
        return dict(steps=0, both=None, either=None, max_abs_mm=None)
    with open_prefix(folder, name) as prefix:
        with file(prefix, 'exec.csv').open() as stream:
            rows = list(csv.DictReader(stream))
        with np.load(file(prefix, 'shadow.npz'), allow_pickle=False) as z:
            left = z['observation'][:, 68]*np.float32(30.)
        ticks, low = [], False
        with file(prefix, 'obs.jsonl').open() as stream:
            for j, line in enumerate(stream):
                if j >= r['ticks']:
                    break
                item = json.loads(line)
                stage = item['stage_pre']
                if stage == 'EnterDock':
                    if not j % 5:
                        low = left[j//5] >= 5.
                    elif item['path_pre'].get('geometry') is not None:
                        guide = LegCursor().project(item['obs'], item['path_pre'])
                        check(guide is not None, 'Unverified dock handover')
                        low = np.float32(guide[1])/np.float32(30.)*np.float32(30.) >= 5.
                if stage == 'ExitBay' or (stage == 'EnterDock' and low):
                    ticks.append(j)
    t = np.asarray(ticks, dtype=int)
    check(len(t) == size and len(rows)-1 == r['ticks'], 'Inconsistent loaded interval')
    check(t[0] > 0 and all(int(rows[j]['tick']) == j and rows[j-1]['accepted'] == '1' for j in t),
          'Invalid receipt order')
    selected = [rows[j] for j in t]
    values = np.array([[float(row[k]) for k in ('lift', 'speed', 'left_n', 'right_n', 'curl_n', 'curl')]
                       for row in selected])
    commands = np.array([float(rows[j-1]['lift_cmd']) for j in t])
    result = measure(t, values[:, 0], commands, values[:, 2:5], values[:, 1])
    check(abs(result['max_abs_mm']-p['lift_mm']) < 1.e-7 and result['peak_tick'] == p['lift_tick']
          and abs(float(abs(values[:, 5]-.112).max()*1000.)-p['curl_mm']) < 1.e-7,
          'Loaded-force window disagrees with independent pose audit')
    return result


def _one(task):
    arm, folder, name, row = task
    return arm, name, episode(folder, name, row)


def summarize(book, test, mechanism, high, nominal, out, jobs=4):
    check(jobs > 0, 'Choose a positive number of workers')
    p, key = checked(book, test, mechanism, high, nominal)
    panel, _ = grid(book, test, nominal)
    tasks = [(arm, test/k[:2]/arm, k, row) for arm, cells in panel.items() for k, row in cells.items()]
    for arm in LABELS:
        folder, variant, meta = paths(high, mechanism, arm)
        verify_lesion(artifact(book, arm), variant, meta, key['actors'][arm])
        verify_part(folder, digest(variant), nominal, p['assignment'], role='negative')
        check(signature(folder, p['assignment']) == load(folder/'verified.json'), 'Unverified ablation')
        tasks.extend((arm+'_off', folder, k, r) for k, r in load(folder/'evaluation.json').items())
    entries = {}
    with ProcessPoolExecutor(max_workers=jobs) as pool:
        for label, name, report in pool.map(_one, tasks):
            entries.setdefault(label, {})[name] = report
    record_once(out, dict(lift_limit_n=LIFT_FORCE, tolerance_n=1., traces=entries,
                          high=digest(high/'plan.json'), seal=digest(test/'sealed.json')))


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    for name in ('book', 'test', 'mechanism', 'high', 'nominal', 'out'):
        cli.add_argument(name, type=Path)
    cli.add_argument('--jobs', default=4, type=int)
    a = cli.parse_args()
    summarize(a.book, a.test, a.mechanism, a.high, a.nominal, a.out, a.jobs)
