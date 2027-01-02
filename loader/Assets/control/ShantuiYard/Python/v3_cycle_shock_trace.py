"""Test the order of accepted speed changes and measured motion near a lift peak.

This post-plan check follows the two local groups with a common 0.25 base.
It never recodes a failure or changes the set used for the primary comparison.
All timing is in 100 Hz physical ticks, including the pre-command state at k.
"""
import argparse
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from v3_cycle_archive import open_prefix
from v3_cycle_factor import first_shift
from v3_cycle_material import _trial
from v3_cycle_replay import load
from v3_cycle_run import digest
from v3_cycle_shock import ANCHOR
from v3_cycle_train import record_once
from v3_dataset import check

MODES = ('steady', 'shock')
WEIGH = ('weigh_tick', 'estimate_kg', 'minimum_bucket_kg', 'payload_kg')
LATENCY = 100
SPEED = .01
FLAGS = ('equal_weigh', 'state_history', 'loaded', 'isolated', 'before_peak', 'response')


def chronology(a, b, weights, peak):
    """Compare time on the task clock only, without reprojecting the changed path."""
    first = first_shift(a, b)
    k, receipt = first['action_tick'], first['command_tick']
    x, y = weights
    equal = all(x.get(f) is not None and x[f] == y.get(f) for f in WEIGH)
    weighed = bool(k is not None and equal and 0 < weights[0]['weigh_tick'] <= k)
    load = bool(k is not None and all(t['obs'][k//5, 119] == 1. for t in (a, b)))
    same = bool(receipt is not None and all(
        len(a[f]) > receipt and len(b[f]) > receipt and
        np.array_equal(a[f][:receipt+1], b[f][:receipt+1]) for f in ('force', 'pose')))
    axes = np.flatnonzero(a['cmd'][receipt] != b['cmd'][receipt]).tolist() if receipt is not None else []
    request = [2.*float(t['action'][k//5, 0]) for t in (a, b)] if k is not None else None
    accepted = [float(t['cmd'][receipt, 0]) for t in (a, b)] if receipt is not None else None
    isolated = bool(first['speed_first'] and same and load and weighed and axes == [0] and
                    k <= receipt < k+5 and abs(request[1]) < abs(request[0]) and
                    abs(accepted[1]) < abs(accepted[0]))
    before = bool(isolated and peak is not None and receipt < peak)
    out = dict(first=first, receipt_axes=axes, request_mps=request, accepted_mps=accepted,
               equal_weigh=equal, state_history=same, loaded=load, isolated=isolated,
               before_peak=before, peak=peak, start=None, stop=None, observed=None,
               at_response=None, response=False, max_drop_mps=None)
    if not before:
        return out
    # The physical measurement at receipt precedes its new command. Never
    # credit that sample or samples at or after the untreated peak.
    start = receipt + 1
    stop = min(peak, start+LATENCY, len(a['pose']), len(b['pose']))
    out.update(start=start, stop=stop)
    if start >= stop:
        return out
    v, w = (t['pose'][start:stop, 1] for t in (a, b))
    diff = np.abs(v) - np.abs(w)
    check(np.isfinite(diff).all(), 'Missing physical speed')
    out['max_drop_mps'] = float(diff.max())
    matches = np.flatnonzero(diff >= SPEED)
    if len(matches):
        i = int(matches[0])
        out.update(observed=start+i, at_response=[float(v[i]), float(w[i])], response=True)
    return out


def one(job):
    folder, plan, key, record = job
    data, mass = [], []
    for mode in MODES:
        group = (folder.parent/'shantui-v3-phase4'/plan['reused'][mode]
                 if key == ANCHOR and mode != 'steady' else folder/mode)
        evidence = record['modes'][mode]
        result = load(group/'evaluation.json')[key]
        check(digest(group/(key+'.index.json')) == evidence['archive'] and
              digest(group/'evaluation.json') == load(group/'verified.json')['results'],
              'Changed source evidence')
        with open_prefix(group, key) as prefix:
            stream = _trial(prefix)
        check(stream['identity'] == (plan['nominal'], plan['models'][mode], -1) and
              result['actor'] == plan['models'][mode] and result['name'] == key,
              'Different intervention')
        data.append(stream)
        mass.append({k: result['physical'].get(k) for k in WEIGH})
    peak = record['modes']['steady']['force'].get('peak_tick')
    original = record['shifts']['steady_shock']
    out = chronology(*data, mass, peak)
    check(all(original[k] == v for k, v in out['first'].items()) and
          (not out['isolated'] or original['gain_at_action'] > 0.), 'Inconsistent history')
    return key, dict(out, mass=mass)


def run(root, jobs):
    plan = load(root/'plan.json')
    report = load(root/'report.json')
    check(report['plan'] == digest(root/'plan.json') and len(plan['local']) == 12 and
          set(plan['local']) == set(report['cases']) and ANCHOR not in plan['local'] and jobs > 0,
          'Invalid local comparison')
    todo = [(root, plan, key, row) for key, row in sorted(report['cases'].items())]
    todo.append((root, plan, ANCHOR, report['anchor']))
    with ProcessPoolExecutor(max_workers=jobs) as pool:
        rows = dict(pool.map(one, todo))
    anchor = rows.pop(ANCHOR)
    counts = {k: sum(row[k] for row in rows.values()) for k in FLAGS}
    record_once(root/'chronology.json', dict(source=digest(Path(__file__)), report=digest(root/'report.json'),
                speed_mps=SPEED, latency_ticks=LATENCY, cases=rows, counts=counts, anchor=anchor))
    print('Local pairs', counts, 'anchor', {k: anchor[k] for k in FLAGS})


if __name__ == '__main__':
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('root', type=Path)
    ap.add_argument('--jobs', type=int, default=2)
    run(**vars(ap.parse_args()))
