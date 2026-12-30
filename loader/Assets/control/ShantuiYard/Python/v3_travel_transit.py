"""Direction-specific travel time and common-distance errors against LPV.

The first and last metre use first crossing in the pre-action path signal.
Times include locks and standstill checks. Compare only jointly accepted
runs for duration, and every mutually reached distance for tracking.
"""
import argparse
from collections import defaultdict
import json
from pathlib import Path

import numpy as np

from v3_collect import write
from v3_trace import check
from v3_travel_report import by_direction, csv_rows, read
from v3_travel_run import digest, source, YARD

PARTS = ('first_m', 'interior', 'last_m')


def segments(progress, length):
    """Half-open windows. Small backwards changes cannot double-count time."""
    data = np.asarray(progress)
    check(data.ndim == 1 and len(data) and np.isfinite(data).all() and
          length > 2. and data[0] < .1 and data.max() >= length-1., 'Missing loaded path')
    crossings = [int(np.argmax(data >= value)) for value in (1., length-1.)]
    start, end = crossings
    check(0 < start < end < len(data), 'Incomplete transit intervals')
    return start, end-start, len(data)-end


def times(folder, name, record):
    rows = []
    first, last = record['t0'], record['t1']
    with (folder/(name+'.obs.jsonl')).open() as stream:
        for i, line in enumerate(stream):
            if i > last:
                break
            if i >= first:
                raw = json.loads(line)
                check(raw['tick'] == i, 'Missing travel timestamp')
                rows.append(raw['path_pre'])
    offset = 0
    details = []
    for leg in record['legs']:
        check(first+offset == leg['start_tick'], 'Non-contiguous transit')
        section = rows[offset:offset+leg['steps']]
        length = leg['length_m']
        check(all(bool(v['forward']) == leg['forward'] and abs(v['length']-length) < 1.e-6
                  for v in section), 'Changed reference')
        detail = segments([v['s'] for v in section], length)
        details.append(dict(zip(PARTS, detail)))
        offset += leg['steps']
    check(offset == len(rows) == last+1-first == record['steps'], 'Lost stop or lock interval')
    return details


def compare(a_folder, b_folder, a, b, group):
    shared = by_direction(a, b)
    ledger = []
    durations = defaultdict(list)
    for name, proposal in a.items():
        ref = b[name]
        check(dict(proposal['spec'], mode='lpv') == ref['spec'], 'Unmatched reference')
        if proposal['spec']['course'] != 'haul' or not (proposal['passed'] and ref['passed']):
            continue
        parts = [times(f, name, row) for f, row in ((a_folder, proposal), (b_folder, ref))]
        for j, leg in enumerate(proposal['legs']):
            direction = 'loaded_forward' if leg['forward'] else 'loaded_reverse'
            record = dict(group=group, case=name, direction=direction, program=proposal['spec']['program'],
                          fixture=proposal['spec']['fixture'], height=proposal['spec']['height'],
                          same_prefix=(proposal['prefix_sha256'] == ref['prefix_sha256'] and
                                       proposal['t0'] == ref['t0']))
            pair = np.array([[s[j][k] for k in PARTS] for s in parts])
            durations[direction].append(pair)
            for label, series in zip(('policy', 'lpv'), pair):
                record.update({label+'_'+key+'_steps': int(u) for key, u in zip(PARTS, series)})
            ledger.append(record)
    for label, v in shared.items():
        x, y = v['joint_time_s']
        v['time_increase_pct'] = (100.*(x/y-1.) if y else None)
        v['rmse_change_mm'] = (1000.*(v['rmse_m'][0]-v['rmse_m'][1]) if v['bins'] else None)
        if label.startswith('loaded') and v['joint_legs']:
            data = np.asarray(durations[label])
            check(data.shape == (v['joint_legs'], 2, len(PARTS)) and
                  np.allclose(data.sum((0, 2))*.01, [x, y], rtol=0., atol=1.e-8), 'Unaccounted travel')
            v['segments_s'] = {key: (pair*.01).tolist() for key, pair in zip(PARTS, data.sum(0).T)}
            v['individual_time_increase_pct'] = (100.*(data.sum(2)[:, 0]/data.sum(2)[:, 1]-1.)).tolist()
    return shared, ledger


def report(root, nominal, output):
    from v3_travel_suite import verify
    verify(root)
    ledgers = {}
    for label in ('policy', 'lpv'):
        folder = root/'validation'/label
        design = json.loads((folder/'protocol.json').read_text())
        check(design['code'] == source(YARD) and design['nominal_sha256'] == digest(nominal),
              'Changed travel configuration')
        _, ledgers[label] = read(folder, design['trials'], design['role'])
    summary, rows = compare(root/'validation/policy', root/'validation/lpv',
                            ledgers['policy'], ledgers['lpv'], 'validation')
    output.mkdir(parents=True, exist_ok=False)
    write(output/'summary.json', summary)
    csv_rows(output/'loaded.csv', rows)


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    for name in ('root', 'nominal', 'output'):
        cli.add_argument(name, type=Path)
    args = cli.parse_args()
    report(args.root, args.nominal, args.output)
