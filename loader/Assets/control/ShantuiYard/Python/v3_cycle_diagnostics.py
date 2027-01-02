"""Rebuild secondary metrics and a flat data table from a sealed physical panel.

Every assignment stays in the table. An absent measurement is a blank cell,
never a substituted zero. Use v3_cycle_testbench.summarize for primary claims.
"""
import argparse
from concurrent.futures import ProcessPoolExecutor
import csv
import io
from pathlib import Path

from v3_cycle_design import MARK, SEEDS
from v3_cycle_distance import compare, evaluate
from v3_cycle_leakage import analyze
from v3_cycle_run import digest, identity
from v3_cycle_testbench import grid, group
from v3_cycle_train import record_once
from v3_dataset import check


def flat(label, cluster, report, limit):
    spec, p, native = report['spec'], report['physical'], report['native']
    drive = report['drive'] or {}
    goal = drive.get('goal') or {}
    ok = report['passed']
    check(report['scope'] == 'full' and spec['sample'] is None and
          (not ok or (report['kg'] and report['seconds'] < limit)), 'Invalid score')
    row = dict(arm=label, cluster=cluster, template=report['name'], actor_sha256=report['actor'],
               program=spec['program'], medium=spec['medium'], scale=spec['height'],
               sensor_seed=spec['seed'], passed=int(ok), reason=report['reason'],
               terminal=p['final'], unity=report['unity'], exit_ok=int(report['exit_ok']),
               ticks=report['ticks'], actual_seconds=report['seconds'], measured_kg=report['kg'],
               charged_seconds=report['seconds'] if ok else limit, credited_kg=report['kg'] if ok else 0.)
    for data, keys in [
        (p, ('weighed', 'tipped', 'parked', 'cut_pass', 'contact_tick', 'weigh_tick', 'reverse_tick',
             'exit_bound', 'payload_kg', 'minimum_bucket_kg', 'estimate_kg', 'receipt_gain_kg',
             'residual_kg', 'particles_kg', 'lift_mm', 'curl_mm', 'carry_steps', 'lift_tick',
             'empty_lift_mm', 'empty_curl_mm', 'native_lip_peak_m', 'rear_peak_m',
             'lpv_solves', 'hits', 'peak_overload_ticks')),
        (native, ('native_1n', 'penetration_peak_n', 'contact_peak_n')),
        (drive, ('lock', 'upper_outside', 'combined_outside', 'with_motor_outside', 'motor_limit_any')),
        (report['material'], ('site', 'density', 'friction_deg', 'cohesion_pa'))]:
        for key in keys:
            row[key] = data.get(key)
    for name in ('first', 'low', 'high', 'last'):
        row['goal_'+name+'_m'] = goal.get(name)
    return row


def table(panel, plan, path):
    rows = [flat(label, plan['cluster'][name], panel[label][name], plan['max_ticks']*.01)
            for label in plan['methods'] for name in plan['planned']]
    check(len(rows) == len(plan['methods'])*len(plan['planned']), 'Truncated panel')
    stream = io.StringIO(newline='')
    writer = csv.DictWriter(stream, list(rows[0]))
    writer.writeheader()
    writer.writerows(rows)
    data = stream.getvalue().encode('utf-8')
    if path.exists():
        check(path.read_bytes() == data, 'Changed or incomplete flat data table')
        return
    with path.open('xb') as output:
        output.write(data)


def material_pairs(plan, path, label, a, b):
    """Within station/pose only. Preserve the same direction (candidate minus sand)."""
    result = {}
    for name, c in plan['cluster'].items():
        if plan['planned'][name]['medium'] != a:
            continue
        peer = c+MARK[b]
        other = plan['planned'][peer]
        check(a != b and c not in result and plan['cluster'][peer] == c and
              other == dict(plan['planned'][name], medium=b), 'Unmatched material pair')
        folder = path/name[:2]/label
        result[c] = (folder/name, folder/peer)
    check(set(result) == set(plan['cluster'].values()), 'Missing material pairs')
    return result


def _response(task):
    a, b, label, pairs = task
    return f'{label}-{b}-vs-{a}', analyze(pairs, bootstrap=10000)


def response(plan, path, out, jobs):
    # Include B0 for a longer equal-command window. Policy differences
    # after the first differing receipt are explicitly closed-loop effects.
    arms = ['reference', 'frozen']+['adaptive'+str(s) for s in SEEDS]
    tasks = [('sand', b, label, material_pairs(plan, path, label, 'sand', b))
             for label in arms for b in MARK if b != 'sand']
    with ProcessPoolExecutor(max_workers=jobs) as pool:
        for key, result in pool.map(_response, tasks):
            record_once(out/(key+'.json'), result)
            p = result['leakage']
            print('Material', key, p['identical_input_pairs'], '/', p['prefix_pairs'], flush=True)


def _distance(task):
    label, folder, name = task
    return label, name, evaluate(folder/name)


def distance(panel, plan, path, out, jobs):
    traces = {label:{} for label in plan['methods']}
    todo = [(label, path/name[:2]/label, name) for label in traces for name in plan['planned']]
    with ProcessPoolExecutor(max_workers=jobs) as pool:
        for label, name, result in pool.map(_distance, todo):
            r = panel[label][name]
            check(result['actor'] == r['actor'] and result['spec'] == r['spec'] and
                  result['unity'] == r['unity'] and result['role'] == 'test', 'Unrelated path record')
            traces[label][name] = result
    record_once(out/'traces.json', traces)
    for subset, names in {**plan['groups'], 'all':list(plan['planned'])}.items():
        cluster = {n:plan['cluster'][n] for n in names}
        for baseline in ('reference', 'prior', 'frozen', 'fixed', 'scalar'):
            result = compare(group(traces, baseline, names), group(traces, 'adaptive', names),
                             bootstrap=10000, seed=4105, cluster=cluster)
            key = f'{subset}-adaptive-vs-{baseline}'
            record_once(out/(key+'.json'), result)
            print('Distance', key, result['design']['matched_pairs'], flush=True)


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('book', type=Path)
    cli.add_argument('panel', type=Path)
    cli.add_argument('nominal', type=Path)
    cli.add_argument('out', type=Path)
    cli.add_argument('--jobs', type=int, default=4)
    cli.add_argument('--analysis', choices=('table', 'distance', 'response'), nargs='+',
                     default=('table', 'distance', 'response'))
    args = cli.parse_args()
    check(args.jobs > 0, 'Choose positive job count')
    panel, plan = grid(args.book, args.panel, args.nominal)
    args.out.mkdir(parents=True, exist_ok=True)
    proof = dict(seal=digest(args.panel/'sealed.json'), source=identity(),
                 links=[digest(args.panel/g['part']/g['arm']/'link.json') for g in plan['sequence']])
    record_once(args.out/'panel.json', proof)
    for name in args.analysis:
        if name == 'table':
            table(panel, plan, args.out/'rollouts.csv')
            continue
        dest = args.out/name
        dest.mkdir(exist_ok=True)
        if name == 'distance':
            distance(panel, plan, args.panel, dest, args.jobs)
        else:
            response(plan, args.panel, dest, args.jobs)


if __name__ == '__main__':
    main()
