"""Secondary audits of the locked PPO-minus-frozen comparison.

Keep the published criterion intact. Arithmetic decomposition and leave-one-
out perturbations are descriptive checks, never re-selection of a policy.
"""
import argparse
from itertools import permutations
import math
from pathlib import Path

from v3_cycle_archive import open_prefix
from v3_cycle_contrast import contrast
from v3_cycle_recovery import teardown
from v3_cycle_replay import file
from v3_cycle_run import digest
from v3_cycle_testbench import grid, group
from v3_cycle_train import record_once
from v3_dataset import check

COMPONENTS = ('completion', 'kg_per_success', 'seconds_per_success')


def ledger(rows, limit):
    """Count every assignment once. No measurement is imputed after failure."""
    check(len(rows) and limit > 0., 'Empty ledger')
    accepted = [r for r in rows if r['passed']]
    check(all(0 < r['seconds'] < limit and r['kg'] > 0. and math.isfinite(r['kg'])
              for r in accepted), 'Invalid completion')
    count = len(accepted)
    mass = math.fsum(r['kg'] for r in accepted)
    time = math.fsum(r['seconds'] for r in accepted)
    charge = time + (len(rows)-count)*limit
    return dict(n=len(rows), completion=count/len(rows), kg_per_success=mass/count if count else None,
                seconds_per_success=time/count if count else None, qeff=3.6*mass/charge)


def throughput(v, limit):
    p, m, t = (v[k] for k in COMPONENTS)
    return 3.6*p*m/(p*t+(1.-p)*limit)


def split(a, b, limit):
    """Average all six orders. This is an accounting identity, not mediation."""
    if a['completion'] == 0. or b['completion'] == 0.:
        return None
    result = dict.fromkeys(COMPONENTS, 0.)
    for order in permutations(COMPONENTS):
        v = dict(a)
        for k in order:
            before = throughput(v, limit)
            v[k] = b[k]
            result[k] += (throughput(v, limit)-before)/6.
    check(math.isclose(math.fsum(result.values()), b['qeff']-a['qeff'], abs_tol=1.e-9),
          'Throughput identity failed')
    return result


def physical_only(r, log, limit):
    """Retain the original trial. Is a complete physical result lost to editor cleanup?"""
    if r['passed'] or r['exit_ok'] or not teardown(r, log):
        return False
    p = r['physical']
    return bool(p['final'] == 'Complete' and p['pass'] and p['parked'] and p['tipped']
                and r['kg'] is not None and r['kg'] > 0. and r['kg'] == p['kg']
                and 0 < r['seconds'] < limit and r['ticks'] == p['ticks'])


def review(path, panel, limit):
    flagged = {}
    for arm, cells in panel.items():
        for key, row in cells.items():
            if row['exit_ok']:
                continue
            with open_prefix(path/key[:2]/arm, key) as prefix:
                trace = file(prefix, 'log')
                log = trace.read_bytes()
                flagged[arm+'/'+key] = dict(
                    unity=row['unity'], final=row['physical']['final'], log=digest(trace),
                    shutdown=teardown(row, log), physical_only=physical_only(row, log, limit))
    return flagged


def check_group(panel, plan, names, flagged):
    """The frozen model is evaluated once per template, not once per seed."""
    limit = plan['max_ticks']*.01
    base, candidate = plan['main_comparison']
    a, b = group(panel, base, names), group(panel, candidate, names)
    cluster = {k:plan['cluster'][k] for k in names}
    pose = {k:k[:2] for k in names}
    medium = {k:plan['planned'][k]['medium'] for k in names}
    registered = contrast(a, b, cluster=cluster, max_seconds=limit)
    block = contrast(a, b, cluster=pose, max_seconds=limit)

    def effect(keys, seeds, secondary=False):
        def cell(arm, name):
            row = panel[arm][name]
            if secondary and flagged.get(arm+'/'+name, {}).get('physical_only'):
                # Synthetic score entry, never change the trial, exit status or evidence.
                return dict(passed=True, kg=row['kg'], seconds=row['seconds'])
            return row

        x = ledger([cell(base, k) for k in keys], limit)
        y = ledger([cell(candidate+s, k) for s in seeds for k in keys], limit)
        return dict(base=x, candidate=y, change=y['qeff']-x['qeff'], components=split(x, y, limit))

    seed_ids = sorted(b)
    full = effect(names, seed_ids)
    check(math.isclose(full['change'], registered['paired']['qeff_diff_tph']['point'], abs_tol=1.e-8)
          and full['base']['n'] == len(names), 'Primary contrast mismatch')
    skips = {'seed': {s:effect(names, [t for t in seed_ids if t != s])['change'] for s in seed_ids}}
    for title, labels in [('cluster', cluster), ('height_and_pose', pose), ('medium', medium)]:
        skips[title] = {v:effect([k for k in names if labels[k] != v], seed_ids)['change']
                        for v in sorted(set(labels.values()))}
    return dict(strict=full, physical_shutdown_sensitivity=effect(names, seed_ids, True),
                registered=registered['paired']['qeff_diff_tph'], leave_one_out=skips,
                shared_pose=block['paired']['qeff_diff_tph'], paired_scene_clusters=len(set(cluster.values())),
                shared_pose_clusters=len(set(pose.values())))


def summarize(book, test, nominal, out):
    panel, plan = grid(book, test, nominal)
    flagged = review(test, panel, plan['max_ticks']*.01)
    tables = {k:check_group(panel, plan, keys, flagged) for k, keys in
              {**plan['groups'], 'all':list(plan['planned'])}.items()}
    record_once(out, dict(seal=digest(test/'sealed.json'), exits=flagged, groups=tables))


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    for name in ('book', 'test', 'nominal', 'out'):
        cli.add_argument(name, type=Path)
    a = cli.parse_args()
    summarize(a.book, a.test, a.nominal, a.out)
