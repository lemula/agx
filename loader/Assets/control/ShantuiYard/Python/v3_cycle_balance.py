"""Post hoc, exact additive accounting of the paired difference of delivery rates.

These terms are identities, not causal effects of success, mass or duration.
A singleton reference contributes once per assigned template. Its comparison
weight is split equally across the candidate seeds, never new independent data.
"""
import argparse
from math import fsum, isclose
from pathlib import Path

from v3_cycle_design import SEEDS
from v3_cycle_replay import load
from v3_cycle_run import digest
from v3_cycle_testbench import grid
from v3_cycle_train import record_once
from v3_dataset import check


CELLS = ('both_passed', 'base_only', 'candidate_only', 'both_failed')


def cost(row):
    if not row['passed']:
        return 0., 155.
    check(row['kg'] > 0. and 0. < row['seconds'] < 155. and row['exit_ok'] and
          row['physical']['pass'], 'Ineligible delivery')
    return row['kg'], row['seconds']


def resolution(row):
    """Describe a single nonpass. Physical rejection takes precedence over shutdown."""
    if row['passed']:
        return 'delivered'
    p = row['physical']
    if p['pass'] and not row['exit_ok']:
        return 'process_only'
    if p.get('weighed') and p.get('estimate_kg') is not None and p['estimate_kg'] < 600.:
        return 'below_estimate'
    return 'other'


def pair(left, right, seed):
    check(left['name'] == right['name'] and left['spec'] == right['spec'] and
          left['scope'] == right['scope'] == 'full', 'Unmatched paired accounting')
    kg0, t0 = cost(left)
    kg1, t1 = cost(right)
    index = (0 if left['passed'] else 2)+(0 if right['passed'] else 1)
    return dict(template=left['name'], seed=seed, medium=left['spec']['medium'], cell=CELLS[index],
                base_exit=resolution(left), candidate_exit=resolution(right),
                base_kg=kg0, candidate_kg=kg1, base_s=t0, candidate_s=t1,
                kg=kg1-kg0, seconds=t1-t0)


def pool(rows):
    return dict(n=len(rows), **{k:fsum(r[k] for r in rows)
                for k in ('kg','seconds','mass_tph','time_tph','total_tph')})


def decomposition(base, trained, expected):
    n = len(trained)
    check(n > 0 and set(base) == set(expected) and
          all(set(arm) == set(expected) for arm in trained.values()), 'Incomplete comparison')
    rows = [pair(base[k], trained[s][k], s) for s in sorted(trained) for k in sorted(expected)]
    check(rows and all(k == r['name'] and r['spec'] == expected[k]
          for data in [base, *trained.values()] for k,r in data.items()), 'Unequal assignment')
    left = fsum(r['base_s'] for r in rows)
    right = fsum(r['candidate_s'] for r in rows)
    q0 = 3.6*fsum(r['base_kg'] for r in rows)/left
    q1 = 3.6*fsum(r['candidate_kg'] for r in rows)/right
    t = (left+right)/2.
    q = (q0+q1)/2.
    for r in rows:
        r['mass_tph'] = 3.6*r['kg']/t
        r['time_tph'] = -q*r['seconds']/t
        r['total_tph'] = r['mass_tph']+r['time_tph']
    cells = {k:pool([r for r in rows if r['cell'] == k]) for k in CELLS}
    discordant = [r for r in rows if r['cell'] in ('base_only','candidate_only')]
    events = {z:pool([r for r in discordant if z in (r['base_exit'], r['candidate_exit'])])
              for z in ('process_only','below_estimate','other')}
    totals = pool(rows)
    check(isclose(totals['total_tph'],q1-q0,abs_tol=1.e-10) and
          sum(r['n'] for r in events.values()) == len(discordant), 'Nonadditive accounting')
    return dict(base_rate=q0, candidate_rate=q1, base_trials=len(base), seeds=sorted(trained),
                common_seconds=t, middle_rate=q, by_pair=rows, cells=cells, events=events, total=totals)


def analyze(book, directory, nominal, dest):
    panel, plan = grid(book, directory, nominal)
    result = dict(source=digest(directory/'sealed.json'), code=digest(Path(__file__)),
                  status='Post hoc identity. Classified after observing outcomes. No trial is reclassified.',
                  direction='Trained minus comparison. Rates in t/h. Duplicate reference weights only.',
                  data={})
    for split in ('unseen','familiar','all'):
        keys = plan['planned'] if split == 'all' else plan['groups'][split]
        tasks = {k:plan['planned'][k] for k in keys}
        def subset(label):
            return {k:panel[label][k] for k in tasks}
        candidate = {str(s):subset('adaptive'+str(s)) for s in SEEDS}
        for label in ('frozen','reference','prior'):
            title = split+'-adaptive-vs-'+label
            src = book.parent/'contrasts'/(title+'.json')
            score = load(src)
            parts = decomposition(subset(label), candidate, tasks)
            check({k:v['n'] for k,v in parts['cells'].items()} == score['cells'] and
                  isclose(score['paired']['qeff_diff_tph']['point'], parts['total']['total_tph'],
                          abs_tol=1.e-10), 'Original score mismatch')
            result['data'][title] = dict(parts, previous=digest(src))
            print(title, {k:round(v['total_tph'],5) for k,v in parts['cells'].items()})
    record_once(dest, result)


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    for arg in ('book','directory','nominal','dest'):
        cli.add_argument(arg,type=Path)
    opts = cli.parse_args()
    analyze(opts.book, opts.directory, opts.nominal, opts.dest)
