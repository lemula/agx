"""Selected-case steering follow-up on the completed fresh-pose PPO panel.

Run only the archived speed, return, joint and reduced-effort policies of
the implicated training seed. The original full-cycle scores and all
safeguards stay in effect. These are deliberately outcome-selected cases.
"""
import argparse
from collections import Counter
from pathlib import Path

import numpy as np

from v3_cycle_effort import register
from v3_cycle_factor import metrics
from v3_cycle_force import episode
from v3_cycle_guard_profile import extract
from v3_cycle_pose_ablation import ARMS, clock, remaining, timing
from v3_cycle_replay import load
from v3_cycle_return_drift import audit
from v3_cycle_run import digest, identity, run_group
from v3_cycle_stress import MODES, weights
from v3_cycle_testbench import pending, signature, verify_cell, verify_part
from v3_cycle_train import record_once
from v3_dataset import check

ADDED = ('speed', 'return', 'joint', 'effort')
SEED = 521
INDEX = 'adaptive'+str(SEED)
SHUFFLE = 673154


def roster(panel, assignments):
    """Include all and only episodes with an inner drive intervention on this panel."""
    check(set(panel) == set(ARMS) and all(set(rows) == set(assignments) for rows in panel.values()),
          'Expected the entire original panel')
    active = []
    for arm, rows in panel.items():
        for key, r in rows.items():
            d = r['drive']
            check(r['spec'] == assignments[key] and r['name'] == key and type(d['drive_guard']) is int
                  and 0 <= d['drive_guard'] <= r['ticks'], 'Unverified drive exposure')
            if d['drive_guard']:
                active.append((arm, key))
    check(len(active) == 4 and all(m == INDEX for m, _ in active), 'Different triggering cases')
    return {k:assignments[k] for _, k in sorted(active)}


def schedule(tasks):
    """Each of the four additional actors occupies each position exactly once."""
    check(len(tasks) == 4, 'Need four selected tasks')
    rng = np.random.default_rng(SHUFFLE)
    order = rng.permutation(ADDED).tolist()
    starts = rng.permutation(4).tolist()
    pairs = []
    for key, shift in zip(rng.permutation(sorted(tasks)).tolist(), starts):
        pairs.extend([[order[(j+shift) % 4], key] for j in range(4)])
    return pairs


def original_panel(root, nominal):
    p, report = load(root/'plan.json'), load(root/'report.json')
    check(report['plan'] == digest(root/'plan.json') and p['control'] == identity() and
          p['nominal'] == digest(nominal) and len(p['test']) == 18 and
          len(p['order']) == 72, 'Incomplete original pose panel')
    panel = {}
    for m in ARMS:
        folder = root/m
        verify_part(folder, p['actors'][m], nominal, p['test'])
        check(signature(folder, p['test']) == report['proof'][m] == load(folder/'verified.json'),
              'Changed evidence')
        panel[m] = load(folder/'evaluation.json')
        check(all(r['actor'] == p['actors'][m] for r in panel[m].values()), 'Different parent')
    return p, roster(panel, p['test'])


def prepare(book, nominal, root, create=False):
    parent, tasks = original_panel(root, nominal)
    effort, cfg = register(book, nominal)
    models = {m:weights(book, dict(seed=SEED, mode=m)) for m in MODES}
    models['effort'] = effort/(str(SEED)+'.npz')
    hashes = {m:digest(f) for m, f in models.items()}
    check(set(models) == {'original', *ADDED} and len(set(hashes.values())) == 5 and
          hashes['original'] == parent['actors'][INDEX] and
          hashes['effort'] == cfg['models'][str(SEED)]['actor'], 'Wrong checkpoint')
    scripts = ('turn_followup', 'guard_profile', 'force', 'return_drift', 'stress',
               'effort', 'testbench', 'factor', 'pose_ablation', 'archive')
    plan = dict(index=INDEX, test=tasks, shuffle=SHUFFLE, order=schedule(tasks), models=hashes,
                source=digest(root/'report.json'), effort=digest(effort/'plan.json'),
                selected='All 4 episodes with inner drive intervention in 72 completed trials. '
                         'Post hoc selection after outcomes. No pooled estimate or population claim.',
                rule='Reuse all original scores. New runs use unchanged checks, failure 0 kg/155 s. '
                     'Report every strict outcome, low-carry peak and coverage, dual lift saturation, '
                     'exposure excluding locks, steering duration, and terminal overshoot vs hinge.',
                scripts={k:digest(Path(__file__).with_name('v3_cycle_'+k+'.py')) for k in scripts})
    out = root/'turn-followup'
    if create:
        out.mkdir(exist_ok=False)
        record_once(out/'plan.json', plan)
    check(plan == load(out/'plan.json'), 'Changed steering follow-up')
    return out, plan, models


def deploy(out, plan, models, nominal, project, jobs):
    check(jobs > 0 and not (out/'report.json').exists(), 'Invalid redeployment')
    todo = [(m, k) for m in ADDED for k in pending(out/m, models[m], nominal, plan['test'], role='negative')]
    entries = remaining(plan['order'], todo)
    if entries:
        run_group([(out/m, models[m],[key]) for m, key in entries], nominal,[project])
    for m in ADDED:
        verify_cell(out/m, models[m], nominal, plan['test'], jobs, role='negative')


def details(folder, key, row):
    p = row['physical']
    check(row['scope'] == 'full' and p['lpv_solves'] == 0 and
          row['passed'] == (row['exit_ok'] and p['pass']) and
          (not row['passed'] or row['kg'] == p['kg'] > 0 and 0 < row['seconds'] < 155),
          'Unverified full-cycle outcome')
    return dict(guard=extract(folder, key, row), load=episode(folder, key, row),
                fault=audit(folder, key, row)['fault'], passed=row['passed'], reason=row['reason'],
                physical=p['pass'], exit_ok=row['exit_ok'], hits=p['hits'], tipped=p['tipped'],
                kg=row['kg'], seconds=row['seconds'], tick=row['ticks'], measured=p['lift_mm'] is not None,
                index=digest(folder/(key+'.index.json')))


def rollup(data):
    check(len(data)==4, 'Incomplete intervention group')
    trials=list(data.values())
    g=[r['guard'] for r in trials]
    seen=[r['load'] for r in trials if r['measured']]
    check(all(r['measured'] == bool(r['load']['steps']) for r in trials),
          'Missing low-carry measurement')
    stages=Counter()
    for v in g:
        stages.update(v['steering_stages'])
    return dict(steering=sum(v['steering'] for v in g), stages=dict(stages),
                peak_run=max((b-a for v in g for a, b in v['steering_runs']), default=0),
                seen=len(seen), both=sum(v['both'] for v in seen) if seen else None,
                tipped=sum(r['tipped'] for r in trials), physical=sum(r['physical'] for r in trials),
                collisions=sum(r['hits'] for r in trials), hinge=sum(bool(r['fault'] and
                r['fault']['hinge']) for r in trials))


def report(out, plan, nominal):
    groups, proof, table, clocks = {}, {}, {}, {}
    for m, actor in plan['models'].items():
        folder = out.parent/INDEX if m == 'original' else out/m
        if m != 'original':
            verify_part(folder, actor, nominal, plan['test'], role='negative')
            proof[m] = signature(folder, plan['test'])
            check(proof[m] == load(folder/'verified.json'), 'Changed evaluation')
        data = load(folder/'evaluation.json')
        group = {}
        for k, spec in plan['test'].items():
            r = data[k]
            check(r['name']==k and r['spec']==spec and r['actor']==actor, 'Wrong matched episode')
            if m!='original':
                clocks[m, k] = clock(folder, k, r, proof[m]['protocol'])
            group[k] = details(folder, k, r)
        groups[m] = group
        table[m] = dict(metrics([data[k] for k in group]), **rollup(group))
        check(table[m]['measured']==table[m]['seen'], 'Inconsistent coverage')
    record_once(out/'report.json', dict(plan=digest(out/'plan.json'), proof=proof, groups=groups,
                                      summary=table, timing=timing(plan['order'], clocks)))
    for m, v in table.items():
        print(m, v['passed'], v['measured'], v['peak_mm'], v['steering'], v['corrected'], v['hinge'])


if __name__ == '__main__':
    cli=argparse.ArgumentParser(description=__doc__)
    for item in ('book', 'nominal', 'pose_root'):
        cli.add_argument(item, type=Path)
    cli.add_argument('command', choices=('prepare', 'verify', 'deploy', 'report'))
    cli.add_argument('--project', type=Path)
    cli.add_argument('--jobs', type=int, default=1)
    args=cli.parse_args()
    check((args.command=='deploy')==(args.project is not None), 'Only deploy needs a simulator')
    out, plan, models=prepare(args.book, args.nominal, args.pose_root, create=args.command=='prepare')
    print('Replaying selected steering cases', sorted(plan['test']), digest(out/'plan.json'))
    if args.command=='deploy':
        deploy(out, plan, models, args.nominal, args.project, args.jobs)
    elif args.command=='report':
        report(out, plan, args.nominal)
