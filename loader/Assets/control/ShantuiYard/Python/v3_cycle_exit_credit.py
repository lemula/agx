"""Post hoc training-cost sensitivity for one shutdown during the paired pilot.

Run an independent single-network deployment with exactly one training
utility supplied by a verified physical receipt. Preserve the strict model,
pilot ledger, validation threshold and all deployment costs. The resulting
effect is conditional on this one optimization batch and this one seed.
"""
import argparse
from collections import Counter
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from v3_cycle_archive import open_prefix
from v3_cycle_episode_influence import angle, refit
from v3_cycle_episode_panel import base_model, evidence, known, model
from v3_cycle_episode_search import advantages, optimize
from v3_cycle_replay import load
from v3_cycle_robustness import physical_only
from v3_cycle_run import digest, identity, run_group
from v3_cycle_testbench import pending, verify_cell
from v3_cycle_train import record_once
from v3_dataset import check

ARMS = ('strict', 'receipt')
SCHEDULE_SEED = 811523
REPEAT_SEED = 621109
DRAWS = 10000


def alternative(original, directions, index, mass, seconds):
    """Recalculate the update while leaving all pass/fail flags untouched."""
    # The original learner appends all positives, then negatives, before
    # transposing. Preserve its reduction order even in the last bit.
    kg, t = (np.array(original[k], dtype=float, order='F') for k in ('kg', 'charged_s'))
    z = np.asarray(directions, dtype=float)
    check(kg.shape == t.shape == z.shape == (8, 2) and len(index) == 2 and
          index[0] in range(8) and index[1] in (0, 1) and kg[index] == 0. and t[index] == 155.
          and np.isfinite([mass, seconds]).all() and mass > 0. and 0. < seconds < 155.,
          'Only one failed training record can be substituted')
    values, runs = {}, {}
    for arm in ARMS:
        if arm == 'receipt':
            kg[index], t[index] = mass, seconds
        utility, base, adv = advantages(kg, t, original['price_kg_s'])
        mean, trace = optimize(np.stack((z, -z), axis=1), adv)
        check(np.allclose(mean, refit(z, utility), rtol=1.e-10, atol=1.e-9), 'Different optimization')
        runs[arm] = dict(utility_kg=utility.tolist(), baseline_kg=base.tolist(), advantage=adv.tolist(),
                         means=mean.tolist(), trajectory=trace)
        if arm == 'strict':
            check(all(original[k] == v for k, v in runs[arm].items()), 'Nonreproducible pilot')
        values[arm] = mean
    return dict(fits=runs, index=list(index), kg=mass, seconds=seconds,
                angle_deg=angle(*values.values()), delta=(values['receipt']-values['strict']).tolist())


def identify(nominal, pilot, plan, update):
    """A single post-completion cleanup in the entire 48-episode pilot is required."""
    changed = []
    for key in plan['order']['pilot']:
        path = pilot/'pilot'/key
        rows, proof = evidence(path, plan['draws'][key], nominal, known(plan, key), 'pilot')
        check(proof == update['evidence'][key], 'Changed training evidence')
        r = rows[key]
        seed, i, j = key[1:4], int(key[4]), 'PN'.index(key[5])
        pair = update['updates'][seed]
        check((pair['kg'][i][j], pair['charged_s'][i][j]) ==
              ((r['kg'], r['seconds']) if r['passed'] else (0., 155.)), 'Unexpected cost')
        if r['exit_ok']:
            continue
        with open_prefix(path, key) as prefix:
            log = prefix.with_suffix('.log')
            if physical_only(r, log.read_bytes(), 155.):
                p = r['physical']
                check(not r['passed'] and not p['errors'] and p['hits'] == 0. and p['weighed']
                      and p['dispatch_passed'] and p['lpv_solves'] == 0 and r['unity'] == -6 and
                      abs(r['ticks']*.01-r['seconds']) < 1.e-9 and 0. < p['receipt_gain_kg'] and
                      abs(p['kg']-p['receipt_gain_kg']) <= 1., 'Invalid mass, time or completion')
                changed.append((key, seed, r, digest(log), (i, j)))
    check(len(changed) == 1, 'Expected exactly one independently verified pilot exit')
    return changed[0]


def prepare(book, nominal, aux, pilot, out, create=False):
    check(not any(out.resolve().is_relative_to(p.resolve()) or p.resolve().is_relative_to(out.resolve())
                  for p in (book.parent, aux, pilot)), 'Independent directory required')
    if create:
        check(not out.exists() and not any((folder/f).exists() for folder in (aux, pilot)
                                          for f in ('sealed.json', 'test')), 'Register before test release')
    plan, training, update = load(pilot/'plan.json'), load(aux/'fit.json'), load(pilot/'update.json')
    check(plan['nominal'] == digest(nominal) and plan['model'] == identity() and
          plan['source'] == digest(aux/'plan.json') and plan['fit'] == digest(aux/'fit.json') and
          update['plan'] == digest(pilot/'plan.json') and load(pilot/'replication.json') ==
          dict(update=digest(pilot/'update.json'), exact=True) and
          len(plan['order']['pilot']) == len(set(plan['order']['pilot'])) == 48 and
          plan['seeds'] == ['417', '521', '643'] and plan['threshold'] == 7, 'Unverified pilot')
    here = Path(__file__)
    for name, pin in plan['code'].items():
        check(digest(here.with_name('v3_cycle_'+name+'.py')) == pin, 'Changed study source '+name)
    key, seed, r, log, idx = identify(nominal, pilot, plan, update)
    fit = alternative(update['updates'][seed], [item['direction'] for item in plan['known'][seed]],
                      idx, r['kg'], r['seconds'])
    orig = base_model(book, seed, training)
    with TemporaryDirectory(prefix='receipt-review-') as temp:
        actors = {a: model(orig, training, seed, row['means'], Path(temp), a)
                  for a, row in fit['fits'].items()}
        check(digest(pilot/('mean'+seed+'.npz')) == actors['strict'] == update['models'][seed] and
              actors['strict'] != actors['receipt'], 'Missing counterfactual actor')
        if create:
            out.mkdir(parents=True, exist_ok=False)
            with (out/'receipt.npz').open('xb') as saved:
                saved.write((Path(temp)/'receipt.npz').read_bytes())
    check(digest(out/'receipt.npz') == actors['receipt'], 'Changed candidate')
    rng = np.random.default_rng(SCHEDULE_SEED)
    order = {part: rng.permutation(sorted(plan[part])).tolist() for part in ('dev', 'test')}
    check(len(order['dev']) == 8 and len(order['test']) == 18 and
          all(x['medium'] in ('rock', 'sand') for x in plan['dev'].values()) and
          all(x['sample'] is None and not x['disable'] and x['goal'] is None
              for part in order for x in plan[part].values()), 'Invalid paired roster')
    code = {n:digest(here.with_name('v3_cycle_'+n+'.py')) for n in
            ('exit_credit', 'episode_influence', 'recovery', 'robustness')}
    spec = dict(seed=seed, key=key, log=log, source=update['plan'], update=digest(pilot/'update.json'),
                actors=actors, fit=fit, code=code, order=order, schedule_seed=SCHEDULE_SEED,
                draws=DRAWS, resampling_seed=REPEAT_SEED, threshold=7,
                scope='Exploratory single-seed sensitivity registered during companion development. '
                      'Only one training utility changes. All deployment failures keep 0 kg, 155 s.',
                rule='8 known development tasks. Require 7 passes and the original test release for this seed.',
                primary='Receipt-trained minus strict-trained t/h, same 18 tasks, 6 intact clusters. '
                        'Compare the original paired test in a different deployment period.')
    if create:
        record_once(out/'plan.json', spec)
    check(load(out/'plan.json') == spec, 'Different counterfactual training plan')
    return plan, spec


def outcomes(groups, clusters=None):
    """Deployment always uses strict scoring, including process failures on both sides."""
    keys = sorted(groups['strict'])
    check(keys and set(keys) == set(groups['receipt']), 'Unbalanced comparison')
    summary, fees = {}, {}
    for arm in ARMS:
        rows = [groups[arm][k] for k in keys]
        check(all(type(x['passed']) is bool and (not x['passed'] or x['exit_ok'] and
                  x['physical']['pass'] and x['physical']['kg'] == x['kg'] and x['kg'] > 0. and
                  0. < x['seconds'] < 155.) for x in rows), 'Unverified delivery')
        rates = fees[arm] = np.array([(r['kg'], r['seconds']) if r['passed'] else (0., 155.)
                                     for r in rows])
        kg, time = map(float, rates.sum(axis=0))
        low = [r['physical']['lift_mm'] for r in rows if r['physical'].get('lift_mm') is not None]
        summary[arm] = dict(n=len(rows), passed=sum(r['passed'] for r in rows), kg=kg, seconds=time,
            qeff_tph=3.6*kg/time, abnormal=sum(not r['exit_ok'] for r in rows),
            estimate_stops=sum('Insufficient load from lift-force estimate' in
                               r['physical']['errors'] for r in rows),
            peak_mm=max(low, default=None), measured=len(low),
            corrected=sum(r['drive']['combined_outside'] for r in rows),
            ticks=sum(r['ticks'] for r in rows))
    counts = Counter(''.join(str(int(groups[a][k]['passed'])) for a in ARMS) for k in keys)
    paired = dict(transitions={k:counts[k] for k in ('00', '01', '10', '11')},
                  point_tph=summary['receipt']['qeff_tph']-summary['strict']['qeff_tph'], ci95=None)
    if clusters is not None:
        unique = sorted(set(clusters.values()))
        check(set(clusters) == set(keys) and len(unique) == 6 and all(
            sorted(groups['strict'][k]['spec']['medium'] for k in keys if clusters[k] == c)
            == ['dirt', 'lime', 'wet'] for c in unique), 'Expected six pose-by-route triplets')
        draws = np.random.default_rng(REPEAT_SEED).integers(6, size=(DRAWS, 6))
        def resampled(arm):
            blocks = np.array([fees[arm][[clusters[k] == c for k in keys]].sum(0) for c in unique])
            m, t = blocks[draws].sum(axis=1).T
            return 3.6*m/t
        paired['ci95'] = np.quantile(resampled('receipt')-resampled('strict'), [.025, .975]).tolist()
    return dict(metrics=summary, paired=paired)


def selection(pilot_seeds, seed, passes):
    check(type(passes) is int and 0 <= passes <= 8, 'Invalid development count')
    return seed in pilot_seeds and passes >= 7


def compare(args, plan, spec, phase):
    book, nominal, aux, pilot, out = args
    source = load(pilot/('sealed.json' if phase == 'dev' else 'report.json'))
    s = spec['seed']
    rows, proof = {}, {}
    for a, folder in zip(ARMS, [pilot/phase/s, out/phase]):
        rows[a], proof[a] = evidence(folder, spec['actors'][a], nominal, plan[phase], phase)
    prior = source['development'][s]['proof'] if phase == 'dev' else source['evidence']['updated'+s]
    check(prior == proof['strict'], 'Changed original control group')
    return dict(proof=proof, **outcomes(rows, plan['cluster'] if phase == 'test' else None))


def release(args, plan, spec, create=False):
    book, nominal, aux, pilot, out = args
    d = load(pilot/'sealed.json')
    check(d['update'] == spec['update'] and d['plan'] == spec['source'] and
          d['previous'] == digest(aux/'sealed.json') and load(pilot/'report.json')['seal'] ==
          digest(pilot/'sealed.json'), 'Pilot not closed')
    dev = compare(args, plan, spec, 'dev')
    ok = selection(d['seeds'], spec['seed'], dev['metrics']['receipt']['passed'])
    result = dict(plan=digest(out/'plan.json'), companion=digest(pilot/'report.json'),
                  sealed=digest(pilot/'sealed.json'), dev=dev, eligible=ok,
                  order=spec['order']['test'] if ok else [])
    if create:
        check(not (out/'test').exists(), 'Cannot release a prior deployment')
        record_once(out/'sealed.json', result)
    check(load(out/'sealed.json') == result, 'Changed deployment decision')
    return result


def deploy(args, plan, spec, phase, projects, jobs):
    book, nominal, aux, pilot, out = args
    check(phase in ('dev', 'test') and 0 < len(projects) <= 4 and jobs > 0, 'Invalid deployment')
    if phase == 'dev':
        check(not (out/'sealed.json').exists() and load(pilot/'report.json')['seal'] ==
              digest(pilot/'sealed.json'), 'Complete the original pilot first')
    else:
        check(release(args, plan, spec)['eligible'], 'No paired release')
    actor = out/'receipt.npz'
    jobs_left = set(pending(out/phase, actor, nominal, plan[phase], role=phase))
    queue = [(out/phase, actor, [k]) for k in spec['order'][phase] if k in jobs_left]
    if queue:
        run_group(queue, nominal, projects)
    verify_cell(out/phase, actor, nominal, plan[phase], jobs, role=phase)
    evidence(out/phase, spec['actors']['receipt'], nominal, plan[phase], phase)


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    for item in ('book', 'nominal', 'aux', 'pilot', 'out'):
        cli.add_argument(item, type=Path)
    cli.add_argument('mode', choices=('prepare', 'verify', 'dev', 'seal', 'test', 'report'))
    cli.add_argument('projects', nargs='*', type=Path)
    cli.add_argument('--jobs', type=int, default=3)
    o = cli.parse_args()
    args = (o.book, o.nominal, o.aux, o.pilot, o.out)
    check(bool(o.projects) == (o.mode in ('dev', 'test')), 'Only deployment uses simulators')
    plan, spec = prepare(*args, create=o.mode == 'prepare')
    if o.mode in ('prepare', 'verify'):
        print('One training record', spec['key'], 'angle', spec['fit']['angle_deg'],
              'locked', digest(o.out/'plan.json'))
    elif o.mode in ('dev', 'test'):
        deploy(args, plan, spec, o.mode, o.projects, o.jobs)
    else:
        gate = release(args, plan, spec, create=o.mode == 'seal')
        if o.mode == 'seal':
            print('Release', gate['eligible'], gate['dev']['paired'])
        else:
            check(gate['eligible'] or not (o.out/'test').exists(), 'Unauthorized assignment')
            trial = compare(args, plan, spec, 'test') if gate['eligible'] else None
            record_once(o.out/'report.json', dict(seal=digest(o.out/'sealed.json'), test=trial))
            print('Paired effect', trial['paired'] if trial else None)


if __name__ == '__main__':
    main()
