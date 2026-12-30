"""Confirm one development choice on a fresh set of known path templates.

All decisions use nine deterministic development routes and two historical
training faults. The 46 validation trials, including postural recovery, are
frozen before the additional probes. A normalized sampling scale is used
for the noisy comparison only. No gains, weights or protection thresholds
can change downstream of the selection.
"""
import argparse
from pathlib import Path
from shutil import copyfile

import numpy as np

from v3_collect import write
from v3_trace import check
from v3_travel_cases import development
from v3_travel_challenge import PROBES, screen
from v3_travel_data import SECTIONS, TravelActor
from v3_travel_followup import summarize
from v3_travel_guard import endpoints, get, paired_parameters
from v3_travel_report import csv_rows, flat_row, paired, read
from v3_travel_run import YARD, digest, source, trial
from v3_travel_select import score
from v3_travel_slew_eval import PARENT, CHILD, prepare as verify_speed
from v3_travel_value import ENDPOINTS, execute, protocols

FITTED = {'start': (PARENT, 'value/progress'), 'speed': (CHILD, 'speed/probes')}
TRAINED = {k: ENDPOINTS[k] for k in ('adaptive', 'single', 'fixed')}
TRAINED['guard'] = 'guard/ppo04'
PROBE = {k: PROBES[k] for k in ('dev', 'faults')}
MODELS = {'primary': 'selected', 'candidate': 'confirm/candidate'}


def tests():
    seed = 242000
    empty = ('f3', 'f6', 'h1', 'h2', 'h3', 'h4', 'hr1', 'hr2', 'hr3', 'hr4', 'long1', 'long2')
    design = {'route': ('test', {}), 'loop': ('circuit', {}), 'noise': ('stress', {}),
              'pose': ('extended', {})}
    for key in (*empty, 'pose1', 'pose2'):
        seed += 1
        design['pose' if key.startswith('pose') else 'route'][1][key] = trial(key, seed)
    for group, prefix, heights in [('route', 'l', (.92, .97, 1.03, 1.08)),
                                   ('loop', 'c', (.925, 1.075)), ('noise', 'w', (.92, 1.08))]:
        for j, h in enumerate(heights):
            for i in range(4):
                seed += 1
                spec = trial('circuit' if group == 'loop' else 'haul', seed,
                             height=h, fixture=('standard', 'cross')[i//2], program=('S', 'R')[i % 2],
                             sample=seed+10000 if group == 'noise' else None)
                design[group][1][f'{prefix}{4*j+i+1}'] = spec
    return design


def schedule(root, nominal, create=False):
    base = root/'confirm'
    info = dict(code=source(YARD), nominal=digest(nominal), guard=digest(root/'guard/plan.json'),
                value=digest(root/'value/start.json'), primary=digest(root/'selected/actor.npz'),
                selector=digest(Path(__file__).with_name('v3_travel_select.py')),
                candidates=TRAINED, prior=FITTED, probes=PROBE, tests=tests(),
                criteria='all eleven pass, no deterministic extra limits or sampled drive limits',
                cost='original development cost + (s time / 24 s + s RMSE / 50 mm) / 8')
    # The design and scoring function are frozen before opening the new tests.
    if create:
        base.mkdir()
        write(base/'plan.json', info)
    import json
    check(get(base/'plan.json') == json.loads(json.dumps(info)), 'Changed confirmation schedule')
    return base


def prepare(root, nominal, create=False):
    base = schedule(root, nominal)
    endpoints(root, nominal)
    verify_speed(root, nominal)
    ref = root/'selected/actor.npz'
    metadata = dict(schedule=digest(base/'plan.json'), guard=digest(root/'guard/manifest.json'),
                    ranking=digest(Path(__file__)),
                    screening=digest(Path(__file__).with_name('v3_travel_challenge.py')),
                    speed=digest(root/'speed/manifest.json'), models={})
    for name in (*FITTED, *TRAINED):
        if name in FITTED:
            orig, folder = FITTED[name]
            model = root/orig/'actor.npz'
            source_model = model
            probe = root/folder
        else:
            source_model = root/TRAINED[name]/'actor.npz'
            model = base/'actors'/name/'actor.npz'
            probe = base/'probe'/name
        with np.load(source_model, allow_pickle=False) as a, np.load(ref, allow_pickle=False) as b:
            params = paired_parameters(a, b)
        if create and name in TRAINED:
            model.parent.mkdir(parents=True, exist_ok=False)
            with model.open('xb') as stream:
                np.savez_compressed(stream, **params)
        TravelActor(model, digest(nominal))
        with np.load(model, allow_pickle=False) as saved:
            check(set(params) == set(saved) and all(np.array_equal(params[k], saved[k]) for k in saved),
                  'Unmatched noise or changed deterministic actor')
        seals = protocols(probe, PROBE, model, nominal, create and name in TRAINED)
        metadata['models'][name] = dict(probe=probe.relative_to(root).as_posix(),
                                        model=model.relative_to(root).as_posix(), actor=digest(model),
                                        source=digest(source_model), protocols=seals)
    if create:
        write(base/'actors.json', metadata)
    check(get(base/'actors.json') == metadata, 'Changed candidates or probes')
    return metadata['models']


def probes(root, nominal, projects, domain, arms):
    actors = prepare(root, nominal)
    for name in arms or TRAINED:
        check(name in TRAINED, 'Existing probes are read only')
        model = actors[name]
        execute(root/model['probe'], root/model['model'], nominal, PROBE, projects, domain, None)


def rank(dev, faults):
    info = screen(dict(dev=summarize(dev, False), faults=summarize(faults, False)))
    info['eligible'] &= all(r['drive']['motor_limit_any'] == 0 for r in faults.values())
    original = score({k: dev[k] for k in development()})
    hard = dev['s']
    cost = original['cost']+(hard['duration_s']/24.+hard['spatial_rmse'][0]/.05)/8.
    return dict(**info, cost=cost, dev_cost=original['cost'],
                hard_rmse_m=hard['spatial_rmse'][0], hard_duration_s=hard['duration_s'],
                passed_dev=sum(v['passed'] for v in dev.values()),
                passed_faults=sum(v['passed'] for v in faults.values()))


def select(root, nominal, create=False):
    base = root/'confirm'
    evidence = {}
    models = prepare(root, nominal)
    for name, item in models.items():
        probe = root/item['probe']
        sets = {k: read(probe/k, tasks, role)[1] for k, (role, tasks) in PROBE.items()}
        seals = {k: digest(probe/k/'evaluation.json') for k in PROBE}
        evidence[name] = dict(rank(sets['dev'], sets['faults']), evaluations=seals)
    valid = [name for name in evidence if evidence[name]['eligible']]
    check(bool(valid), 'No qualified development candidate')
    best = min(valid, key=lambda k: (evidence[k]['cost'], k))
    manifest = dict(candidates=digest(base/'actors.json'), reports=evidence, best=best, models={})
    if create:
        dest = base/'candidate'
        dest.mkdir()
        copyfile(root/models[best]['model'], dest/'actor.npz')
        copyfile(nominal, dest/'nominal.json')
    check(digest(base/'candidate/actor.npz') == models[best]['actor']
          and digest(base/'candidate/nominal.json') == digest(nominal), 'Changed confirmation policy')
    for name, path in MODELS.items():
        manifest['models'][name] = protocols(base/'test'/name, tests(), root/path/'actor.npz',
                                             nominal, create)
    if create:
        write(base/'selection.json', manifest)
    check(get(base/'selection.json') == manifest, 'Changed selected endpoint')
    return base


def compare(root, nominal, projects, domain, arms, groups):
    base = select(root, nominal)
    for name in arms or MODELS:
        check(name in MODELS, 'Unknown confirmation arm')
        execute(base/'test'/name, root/MODELS[name]/'actor.npz', nominal, tests(), projects, domain, groups)


def paired_results(a, b):
    """Use whole matched input conditions as units. No independent-frame inference."""
    stats = paired(a, b)
    stats['candidate_only'] = sorted(k for k in a if a[k]['passed'] and not b[k]['passed'])
    stats['primary_only'] = sorted(k for k in a if not a[k]['passed'] and b[k]['passed'])
    stats['neither'] = sorted(k for k in a if not a[k]['passed'] and not b[k]['passed'])
    fields = {}
    for k in a:
        fields[k] = [(r['drive']['with_motor_outside']/r['steps'], r['spatial_rmse'][0],
                      max(r['carry_peak_mm'])) for r in (a[k], b[k])]
    differences = np.diff(np.asarray(list(fields.values())), axis=1)[:, 0, :]*-1.
    stats['per_trial_delta'] = {}
    for j, name in enumerate(('extra_fraction', 'rear_rmse_m', 'carry_peak_mm')):
        v = differences[:, j]
        stats['per_trial_delta'][name] = dict(lower=int((v < 0.).sum()), higher=int((v > 0.).sum()),
                                              equal=int((v == 0.).sum()), mean=float(v.mean()),
                                              median=float(np.median(v)))
    return stats


def report(root, nominal, target):
    base = select(root, nominal)
    records, summary, comparisons, rows = {}, {}, {}, []
    for name in MODELS:
        scores = summary[name] = {}
        data = records[name] = {}
        for label, (role, tasks) in tests().items():
            folder = base/'test'/name/label
            _, group = read(folder, tasks, role)
            data[label] = group
            scores[label] = summarize(group, role == 'circuit')
            if label == 'pose':
                scores[label]['recovery'] = {k: r['recovery'] for k, r in group.items()}
            if label == 'route':
                for tag, condition in [('empty', 'empty'), ('haul', 'loaded')]:
                    subset = {k: r for k, r in group.items()
                              if (r['spec']['fixture'] == 'empty') == (condition == 'empty')}
                    data[tag] = subset
                    scores[tag] = summarize(subset, False)
            for key, r in group.items():
                values = r['sections'] if role == 'circuit' else {'travel': r}
                for section, result in values.items():
                    rows.append(dict(group=label, section=section, overall=r['passed'],
                                     **flat_row(name, key, result, folder)))
    for tag in ('route', 'empty', 'haul', 'noise'):
        comparisons[tag] = paired_results(records['candidate'][tag], records['primary'][tag])
    for part in SECTIONS:
        a, b = [records[key]['loop'] for key in ('candidate', 'primary')]
        pairs = [k for k in a if part in a[k]['sections'] and part in b[k]['sections']]
        if pairs:
            comparisons['loop-'+part] = paired_results(*(
                {k: group[k]['sections'][part] for k in pairs} for group in (a, b)))
    target.mkdir(exist_ok=False)
    write(target/'summary.json', dict(selection=get(base/'selection.json'),
                                      scores=summary, comparisons=comparisons))
    csv_rows(target/'trials.csv', rows)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('root', type=Path)
    parser.add_argument('nominal', type=Path)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument('--plan', action='store_true')
    mode.add_argument('--prepare', action='store_true')
    mode.add_argument('--probe', type=Path, nargs='+')
    mode.add_argument('--select', action='store_true')
    mode.add_argument('--test', type=Path, nargs='+')
    mode.add_argument('--replay', action='store_true')
    mode.add_argument('--report', type=Path)
    parser.add_argument('--domain', type=int, default=91)
    parser.add_argument('--arms', nargs='+', choices=(*TRAINED, *MODELS))
    parser.add_argument('--groups', nargs='+', choices=tuple(tests()))
    args = parser.parse_args()
    if args.plan:
        schedule(args.root, args.nominal, create=True)
    elif args.prepare:
        prepare(args.root, args.nominal, create=True)
    elif args.probe:
        probes(args.root, args.nominal, args.probe, args.domain, args.arms)
    elif args.select:
        select(args.root, args.nominal, create=True)
    elif args.report:
        report(args.root, args.nominal, args.report)
    else:
        compare(args.root, args.nominal, args.test, args.domain, args.arms, args.groups)
