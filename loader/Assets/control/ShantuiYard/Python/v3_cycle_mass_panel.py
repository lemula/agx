"""Fresh, exploratory pose experiment following the locked PPO comparison.

The original study remains immutable. Fit and evaluation evidence live in
a separate directory. No physical result selects a new hyperparameter.
"""
import argparse
from pathlib import Path

import numpy as np

from v3_cycle_courses import draws, SEEDS
from v3_cycle_design import artifact, MARK, read_plan
from v3_cycle_mass_head import OFFSET, RIDGE, SLOPE, VARIANTS, verify_variant
from v3_cycle_replay import load
from v3_cycle_run import HELD_OUT, digest, identity, run_group, trial
from v3_cycle_testbench import pending, signature, verify_cell, verify_part
from v3_cycle_train import record_once
from v3_dataset import check


def targets():
    """Three height bands by two routes. Each cluster is matched across all arms and materials."""
    generator = np.random.default_rng(5872016)
    scenarios = {}
    for i, height in enumerate((.934, .987, 1.086), start=1):
        for route in ('S', 'R'):
            signs = generator.choice([-1., 1.], size=3)
            widths = generator.uniform([.06, .05, .0085], [.12, .12, .0175])
            pose = (np.array([-10., -12.8, 0.])+widths*signs).round(6).tolist()
            seed = 59382100+len(scenarios)//len(HELD_OUT)
            for medium in sorted(HELD_OUT):
                name = f'm{i}'+route+MARK[medium]
                scenarios[name] = trial(route, medium, height, seed, spawn=pose)
    return scenarios


def layout():
    """Only known tasks in development. Randomize the order of triplets, then permute within triplets."""
    dev = draws(8, SEEDS[0], True)
    test = targets()
    check(all(draws(8, s, True) == dev for s in SEEDS) and len(dev) == 8 and len(test) == 18,
          'Wrong allocation')
    rng = np.random.default_rng(504086)
    order = {}
    for part, content in [('dev', dev), ('test', test)]:
        modes = VARIANTS[1:] if part == 'dev' else VARIANTS
        pairs = [(s, k) for s in SEEDS for k in sorted(content)]
        sequence = []
        for j in rng.permutation(len(pairs)):
            s, k = pairs[j]
            sequence.extend([[mode+str(s), k] for mode in rng.permutation(modes).tolist()])
        order[part] = sequence
    return dict(dev=dev, test=test, cluster={k:k[:-1] for k in test}, order=order,
                status='Post hoc after seeing wet-sand interruptions. Fresh poses on previously observed presets.',
                purpose='Compare a state-dependent goal shift with a uniform logit shift at matched mean '
                        'pre-withdrawal goal on the original sand and gravel histories.',
                primary=['level', 'response'], secondary=['original', 'response'],
                score='Candidate minus comparator strict net t/h. Failure charges zero kg and 155 seconds.',
                inference='Three fixed height bands, two routes. Resample matched training seeds and '
                          'six pose-route clusters independently. Keep all three materials within a cluster.',
                gate='At least seven of eight known dev08 completions per arm and seed. '
                     'Original dev08 reused. Test only complete triplets. No extension or substitution.',
                bootstrap=10000, resampling=581745, threshold=7)


def derive(original, spec, average, mode):
    if mode == 'level':
        return dict(goal_bias=np.asarray([float(original['goal_bias'][0])+spec['shift']], np.float32))
    check(mode == 'response', 'Invalid follow-up policy')
    return dict(goal_weight=(original['goal_weight']-SLOPE*np.array(spec['coefficients'])).astype(np.float32),
                goal_bias=np.asarray([float(original['goal_bias'][0])+OFFSET+
                                      SLOPE*(average-spec['intercept'])], np.float32))


def arm_path(book, root, label):
    return (artifact(book, 'adaptive'+label[-3:]) if label.startswith('original')
            else root/(label+'.npz'))


def registration(book, nominal, root, create=False):
    check(not root.resolve().is_relative_to(book.resolve().parent) and
          not book.resolve().is_relative_to(root.resolve()), 'Keep the original study separate')
    spec = layout()
    history = read_plan(book)
    audit = root/'fit.json'
    trained = load(audit)
    check(load(root/'replication.json') == dict(fit=digest(audit), exact=True) and
          trained['parents'] == digest(book/'draws.json') and trained['nominal'] == digest(nominal) and
          trained['code'] == identity() and trained['ridge'] == RIDGE and trained['offset'] == OFFSET and
          trained['slope'] == SLOPE and len(trained['examples']) == 288 and
          set(trained['seeds']) == set(map(str, SEEDS)), 'Wrong fit evidence')
    check(not {tuple(r['spawn']) for r in spec['test'].values()} &
          {tuple(r['spawn']) for r in history['planned'].values()} and not
          {r['seed'] for r in spec['test'].values()} & {r['seed'] for r in history['planned'].values()},
          'Reused primary task')
    mean = float(np.mean([r['kg'] for r in trained['examples']]))
    actors, original_dev = {}, {}
    for s in SEEDS:
        record = trained['seeds'][str(s)]
        source = artifact(book, 'adaptive'+str(s))
        base = source.parent
        gate = load(base/'step.json')
        dev = book/gate['dev']
        rows = load(dev/'evaluation.json')
        check(gate['advance'] and gate['evaluation'] == digest(dev/'evaluation.json') and
              digest(source) == record['actors']['original'] and
              {k:r['spec'] for k,r in rows.items()} == spec['dev'] and
              all(r['actor'] == digest(source) for r in rows.values()) and
              sum(r['passed'] for r in rows.values()) == gate['passed'] >= spec['threshold'],
              'Original development gate')
        original_dev[str(s)] = dict(passed=gate['passed'], results=gate['evaluation'], path=gate['dev'])
        with np.load(source, allow_pickle=False) as z:
            parent = dict(z)
        for mode in VARIANTS:
            arm = mode+str(s)
            model = arm_path(book, root, arm)
            actors[arm] = digest(model)
            check(actors[arm] == record['actors'][mode], 'Swapped actor')
            if mode != 'original':
                verify_variant(parent, model, trained['nominal'], derive(parent, record, mean, mode))
    files = ('mass_head', 'mass_panel', 'mass_report', 'archive', 'testbench', 'run', 'contrast',
             'diagnostics', 'factor', 'replay', 'material', 'design', 'weighing', 'courses')
    code = {tag:digest(Path(__file__).with_name('v3_cycle_'+tag+'.py')) for tag in files}
    check(code['mass_head'] == trained['software'] and len(set(actors.values())) == 9,
          'Changed fitter or duplicate checkpoint')
    spec.update(actors=actors, original_dev=original_dev, fit=digest(audit),
                replication=digest(root/'replication.json'), code=code,
                previous_plan=digest(book/'evaluation-plan.json'), nominal=trained['nominal'])
    dest = root/'plan.json'
    if create:
        check(not any((root/p).exists() for p in ('dev','test','sealed.json')),
              'Register before physical deployment')
        record_once(dest, spec)
    check(load(dest) == spec, 'Changed experimental plan')
    return spec


def verified(book, nominal, root, plan, part, label):
    folder = root/part/label
    actor = arm_path(book, root, label)
    verify_part(folder, digest(actor), nominal, plan[part], part, 'full')
    proof = signature(folder, plan[part])
    check(proof == load(folder/'verified.json'), 'Changed archive or score')
    results = load(folder/'evaluation.json')
    check(set(results) == set(plan[part]) and all(r['spec'] == plan[part][k] and
          r['name'] == k and r['scope'] == 'full' and r['spec']['sample'] is None and
          r['actor'] == plan['actors'][label] and
          r['physical']['lpv_solves'] == 0 for k, r in results.items()), 'Different scored assignment')
    return results, proof


def gate(plan, development):
    accepted = []
    for s in map(str, SEEDS):
        values = [plan['original_dev'][s]['passed']]+[development[m+s]['passed'] for m in VARIANTS[1:]]
        check(all(type(v) is int and 0 <= v <= 8 for v in values), 'Bad gate count')
        if min(values) >= plan['threshold']:
            accepted.append(s)
    return accepted, [[a,k] for a,k in plan['order']['test'] if a[-3:] in accepted]


def closure(book, nominal, root, create=False):
    plan = registration(book, nominal, root)
    development = {}
    for s in SEEDS:
        for mode in VARIANTS[1:]:
            label = mode+str(s)
            rows, proof = verified(book, nominal, root, plan, 'dev', label)
            development[label] = dict(passed=sum(r['passed'] for r in rows.values()), proof=proof)
    seeds, order = gate(plan, development)
    record = dict(plan=digest(root/'plan.json'), development=development, seeds=seeds, order=order)
    if create:
        check(not (root/'test').exists(), 'Test already running')
        record_once(root/'sealed.json', record)
    check(load(root/'sealed.json') == record, 'Changed developer gate')
    return plan, record


def dispatch(book, nominal, root, part, start, count, projects, workers):
    check(0 < len(projects) <= 4 and workers > 0, 'Invalid worker count')
    if part == 'test':
        plan, record = closure(book, nominal, root)
        order = record['order']
    else:
        check(part == 'dev' and not (root/'sealed.json').exists(), 'Wrong phase')
        plan = registration(book, nominal, root)
        order = plan['order']['dev']
    check(0 <= start < start+count <= len(order), 'Trial block out of bounds')
    arms = sorted({a for a,k in order})
    todo, actors = {}, {}
    for arm in arms:
        actors[arm] = arm_path(book, root, arm)
        todo[arm] = set(pending(root/part/arm, actors[arm], nominal, plan[part], role=part))
    check(not any(k in todo[a] for a,k in order[:start]), 'Missed earlier physical trial')
    for j in range(start, start+count, 12):
        jobs = [(root/part/a, actors[a], [k]) for a,k in order[j:min(start+count,j+12)] if k in todo[a]]
        if jobs:
            run_group(jobs, nominal, projects)
    if start+count == len(order):
        for arm in arms:
            verify_cell(root/part/arm, actors[arm], nominal, plan[part], workers, role=part)
            verified(book, nominal, root, plan, part, arm)


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    for key in ('book', 'nominal', 'root'):
        cli.add_argument(key, type=Path)
    cli.add_argument('projects', nargs='*', type=Path)
    cli.add_argument('--mode', choices=('prepare','dev','seal','test'), required=True)
    cli.add_argument('--jobs', type=int, default=4)
    cli.add_argument('--start', type=int, default=0)
    cli.add_argument('--count', type=int, default=48)
    opt = cli.parse_args()
    args = opt.book, opt.nominal, opt.root
    if opt.mode in ('dev', 'test'):
        dispatch(*args, opt.mode, opt.start, opt.count, opt.projects, opt.jobs)
    else:
        check(not opt.projects, 'No simulators during registration or gate check')
        if opt.mode == 'prepare':
            registration(*args, create=True)
            print('Post hoc plan', digest(opt.root/'plan.json'))
        else:
            _, decision = closure(*args, create=True)
            print('Eligible seeds', decision['seeds'], 'trials', len(decision['order']))
