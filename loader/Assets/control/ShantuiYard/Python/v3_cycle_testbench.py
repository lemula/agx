"""Run preassigned material/pose cells only after closing every training arm.

A dispatch which fails physically stays in its original cell. Archival and
launch failures do not lead to selecting another material, pose or model.
"""
import argparse
from pathlib import Path

from v3_cycle_archive import archive
from v3_cycle_batch import assess
from v3_cycle_courses import CURRICULUM, GATES, SEEDS, draws
from v3_cycle_design import COMMON, TRAINED, artifact, read_plan, seal
from v3_cycle_replay import load
from v3_cycle_run import digest, freeze, identity, run, run_group, write
from v3_cycle_train import record_once
from v3_dataset import check


def release_steps(book, *, exploratory_nominal=None, extensions=None):
    """Recount all five deterministic gates from the original assigned reports."""
    paths = {}
    for method in (*TRAINED, 'frozen'):
        for seed in SEEDS:
            label = method+str(seed)
            paths[label] = []
            extension = None
            for i in range(1, len(CURRICULUM)+1):
                target = book/str(seed)/method/f'save{i:02}'
                step = load(target/'step.json')
                check(step['update'] == digest(target/'update.json') and
                      step.get('exploratory_parent') == extension and
                      (step['method'], step['seed'], step['number']) == (method, seed, i),
                      'Unverified update '+str(target))
                extension = None
                if not step['advance']:
                    check(method=='scalar' and i in GATES and exploratory_nominal is not None and
                          extensions is not None, 'Unreleased original gate '+str(target))
                    from v3_cycle_extension import admitted
                    extension = admitted(book,exploratory_nominal,step)
                    extensions[f'{label}-{i:02}'] = extension
                if i in GATES:
                    dev = book/step['dev']
                    report = load(dev/'evaluation.json')
                    proto = load(dev/'protocol.json')
                    expected, sha = draws(i, seed, True), digest(target/'actor.npz')
                    check(proto['role'] == 'dev' and proto['trials'] == expected and
                          proto['actor'] == sha and set(report) == set(expected) and
                          all(r['spec'] == expected[k] and r['name'] == k and r['actor'] == sha
                              and type(r['course_pass']) is bool and (not r['course_pass'] or r['exit_ok'])
                              for k, r in report.items()), 'Unrelated development set')
                    passed = sum(r['course_pass'] for r in report.values())
                    check(step['passed'] == passed and step['total'] == len(report) == 8
                          and step['threshold'] == GATES[i] and step['advance'] is (passed/8 >= GATES[i]) and
                          step['evaluation'] == digest(dev/'evaluation.json'), 'Invalid gate result')
                paths[label].append(digest(target/'step.json'))
    return paths


def exploratory_seal(book, path, nominal):
    """A separately labelled panel. Never modify the original protocol or fail-closed seal."""
    from v3_cycle_design import final_check
    from v3_cycle_train import check_update
    plan = read_plan(book)
    additions = {}
    steps = release_steps(book, exploratory_nominal=nominal, extensions=additions)
    check(additions and digest(nominal)==load(book/'draws.json')['nominal'] and
          identity()==load(book/'draws.json')['code'], 'No extension or changed deployment')
    for m in (*TRAINED,'frozen'):
        for s in SEEDS:
            label = m+str(s)
            if not any(k.startswith(label+'-') for k in additions):
                check(final_check(book,m,s)==steps[label], 'Changed strict arm')
                continue
            check(m=='scalar', 'Primary arms require all original gates')
            prev = None
            for i in range(1,len(CURRICULUM)+1):
                target = book/str(s)/m/f'save{i:02}'
                step = load(target/'step.json')
                actor = prev/'actor.npz' if prev else book/'start.npz'
                train = book/step['train']
                check_update(book,target,train,actor,m,s,i,prev)
                rows = load(train/'evaluation.json')
                expected = draws(i,s)
                check(len(rows)==16 and set(expected)==set(rows) and all(
                    r['exit_ok'] and r['spec']==expected[k] and r['actor']==digest(actor)
                    for k,r in rows.items()), 'Invalid supplemental training lineage')
                prev = target
    models = {k:artifact(book,k) for k in plan['methods']}
    panel = dict(steps=steps, actors={k:digest(p) if p else None for k,p in models.items()},
                 nominal=digest(nominal), evaluation_plan=digest(book/'evaluation-plan.json'),
                 status='exploratory-scalar-extension', original_all_gates_passed=False,
                 extensions=additions)
    path.mkdir(exist_ok=False,parents=True)
    write(path/'sealed.json',panel)


def verified_plan(book, path, nominal):
    spec = read_plan(book)
    key = load(path/'sealed.json')
    if 'extensions' in key:
        records = {}
        steps = release_steps(book,exploratory_nominal=nominal,extensions=records)
        check(records and records==key['extensions'] and key['status']=='exploratory-scalar-extension'
              and key['original_all_gates_passed'] is False, 'Invalid supplementary designation')
    else:
        steps = release_steps(book)
    check(key['evaluation_plan'] == digest(book/'evaluation-plan.json') and
          key['nominal'] == digest(nominal) == load(book/'draws.json')['nominal'] and
          identity() == load(book/'draws.json')['code'] and
          set(key['actors']) == set(spec['methods']) and key['steps'] == steps,
          'Unsealed evaluation')
    for label, sha in key['actors'].items():
        model = artifact(book, label)
        check((not model and sha is None) or (model and digest(model) == sha),
              'Changed deployment '+label)
    return spec, key


def selected(spec, index):
    check(0 <= index < len(spec['sequence']), 'Bad cell number')
    group = spec['sequence'][index]
    return (group['part'], group['arm'], {n:spec['planned'][n] for n in group['trials']})


def verify_part(folder, actor_hash, nominal, assignment, role='test', scope='full'):
    item = load(folder/'protocol.json')
    check(item['trials'] == assignment and item['scope'] == scope and item['role'] == role
          and item['teacher'] == (actor_hash is None) and item['nominal'] == digest(nominal)
          and item['actor'] == actor_hash and item['code'] == identity() and
          item['max_ticks'] == 15500 and item['rate_hz'] == 20, 'Changed trial allocation')


def signature(folder, assignment, strict=True):
    files = {}
    for name in assignment:
        manifest = folder/(name+'.index.json')
        expected = load(manifest)['sha256']
        if strict:
            check(digest(archive(folder, name)) == expected, 'Episode digest mismatch')
        files[name] = digest(manifest)
    return dict(archives=files, protocol=digest(folder/'protocol.json'),
                results=digest(folder/'evaluation.json'))


def pending(folder, actor, nominal, assignment, role='test', scope='full'):
    if not folder.exists():
        freeze(folder, actor, nominal, assignment, role, scope, teacher=actor is None)
    verify_part(folder, digest(actor) if actor else None, nominal, assignment, role, scope)
    todo = [name for name in assignment if not (folder/(name+'.index.json')).exists()]
    if todo:
        check(not (folder/'evaluation.json').exists(), 'Existing results with missing recorded trials')
    return todo


def collect(folder, actor, nominal, assignment, projects, *, domain=71, jobs=4, role='test', scope='full'):
    todo = pending(folder, actor, nominal, assignment, role, scope)
    if todo:
        run(folder, actor, nominal, projects, names=todo, domain=domain, compress=True)
    verify_cell(folder, actor, nominal, assignment, jobs, role, scope)


def verify_cell(folder, actor, nominal, assignment, jobs, role='test', scope='full'):
    verify_part(folder, digest(actor) if actor else None, nominal, assignment, role, scope)
    check(all((folder/(name+'.index.json')).is_file() for name in assignment), 'Partial evidence')
    if not (folder/'verified.json').exists():
        assess(folder, actor, nominal, jobs)
    record_once(folder/'verified.json', signature(folder, assignment))


def consecutive(spec, start, count):
    """Pair adjacent ten-trial cells without reordering the frozen allocation."""
    i = start
    while i < start+count:
        pair = [i]
        if (i+1 < start+count and spec['sequence'][i]['arm'] != 'reference'
                and spec['sequence'][i+1]['arm'] != 'reference'):
            pair.append(i+1)
        yield pair
        i += len(pair)


def execute(book, path, nominal, projects, start, count=1, domain=71, jobs=4):
    spec, key = verified_plan(book, path, nominal)
    check(0 <= start < start+count <= len(spec['sequence']) and jobs > 0, 'Invalid test block')
    for pair in consecutive(spec, start, count):
        work, cells = [], []
        for i in pair:
            part, label, trials = selected(spec, i)
            folder = path/part/label
            model = artifact(book, label)
            print('Cell', i, part, label, len(trials), flush=True)
            todo = pending(folder, model, nominal, trials)
            if todo:
                work.append((folder, model, todo))
            cells.append((i, label, folder, model, trials))
        if work:
            run_group(work, nominal, projects, domain=domain)
        for i, label, folder, model, trials in cells:
            # No second dispatch at verification. An interrupted acquisition
            # leaves the original cell on disk for a deliberate resume.
            verify_cell(folder, model, nominal, trials, jobs)
            proof = load(folder/'verified.json')
            record_once(folder/'link.json', dict(ordinal=i, checkpoint=key['actors'][label],
                                                  seal=digest(path/'sealed.json'), evidence=proof))


def grid(book, path, nominal, *, strict=True):
    """Join by allocated template, never by successful episode or material name."""
    spec, key = verified_plan(book, path, nominal)
    out = {label:{} for label in spec['methods']}
    for i in range(len(spec['sequence'])):
        part, label, trials = selected(spec, i)
        folder = path/part/label
        sha = key['actors'][label]
        verify_part(folder, sha, nominal, trials)
        proof = signature(folder, trials, strict)
        check(load(folder/'verified.json') == proof and
              load(folder/'link.json') == dict(ordinal=i, checkpoint=sha, seal=digest(path/'sealed.json'),
                                               evidence=proof), 'Cell signature mismatch')
        results = load(folder/'evaluation.json')
        check(set(results) == set(trials) and not set(results).intersection(out[label]), 'Missing/duplicated cells')
        for name, r in results.items():
            check(r['name'] == name and r['spec'] == trials[name] and r['actor'] == sha and
                  r['scope'] == 'full', 'Changed evidence assignment')
        out[label].update(results)
    check(all(set(row) == set(spec['planned']) for row in out.values()), 'Unbalanced panel')
    return out, spec


def group(panel, method, names):
    if method in COMMON:
        return {method:{k:panel[method][k] for k in names}}
    check(method in TRAINED, 'Unknown method')
    return {str(s):{k:panel[method+str(s)][k] for k in names} for s in SEEDS}


def original_gate_sensitivity(base, candidate, extensions, cluster):
    """Remove the same seed on both sides for a secondary survivor comparison."""
    from v3_cycle_contrast import contrast
    excluded = {k.split('-')[0] for k in extensions}
    check(set(base)==set(candidate) and excluded and
          excluded <= {'scalar'+s for s in base}, 'Unexpected supplementary cohort')
    keep = sorted(s for s in base if 'scalar'+s not in excluded)
    data = None
    if keep:
        data = contrast({s:base[s] for s in keep},{s:candidate[s] for s in keep},
                        bootstrap=10000, seed=4105, cluster=cluster)
    return dict(excluded=sorted(excluded), retained_seeds=keep, comparison=data,
                note='Conditioning on original development success. Descriptive sensitivity only.')


def summarize(book, path, nominal, out):
    from v3_cycle_contrast import contrast
    panel, plan = grid(book, path, nominal)
    out.mkdir(parents=True, exist_ok=False)
    comparisons = [plan['main_comparison'], ('reference', 'adaptive'), ('prior', 'frozen'),
                   ('prior', 'adaptive'), ('scalar', 'adaptive'), ('fixed', 'adaptive')]
    index = {}
    extensions = load(path/'sealed.json').get('extensions',{})
    for subset, names in {**plan['groups'], 'all':list(plan['planned'])}.items():
        cluster = {k:plan['cluster'][k] for k in names}
        for base, candidate in comparisons:
            comparison = contrast(group(panel, base, names), group(panel, candidate, names),
                                  bootstrap=10000, seed=4105, cluster=cluster)
            title = f'{subset}-{candidate}-vs-{base}'
            write(out/(title+'.json'), comparison)
            index[title] = dict(sha256=digest(out/(title+'.json')), paired={
                k:comparison['paired'][k] for k in ('success_diff', 'qeff_diff_tph', 'qeff_ratio')})
        if extensions:
            separate = original_gate_sensitivity(group(panel,'scalar',names),
                                                group(panel,'adaptive',names),extensions,cluster)
            write(out/(subset+'-original-gates.json'),separate)
    write(out/'contrasts.json', index)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('book', type=Path)
    ap.add_argument('path', type=Path)
    ap.add_argument('nominal', type=Path)
    ap.add_argument('projects', nargs='*', type=Path)
    release = ap.add_mutually_exclusive_group()
    release.add_argument('--seal', action='store_true')
    release.add_argument('--exploratory-seal', action='store_true',
                         help='Require and record an adjudicated supplemental scalar validation')
    ap.add_argument('--replication', type=Path, help='Recompute or recheck every optimizer update before sealing')
    ap.add_argument('--start', type=int, default=0)
    ap.add_argument('--count', type=int, default=1)
    ap.add_argument('--domain', type=int, default=71)
    ap.add_argument('--jobs', type=int, default=4)
    ap.add_argument('--summarize', type=Path)
    a = ap.parse_args()
    if a.replication:
        from v3_cycle_reproduce import reproduce
        for method in (*TRAINED, 'frozen'):
            for seed in SEEDS:
                reproduce(a.book, a.nominal, a.replication, method, seed, len(CURRICULUM), a.jobs)
    if a.seal:
        release_steps(a.book)
        seal(a.book, a.nominal, a.path)
    if a.exploratory_seal:
        check(a.replication is not None, 'Supplement requires complete optimizer reproduction')
        exploratory_seal(a.book,a.path,a.nominal)
    if a.projects:
        execute(a.book, a.path, a.nominal, a.projects, a.start, a.count, a.domain, a.jobs)
    if a.summarize:
        summarize(a.book, a.path, a.nominal, a.summarize)


if __name__ == '__main__':
    main()
