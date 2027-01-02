"""Mean-action comparison of two matched last updates. No selection by test score."""
import argparse
import csv
import io
from pathlib import Path

from v3_cycle_contrast import contrast
from v3_cycle_diagnostics import flat
from v3_cycle_factor import metrics
from v3_cycle_horizon import SEEDS, register
from v3_cycle_replay import load
from v3_cycle_run import digest, run_group
from v3_cycle_testbench import collect, grid, pending, signature, verify_cell, verify_part
from v3_cycle_train import record_once
from v3_dataset import check


def validate_model(book, root, seed):
    path = root/str(seed)
    info = load(path/'update.json')
    u = load(book/str(seed)/'adaptive/save08/update.json')
    model = path/'actor.npz'
    check(info['plan'] == digest(root/'plan.json') and info['seed'] == seed and
          info['parent'] == u['behavior'] and info['original'] == u['actor'] and
          info['exact_original'] and info['same_value_state'] and info['alternative_gae'] == 1. and
          info['actor_opt'] == digest(path/'actor_opt.pt') and info['actor'] == digest(model) and
          all(info[k] == u[k] for k in ('price', 'rollout', 'evidence')) and
          load(path/'replication.json') == dict(update=digest(path/'update.json'), exact=True),
          'Unverified or unmatched last update')
    return model


def development(book, nominal, projects, jobs):
    root, plan = register(book, nominal)
    check(projects and jobs > 0 and not (book.parent/'confirm').exists() and
          not (root/'sealed.json').exists(), 'Only pre-test development is allowed')
    for s in SEEDS:
        model = validate_model(book, root, s)
        collect(root/'dev'/str(s), model, nominal, plan['dev'], projects, jobs=jobs, role='dev')


def verified(folder, model, nominal, assignment, role):
    sha = digest(model)
    verify_part(folder, sha, nominal, assignment, role=role)
    trace = signature(folder, assignment)
    check(trace == load(folder/'verified.json'), 'Changed physical verification')
    results = load(folder/'evaluation.json')
    check(set(results) == set(assignment) and all(
        r['name'] == k and r['actor'] == sha and r['scope'] == 'full' and
        r['spec'] == assignment[k] and r['spec']['sample'] is None and
        type(r['course_pass']) is bool and (not r['course_pass'] or r['exit_ok']) and
        r['physical']['lpv_solves'] == 0 for k, r in results.items()),
        'Mismatched or unverified deployment')
    return trace, results


def gate(data, threshold):
    check(len(data) == 8 and threshold == .8, 'Original gate required')
    passed = sum(r['course_pass'] for r in data.values())
    return dict(passed=passed, n=len(data), advance=passed/len(data) >= threshold)


def close(book, nominal, create=False):
    root, plan = register(book, nominal)
    steps, actors = {}, {}
    for s in SEEDS:
        model = validate_model(book, root, s)
        trace, rows = verified(root/'dev'/str(s), model, nominal, plan['dev'], 'dev')
        outcome = gate(rows, plan['gate'])
        steps[str(s)] = dict(**outcome, evidence=trace, actor=digest(model),
                             replay=digest(root/str(s)/'replication.json'))
        if outcome['advance']:
            actors[str(s)] = digest(model)
    order = [[str(s), k] for s, k in plan['order'] if str(s) in actors]
    key = dict(plan=digest(root/'plan.json'), steps=steps, actors=actors, order=order)
    file = root/'sealed.json'
    if create:
        check(not (book.parent/'confirm').exists() and not (root/'test').exists(),
              'Cannot seal after exposure')
        record_once(file, key)
    check(load(file) == key, 'Changed last-update deployment')
    return root, key


def test(book, nominal, projects, start, count, jobs):
    root, key = close(book, nominal)
    _, design = grid(book, book.parent/'confirm', nominal)
    order = key['order']
    check(projects and jobs > 0 and 0 <= start < start+count <= len(order), 'Invalid deployment')
    assignments = {k:design['planned'][k] for k in sorted(design['groups']['unseen'])}
    models = {s:root/s/'actor.npz' for s in key['actors']}
    todo = {s:set(pending(root/'test'/s, v, nominal, assignments)) for s, v in models.items()}
    check(not any(k in todo[s] for s, k in order[:start]), 'Omitted exposure')
    work = [(root/'test'/s, models[s], [k]) for s, k in order[start:start+count] if k in todo[s]]
    if work:
        run_group(work, nominal, projects)
    if start+count == len(order):
        for s, model in models.items():
            verify_cell(root/'test'/s, model, nominal, assignments, jobs)


def summarize(book, nominal):
    root, key = close(book, nominal)
    grid_rows, plan = grid(book, book.parent/'confirm', nominal)
    templates = sorted(plan['groups']['unseen'])
    tasks = {k:plan['planned'][k] for k in templates}
    cluster = {k:plan['cluster'][k] for k in templates}
    source, alt, proof, rows = {}, {}, {}, []
    for s in key['actors']:
        source[s] = {k:grid_rows['adaptive'+s][k] for k in templates}
        proof[s], alt[s] = verified(root/'test'/s, root/s/'actor.npz', nominal, tasks, 'test')
        for k in templates:
            rows.append(dict(flat('full-return-'+s, cluster[k], alt[s][k], 155.),
                             index_sha256=proof[s]['archives'][k]))
    report = dict(seeds=list(key['actors']), complete=len(key['actors']) == len(SEEDS), evidence=proof,
                  seal=digest(root/'sealed.json'), primary=digest(book.parent/'confirm/sealed.json'),
                  comparison=None)
    if rows:
        data = io.StringIO(newline='')
        output = csv.DictWriter(data, fieldnames=list(rows[0]))
        output.writeheader()
        output.writerows(rows)
        table = root/'rollouts.csv'
        if not table.exists():
            with table.open('xb') as f:
                f.write(data.getvalue().encode())
        check(table.read_bytes() == data.getvalue().encode(), 'Changed alternate results')
        comp = contrast(source, alt, cluster=cluster)
        report.update(comparison=comp, table=digest(table), metrics={
            name:metrics([r for batch in data.values() for r in batch.values()])
            for name, data in [('original', source), ('alternative', alt)]})
        print('Last lambda=1 minus .995', comp['paired']['qeff_diff_tph'])
    record_once(root/'report.json', report)
    print('Paired deployments', len(rows))


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('book', type=Path)
    cli.add_argument('nominal', type=Path)
    cli.add_argument('projects', nargs='*', type=Path)
    cli.add_argument('--mode', choices=('dev', 'seal', 'test', 'summarize'), required=True)
    cli.add_argument('--start', type=int, default=0)
    cli.add_argument('--count', type=int, default=1)
    cli.add_argument('--jobs', type=int, default=4)
    a = cli.parse_args()
    if a.mode == 'dev':
        development(a.book, a.nominal, a.projects, a.jobs)
    elif a.mode == 'test':
        test(a.book, a.nominal, a.projects, a.start, a.count, a.jobs)
    else:
        check(not a.projects, 'Unexpected workers')
        if a.mode == 'seal':
            _, seal = close(a.book, a.nominal, True)
            print('Eligible', list(seal['actors']), 'Trials', len(seal['order']))
        else:
            summarize(a.book, a.nominal)
