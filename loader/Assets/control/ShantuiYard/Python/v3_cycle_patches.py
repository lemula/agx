"""Station-stratified contact check with the *other* heap fixed.

The fixture needs two distinct patches. Relative to a common sand reference,
S01 also changes the unvisited heap. Use the ordinary material of each site
as the local reference and check the measured opposite patch on every run.
This secondary analysis never replaces the sealed performance comparison.
"""
import argparse
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

from v3_cycle_design import SEEDS
from v3_cycle_diagnostics import material_pairs
from v3_cycle_leakage import analyze
from v3_cycle_run import HELD_OUT, digest
from v3_cycle_testbench import grid
from v3_cycle_train import record_once
from v3_dataset import check

REFERENCE = {'S': ('S02', 'sand', 'rock'), 'R': ('S01', 'rock', 'sand')}


def paired(plan, root, label, program, medium):
    check(program in REFERENCE and medium in HELD_OUT, 'Choose a station and an unseen preset')
    site, control, other = REFERENCE[program]
    pairs = material_pairs(plan, root, label, control, medium)
    assignments = {k:v for k,v in pairs.items() if plan['planned'][v[0].name]['program'] == program}
    check(len(assignments) == 4 and len({k[:2] for k in assignments}) == 4, 'Wrong strata')
    return assignments, site, control, other


def verify(data, opposite, control, medium):
    check(data['templates'] == len(data['pairs']) == 4 and data['media'] == [control, medium],
          'Mismatched comparison')
    check(all(x['geometry']['other_media'] == [opposite, opposite] for x in data['pairs'].values()),
          'Unvisited heap changed')


def run_one(context):
    label, program, medium, assignments, site, control, other = context
    result = analyze(assignments, bootstrap=10000)
    verify(result, other, control, medium)
    result.update(station=site, opposite=other, label=label)
    return f'{label}-{program}-{medium}', result


def summarize(book, test, nominal, out, jobs):
    check(jobs > 0, 'Invalid workers')
    panel, plan = grid(book, test, nominal)
    tasks = []
    for label in ['reference','frozen']+['adaptive'+str(s) for s in SEEDS]:
        for station in REFERENCE:
            for medium in sorted(HELD_OUT):
                group = paired(plan, test, label, station, medium)
                assignments, site, control, other = group
                for a,b in assignments.values():
                    for name,m in ((a.name,control), (b.name,medium)):
                        r = panel[label][name]['material']
                        check((r['site'],r['medium'],r['other_medium']) == (site,m,other),
                              'Changed station or surrounding material')
                tasks.append((label, station, medium, *group))
    out.mkdir(exist_ok=True, parents=True)
    proof = {}
    with ProcessPoolExecutor(jobs) as pool:
        for name,result in pool.map(run_one, tasks):
            target = out/(name+'.json')
            record_once(target, result)
            proof[name] = digest(target)
            print(name, result['geometry_exact_pairs'], result['leakage']['identical_input_pairs'],
                  result['summary']['fixed_command_ms']['250']['pairs'], flush=True)
    record_once(out/'audit.json', dict(seal=digest(test/'sealed.json'), records=proof,
                note='Same opposite heap within each pair. Each site has a different local reference.'))


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    for key in ('book', 'test', 'nominal', 'out'):
        cli.add_argument(key, type=Path)
    cli.add_argument('--jobs', type=int, default=4)
    args = cli.parse_args()
    summarize(args.book, args.test, args.nominal, args.out, args.jobs)
