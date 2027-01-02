"""Compare the pilot update to its unchanged parent on the companion test allocation.

The baseline executions are the original companion records. Do not count them
twice or attribute a change in performance to either parameter in isolation.
"""
import argparse
from pathlib import Path
from v3_cycle_contrast import contrast
from v3_cycle_diagnostics import flat
from v3_cycle_episode_panel import evidence, seal
from v3_cycle_mass_panel import verified
from v3_cycle_mass_report import outcomes, write_table
from v3_cycle_replay import load
from v3_cycle_run import digest
from v3_cycle_train import record_once
from v3_dataset import check


def summary(rows):
    group = outcomes(rows)
    group['estimate_stops'] = sum('Insufficient load from lift-force estimate' in
                                  r['physical']['errors'] for r in rows)
    group['sustained'] = sum(r['physical']['peak_overload_ticks'] > 25 for r in rows)
    return group


def summarize(inputs):
    book, nominal, previous, root = inputs
    plan,update,gate = seal(inputs)
    companion = load(previous/'plan.json')
    report = load(previous/'report.json')
    check(report['plan'] == plan['source'] and report['seal'] == gate['previous'],
          'Wrong original comparison')
    groups = dict(original={},level={},updated={})
    proof, records = {}, []
    for s in gate['seeds']:
        for mode in ('original','level'):
            label = mode+s
            rows,proof[label] = verified(book,nominal,previous,companion,'test',label)
            check(proof[label] == report['evidence'][label], 'Changed comparator')
            groups[mode][s] = rows
        rows,proof['updated'+s] = evidence(root/'test'/s,update['models'][s],nominal,plan['test'],'test')
        groups['updated'][s] = rows
        for k,r in sorted(rows.items()):
            item = flat('updated'+s,plan['cluster'][k],r,155.)
            records.append(dict(item,index_sha256=proof['updated'+s]['archives'][k]))
    check(len(records) == len(gate['order']), 'Missing paired test')
    result = dict(seal=digest(root/'sealed.json'),source=digest(previous/'report.json'),
                  reused='Unchanged companion records. Deployment batches differ in time.',
                  unit='Eight independent training pairs per seed. Six pose clusters in deployment.',
                  seeds=gate['seeds'],evidence=proof,primary=None,secondary=None)
    if records:
        result['table'] = write_table(root/'rollouts.csv',records)
        result['metrics'] = {name:summary([r for rows in panel.values() for r in rows.values()])
                             for name,panel in groups.items()}
        for label,base in [('primary','original'), ('secondary','level')]:
            result[label] = contrast(groups[base],groups['updated'],cluster=plan['cluster'],
                                     seed=plan['resampling'],bootstrap=plan['bootstrap'])
            print('Updated minus',base,result[label]['paired']['qeff_diff_tph'])
    record_once(root/'report.json',result)
    return result


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    for key in ('book','nominal','previous','root'):
        cli.add_argument(key,type=Path)
    opt = cli.parse_args()
    summarize((opt.book,opt.nominal,opt.previous,opt.root))
