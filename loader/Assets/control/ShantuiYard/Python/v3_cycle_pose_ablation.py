"""Fresh paired PPO vs. zero actor learning rate after the first study.

The original actors, engineering priors and all checks remain fixed. This
is a new pose panel on observed material presets, not a new blind material
test. Randomize runs within each physical template on a single replica.
"""
import argparse
from hashlib import sha256
import json
import tarfile
from pathlib import Path
from collections import Counter

import numpy as np

from v3_cycle_archive import archive, open_prefix
from v3_cycle_contrast import contrast
from v3_cycle_courses import SEEDS
from v3_cycle_design import artifact, final_check, MARK
from v3_cycle_factor import metrics
from v3_cycle_recovery import teardown
from v3_cycle_replay import file, load
from v3_cycle_robustness import physical_only
from v3_cycle_run import HELD_OUT, digest, identity, run_group, trial
from v3_cycle_testbench import group, pending, signature, verified_plan, verify_cell, verify_part
from v3_cycle_train import record_once
from v3_dataset import check

HEIGHTS = (.916, 1.019, 1.099)
ARMS = ('frozen', *('adaptive'+str(s) for s in SEEDS))
REJECTION = 'Insufficient load from lift-force estimate'


def design():
    """Six independent pose and noise draws. Every arm sees every template."""
    rng = np.random.default_rng(1951089)
    tasks = {}
    for i, height in enumerate(HEIGHTS, 1):
        for j, route in enumerate(('S','R')):
            pose = (np.array([-10.,-12.8,0.]) +
                    rng.uniform([-0.12,-0.12,-0.018],[0.12,0.12,0.018])).round(6).tolist()
            seed = 64137477+2*(i-1)+j
            for medium in sorted(HELD_OUT):
                k = f'h{i}'+route+MARK[medium]
                tasks[k] = trial(route, medium, height, seed, spawn=pose)
    check(len(tasks)==18 and len(set(tuple(x['spawn']) for x in tasks.values()))==6,
          'Expected six independent poses')
    # Latin blocks bound the imbalance by ordinal position to one.
    order = []
    names = rng.permutation(sorted(tasks)).tolist()
    for j in range(0, len(names), 4):
        modes = rng.permutation(ARMS).tolist()
        for k, shift in zip(names[j:j+4], rng.permutation(4)):
            order.extend([[modes[(i+shift)%4], k] for i in range(4)])
    check(Counter(map(tuple,order))==Counter((m,k) for m in ARMS for k in tasks), 'Bad order')
    return dict(test=tasks,cluster={k:k[:-1] for k in tasks},order=order,
                primary='Final PPO minus frozen. Strict net qualified t/h on all six clusters.',
                score='Each strict failure charges zero kg and 155 s. Shared frozen base counted once.',
                timing='Run consecutive blocks of four on one worker. Preserve every scored failure.',
                inference='Cross three paired policy seeds with six pose-route clusters, all materials intact.',
                sensitivity='Recognize physical completion only after verified post-quit cleanup failure. '
                            'Leave one route-pose cluster out at a time. Never replace the strict result.',
                other='Report assigned completion, corrected ticks, low lift estimates, high-heap lift '
                      'and number observed. Diagnostic only, not separate superiority claims.',
                limitations='After prior tests. Original checkpoints and known material presets. '
                            'No inference about new material families or a different site.',
                bootstrap=10000, resampling=7451023)


def scenarios(obj):
    """Find task records in a nested plan, excluding unassigned policy parameters."""
    if isinstance(obj,dict):
        if {'seed','medium','spawn','program'}<=obj.keys():
            yield obj
        else:
            for value in obj.values():
                yield from scenarios(value)
    elif isinstance(obj,list):
        for value in obj:
            yield from scenarios(value)


def disjoint(plan, previous):
    current=list(plan['test'].values())
    poses={tuple(t['spawn']) for t in current}
    noise={t['seed'] for t in current}
    result={}
    for label, spec in previous.items():
        cases=list(scenarios(spec))
        check(cases and not any(v['seed'] in noise or tuple(v['spawn']) in poses for v in cases),
              'Missing or reused assignments in '+label)
        result[label]=len(cases)
    return result


def prepare(book, nominal, followup, shock, out, create=False):
    root=book.parent
    sources=dict(training=book/'draws.json', primary=book/'evaluation-plan.json',
                 poses=root/'stress/plan.json', mass=followup/'plan.json', shock=shock/'plan.json')
    check(all(not out.resolve().is_relative_to(f.parent.resolve()) and
              not f.resolve().is_relative_to(out.resolve()) for f in sources.values()),
          'Use a separate directory for the new panel')
    plan=design()
    plan['previous']=disjoint(plan,{k:load(p) for k,p in sources.items()})
    main,key=verified_plan(book, root/'confirm', nominal)
    check(main['main_comparison']==['frozen','adaptive'], 'Changed primary comparison')
    for family in ('frozen','adaptive'):
        for s in SEEDS:
            label=family+str(s)
            check(final_check(book,family,s)==key['steps'][label], 'Changed training or developer gate')
    models={m:artifact(book,m) for m in ARMS}
    tags={m:digest(p) for m,p in models.items()}
    check(len(set(tags.values()))==4 and all(tags[m]==key['actors'][m] for m in ARMS),
          'Use the four unmodified main weights')
    dependencies=('pose_ablation','archive','contrast','courses','design','factor','recovery',
                  'replay','robustness','run','testbench','train','batch','audit')
    plan.update(actors=tags,source={k:digest(p) for k,p in sources.items()},
                seal=digest(root/'confirm/sealed.json'),nominal=digest(nominal),control=identity(),
                scripts={k:digest(Path(__file__).with_name('v3_cycle_'+k+'.py')) for k in dependencies})
    if create:
        out.mkdir(parents=True,exist_ok=False)
        record_once(out/'plan.json',plan)
    check(load(out/'plan.json')==plan,'Changed weights, prior assignments or code')
    return plan,models


def remaining(order, todo):
    """Resumption cannot reorder a partially completed block."""
    check(set(todo)<=set(map(tuple,order)), 'Unassigned rollout')
    pending_rows=order[len(order)-len(todo):]
    check(len(todo)==len(set(todo)) and set(todo)==set(map(tuple,pending_rows)),
          'Gap in the randomized order')
    return pending_rows


def deploy(plan, models, nominal, out, project, jobs):
    check(jobs>=1 and not (out/'report.json').exists(),'A score cannot be redeployed')
    todo=[(m,k) for m in ARMS for k in pending(out/m, models[m], nominal, plan['test'])]
    items=remaining(plan['order'],todo)
    if items:
        run_group([(out/m,models[m],[k]) for m,k in items],nominal,[project])
    for m in ARMS:
        verify_cell(out/m,models[m],nominal,plan['test'],jobs)


def compare(panel, plan):
    names=sorted(plan['test'])
    for m in ARMS:
        check(sorted(panel[m])==names and all(r['spec']==plan['test'][k] and
              r['actor']==plan['actors'][m] for k,r in panel[m].items()), 'Unpaired or incomplete grid')
    return contrast(group(panel,'frozen',names),group(panel,'adaptive',names),
                    cluster=plan['cluster'],bootstrap=plan['bootstrap'],seed=plan['resampling'])


def omission(panel,plan):
    rows={}
    for label in sorted(set(plan['cluster'].values())):
        names=[k for k,v in plan['cluster'].items() if v!=label]
        def rate(arms):
            return metrics([panel[m][k] for m in arms for k in names])['qeff_tph']
        rows[label]=rate(ARMS[1:])-rate(ARMS[:1])
    return rows


def outcome(rows):
    return dict(metrics(rows),physical=sum(r['physical']['pass'] for r in rows),
                stopped=sum(REJECTION in r['physical']['errors'] for r in rows),
                tipped=sum(r['physical']['tipped'] for r in rows),
                abnormal=sum(not r['exit_ok'] for r in rows))


def timing(order, runs):
    """Compare archived terminal receipt clocks with the serial assignment.

    The host clock is a diagnostic, not an external timestamp or score filter.
    """
    check(len(order)==len(runs)==len(set(map(tuple,order))) and
          set(map(tuple,order))==set(runs), 'Missing or duplicate terminal clock')
    timing_rows=[]
    for m,k in order:
        data=dict(runs[m,k])
        end=data['finished']
        gap=end-data['runtime_s']-timing_rows[-1]['finished'] if timing_rows else None
        timing_rows.append(dict(data,arm=m,name=k,gap=gap))
    return dict(receipts=timing_rows,ascending=all(v['finished']>u['finished']
                for u,v in zip(timing_rows,timing_rows[1:])),
                conflict=sum(r['gap'] is not None and r['gap']<-.01 for r in timing_rows))


def clock(folder, k, r, protocol):
    name=k+'.run.json'
    with tarfile.open(archive(folder,k),'r:xz') as tar:
        member=tar.getmember(name)
        check(member.isfile() and 0<member.size<32768, 'Invalid run clock')
        with tar.extractfile(member) as src:
            raw=src.read()
        receipt=json.loads(raw)
    check(sha256(raw).hexdigest()==load(folder/(k+'.index.json'))['members'][name]
          and receipt['name']==k and receipt['protocol_sha256']==protocol
          and receipt['unity']==r['unity'] and receipt['runtime_s']>0.,
          'Unrelated or missing run clock')
    return dict(finished=member.mtime, runtime_s=receipt['runtime_s'],
                sha256=sha256(raw).hexdigest())


def summarize(plan, nominal, out):
    trial, alternative, proof, exits = {}, {}, {}, {}
    clocks={}
    for m in ARMS:
        folder=out/m
        verify_part(folder,plan['actors'][m],nominal,plan['test'])
        proof[m]=signature(folder,plan['test'])
        check(load(folder/'verified.json')==proof[m], 'Changed sensor stream or audit')
        trial[m]=load(folder/'evaluation.json')
        alternative[m]={}
        for k,r in trial[m].items():
            check(k==r['name'] and r['scope']=='full' and r['physical']['lpv_solves']==0 and
                  r['passed']==(r['exit_ok'] and r['physical']['pass']), 'Unverified receipt')
            clocks[m,k]=clock(folder,k,r,proof[m]['protocol'])
            recover=False
            if not r['exit_ok']:
                with open_prefix(folder,k) as prefix:
                    log=file(prefix,'log')
                    raw=log.read_bytes()
                    recover=physical_only(r,raw,155.)
                    exits[m+'/'+k]=dict(log=digest(log),unity=r['unity'],physical=r['physical']['pass'],
                                         post_quit=teardown(r,raw),qualifies=recover)
            # Accounting-only projection. Do not change the process code or the independent score.
            alternative[m][k]=dict(actor=r['actor'],scope=r['scope'],kg=r['kg'],seconds=r['seconds'],
                                   spec=r['spec'],passed=r['passed'] or recover)
    strict=compare(trial,plan)
    recovery=compare(alternative,plan)
    results={}
    for label,arms in [('frozen',ARMS[:1]),('adaptive',ARMS[1:])]:
        series=[r for m in arms for r in trial[m].values()]
        results[label]=dict(all=outcome(series),highest=outcome([r for r in series
                            if r['spec']['height']==HEIGHTS[-1]]))
    report=dict(plan=digest(out/'plan.json'),proof=proof,strict=strict,exits=exits,
                sensitivity=recovery,omit=omission(trial,plan),summary=results,
                timing=timing(plan['order'],clocks))
    record_once(out/'report.json', report)
    for name, data in [('strict',strict),('post-quit sensitivity',recovery)]:
        print(name,data['paired']['qeff_diff_tph'])
    return report


if __name__=='__main__':
    cli=argparse.ArgumentParser(description=__doc__)
    for arg in ('book','nominal','followup','shock','out'):
        cli.add_argument(arg,type=Path)
    cli.add_argument('mode',choices=('prepare','check','deploy','report'))
    cli.add_argument('--project',type=Path)
    cli.add_argument('--jobs',type=int,default=2)
    opt=cli.parse_args()
    check((opt.mode=='deploy')==(opt.project is not None),'Deployment requires exactly one replica')
    p,models=prepare(opt.book,opt.nominal,opt.followup,opt.shock,opt.out,create=opt.mode=='prepare')
    print('Fresh PPO pose panel',digest(opt.out/'plan.json'))
    if opt.mode=='deploy':
        deploy(p,models,opt.nominal,opt.out,opt.project,opt.jobs)
    if opt.mode=='report':
        summarize(p,opt.nominal,opt.out)
