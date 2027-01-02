"""A new matched pilot for one update in parameter space.

Every simulator run still consumes one stationary four-output recurrent actor.
Only dry sand and rock supply gradients. The original action-level PPO panel
and the auxiliary readout experiment keep their own protocols and scores.
"""
import argparse
from pathlib import Path
from tempfile import TemporaryDirectory
import numpy as np

import v3_cycle_episode_search as search
from v3_cycle_courses import SEEDS
from v3_cycle_design import artifact
from v3_cycle_mass_head import variant
from v3_cycle_mass_panel import closure as previous_gate, registration
from v3_cycle_objective import LIMIT, MASS
from v3_cycle_replay import load
from v3_cycle_run import digest, identity, run_group, trial
from v3_cycle_testbench import pending, signature, verify_cell, verify_part
from v3_cycle_train import record_once
from v3_dataset import check


def assignments(seed, index):
    rng = np.random.default_rng([43102,seed])
    perturb = np.random.default_rng([28203,seed]).standard_normal((8,2))
    pairs = []
    for lo,hi in ((.901,.948), (1.055,1.099)):
        for site in ('S','R'):
            for medium in ('sand','rock'):
                height = round(float(rng.uniform(lo,hi)),6)
                yaw = rng.uniform([-.06,-.045,-.008],[.06,.045,.008])
                pose = (np.array([-10.,-12.8,0.])+yaw).round(6).tolist()
                j = len(pairs)
                task = trial(site,medium,height,78320000+10*index+j,spawn=pose)
                pairs.append(dict(direction=perturb[j].tolist(),task=task))
    return pairs


def schedule(seeds, dev, tests):
    rng = np.random.default_rng(780087)
    order = []
    for j in rng.permutation(len(seeds)*8):
        s, i = seeds[j//8], int(j%8)
        order.extend([f'e{s}{i}'+sign for sign in rng.permutation(['P','N'])])
    def shuffled(inputs):
        items = [[s,k] for s in seeds for k in sorted(inputs)]
        return [items[j] for j in rng.permutation(len(items))]
    return dict(pilot=order, dev=shuffled(dev), test=shuffled(tests))


def base_model(book, s, training):
    path = artifact(book, 'adaptive'+s)
    check(digest(path) == training['seeds'][s]['actors']['original'], 'Different trained parent')
    with np.load(path, allow_pickle=False) as archive:
        return dict(archive)


def model(parent, training, s, draw, directory, label):
    average = np.mean([v['kg'] for v in training['examples']])
    changes = search.coefficients(parent,training['seeds'][s],average,draw)
    return variant(parent,changes,directory,label,training['nominal'])


def sample_models(book, training, tasks, directory):
    result = {}
    for s, group in tasks.items():
        parent = base_model(book,s,training)
        for j, pair in enumerate(group):
            for sign,number in (('P',1.),('N',-1.)):
                label = f'e{s}{j}'+sign
                draw = np.array(pair['direction'])*number
                result[label] = model(parent, training, s, draw, directory, label)
                check(result[label] != training['seeds'][s]['actors']['original'], 'No perturbation')
    check(len(result) == len(set(result.values())) == 48, 'Missing draw or repeated actor')
    return result


def build(book, nominal, previous, root, create=False):
    check(not (root.resolve().is_relative_to(previous.resolve()) or
               previous.resolve().is_relative_to(root.resolve()) or
               root.resolve().is_relative_to(book.resolve().parent) or
               book.resolve().is_relative_to(root.resolve())), 'Independent output required')
    prior = registration(book, nominal, previous)
    training = load(previous/'fit.json')
    seeds = list(map(str,SEEDS))
    prices, history = {}, {}
    for s in seeds:
        entry = artifact(book,'adaptive'+s).parent/'update.json'
        data = load(entry)
        check(data['actor'] == prior['actors']['original'+s] and data['method'] == 'adaptive' and
              data['number'] == 8 and data['seed'] == int(s), 'Price origin')
        prices[s] = data['price_next']*MASS/(LIMIT*.01)
        history[s] = digest(entry)
    draws = {s:assignments(int(s),i) for i,s in enumerate(seeds)}
    order = schedule(seeds,prior['dev'],prior['test'])
    tags = ('episode_panel', 'episode_search', 'episode_report', 'mass_panel', 'mass_head', 'mass_report',
            'archive', 'batch', 'testbench', 'run', 'objective', 'contrast', 'replay', 'audit')
    code = {k:digest(Path(__file__).with_name('v3_cycle_'+k+'.py')) for k in tags}
    plan = dict(seeds=seeds, known=draws, price_kg_s=prices, parent=history, order=order,
                scope='Separate post hoc pilot. Not evidence for primary PPO efficacy or state-dependence.',
                design='One N(0,I2) perturbation and its negative for each of 8 independent training pairs. '
                       'Each cycle has a single deterministic network. No stochastic actuator noise.',
                utility='Credited kilograms minus parent price times charged seconds. Zero kg, 155 s per failure.',
                rule='One full-batch clipped marginal likelihood optimization. Baseline excludes both signs. '
                     'Deployment requires 7 of 8 known completions and eligibility in the companion panel. '
                     'No replacement. Execute after the companion test, reuse its original evidence.',
                primary='Updated mean minus unchanged PPO08 net t/h. Six pose-route clusters within each seed.',
                secondary='Updated mean minus uniform logit shift. Neither average depth nor exploration is matched.',
                dev=prior['dev'],test=prior['test'],cluster=prior['cluster'],threshold=7,
                model=identity(),source=digest(previous/'plan.json'),fit=digest(previous/'fit.json'),
                nominal=digest(nominal),code=code,bootstrap=10000,resampling=475008,
                scales=[search.OFFSET_SCALE,search.RESPONSE_SCALE],kl_max=.5*search.RADIUS**2,
                epochs=search.EPOCHS,step=search.STEP,backtrack=search.BACKTRACK,
                utility_scale=search.UTILITY_SCALE_KG,clip=search.BAND)
    if create:
        check(not root.exists() and not any((previous/f).exists() for f in ('dev','test','sealed.json')),
              'Register before companion development')
        with TemporaryDirectory(prefix='cycle-perturb-') as temp:
            digests = sample_models(book,training,draws,Path(temp))
        root.mkdir(parents=True)
        record_once(root/'plan.json',dict(plan,draws=digests))
    locked = load(root/'plan.json')
    check(locked == dict(plan,draws=locked['draws']) and set(locked['draws']) == set(order['pilot']) and
          len(set(locked['draws'].values())) == 48, 'Changed pilot design')
    return locked, training


def known(plan, label):
    return {label:plan['known'][label[1:4]][int(label[4])]['task']}


def evidence(folder, sha, nominal, mapping, role):
    verify_part(folder,sha,nominal,mapping,role)
    proof = signature(folder,mapping)
    rows = load(folder/'evaluation.json')
    check(proof == load(folder/'verified.json') and set(rows) == set(mapping) and
          all(r['spec'] == mapping[k] and r['actor'] == sha and r['name'] == k and
              r['scope'] == 'full' and r['physical']['lpv_solves'] == 0 and
              r['spec']['sample'] is None for k,r in rows.items()), 'Different evidence or policy')
    return rows,proof


def pilot(inputs,projects,jobs):
    book,nominal,previous,root = inputs
    plan,training = build(*inputs)
    check(not (root/'update.json').exists() and not (previous/'test').exists(), 'Already exposed')
    order = plan['order']['pilot']
    with TemporaryDirectory(prefix='cycle-perturb-') as temp:
        weights = sample_models(book,training,plan['known'],Path(temp))
        check(weights == plan['draws'], 'Changed sample weights')
        for start in range(0,len(order),12):
            block = order[start:start+12]
            queue = []
            for label in block:
                actor = Path(temp)/(label+'.npz')
                folder = root/'pilot'/label
                todo = pending(folder,actor,nominal,known(plan,label),role='pilot')
                if todo:
                    queue.append((folder,actor,todo))
            if queue:
                run_group(queue,nominal,projects)
            for label in block:
                folder = root/'pilot'/label
                model_path = Path(temp)/(label+'.npz')
                verify_cell(folder,model_path,nominal,known(plan,label),jobs,role='pilot')
                evidence(folder,weights[label],nominal,known(plan,label),'pilot')


def recompute(inputs, plan, training, dest):
    book,nominal,previous,root = inputs
    reports, proof, models = {}, {}, {}
    for s, block in plan['known'].items():
        plus,minus = [],[]
        for j in range(len(block)):
            for sign,side in [('P',plus),('N',minus)]:
                label = f'e{s}{j}'+sign
                rows,proof[label] = evidence(root/'pilot'/label,plan['draws'][label],
                                             nominal,known(plan,label),'pilot')
                side.append(rows[label])
        reports[s] = search.update([g['direction'] for g in block],plus,minus,plan['price_kg_s'][s])
        parent = base_model(book,s,training)
        models[s] = model(parent, training, s, reports[s]['means'], dest, 'mean'+s)
    return dict(plan=digest(root/'plan.json'),evidence=proof,updates=reports,models=models)


def fit(inputs, create=False):
    book,nominal,previous,root = inputs
    plan, training = build(*inputs)
    if create:
        check(not any((root/f).exists() for f in ('dev','test','sealed.json')) and
              not (previous/'test').exists(), 'No update after development')
        update = recompute(inputs,plan,training,root)
        record_once(root/'update.json',update)
    with TemporaryDirectory(prefix='cycle-reproduce-') as temp:
        replica = recompute(inputs,plan,training,Path(temp))
        check(replica == load(root/'update.json') and all(digest(root/('mean'+s+'.npz')) == key
              for s,key in replica['models'].items()), 'Nonreproducible parameter update')
        check(sample_models(book, training, plan['known'], Path(temp)) == plan['draws'],
              'Behavior weights changed')
    receipt = dict(update=digest(root/'update.json'),exact=True)
    if create:
        record_once(root/'replication.json',receipt)
    check(load(root/'replication.json') == receipt, 'Replication receipt missing')
    return plan,replica


def selection(plan, companion, development):
    statuses = {s:development[s]['passed'] for s in plan['seeds']}
    check(all(type(v) is int and 0 <= v <= len(plan['dev']) for v in statuses.values()), 'Bad gate')
    eligible = [s for s,v in statuses.items() if s in companion['seeds'] and v >= plan['threshold']]
    return eligible, [[s,k] for s,k in plan['order']['test'] if s in eligible]


def seal(inputs, create=False):
    book,nominal,previous,root = inputs
    plan,update = fit(inputs)
    _,other = previous_gate(book,nominal,previous)
    dev = {}
    for s,sha in update['models'].items():
        rows, proof = evidence(root/'dev'/s,sha,nominal,plan['dev'],'dev')
        dev[s] = dict(passed=sum(r['passed'] for r in rows.values()),proof=proof)
    eligible, order = selection(plan,other,dev)
    decision = dict(development=dev,seeds=eligible,order=order,plan=update['plan'],
                    previous=digest(previous/'sealed.json'),update=digest(root/'update.json'),
                    replication=digest(root/'replication.json'))
    if create:
        check(not (root/'test').exists() and not (previous/'test').exists(), 'Seal before deployment')
        record_once(root/'sealed.json',decision)
    check(load(root/'sealed.json') == decision, 'Different paired release')
    return plan,update,decision


def deploy(inputs,role,projects,jobs):
    book,nominal,previous,root = inputs
    if role == 'dev':
        check(not (root/'sealed.json').exists() and not (previous/'test').exists(), 'Development closed')
        plan,update = fit(inputs)
        seeds,order = plan['seeds'],plan['order']['dev']
    else:
        plan,update,gate = seal(inputs)
        seeds,order = gate['seeds'],gate['order']
        check(role == 'test' and load(previous/'report.json')['seal'] == gate['previous'],
              'Close companion study first')
    running = {}
    for s in seeds:
        p = root/role/s
        actor = root/('mean'+s+'.npz')
        check(digest(actor) == update['models'][s], 'Wrong checkpoint')
        todo = pending(p,actor,nominal,plan[role],role=role)
        running[s] = (p,actor,set(todo))
    queue = [(running[s][0],running[s][1],[k]) for s,k in order if k in running[s][2]]
    if queue:
        run_group(queue,nominal,projects)
    for s,(p,actor,todo) in running.items():
        verify_cell(p,actor,nominal,plan[role],jobs,role=role)
        evidence(p,update['models'][s],nominal,plan[role],role)


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    for key in ('book','nominal','previous','root'):
        cli.add_argument(key,type=Path)
    cli.add_argument('projects', nargs='*', type=Path)
    cli.add_argument('--mode',required=True,choices=('prepare','pilot','fit','dev','seal','test'))
    cli.add_argument('--jobs',type=int,default=3)
    opt = cli.parse_args()
    args = opt.book,opt.nominal,opt.previous,opt.root
    if opt.mode in ('pilot','dev','test'):
        check(0 < len(opt.projects) <= 4 and opt.jobs > 0,'One to four private projects required')
        if opt.mode == 'pilot':
            pilot(args,opt.projects,opt.jobs)
        else:
            deploy(args,opt.mode,opt.projects,opt.jobs)
    else:
        check(not opt.projects,'Unexpected simulators')
        if opt.mode == 'prepare':
            build(*args, create=True)
            print('Locked pilot',digest(opt.root/'plan.json'))
        elif opt.mode == 'fit':
            _,result = fit(args,True)
            for s,r in result['updates'].items():
                print(s,r['passed'],r['means'],r['trajectory'][-1]['kl'])
        else:
            _,_,result = seal(args,True)
            print('Eligible',result['seeds'],'tests',len(result['order']))
