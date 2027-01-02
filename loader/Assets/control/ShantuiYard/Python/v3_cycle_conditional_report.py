"""Matched steering-spring intervention. Never infer a control effect from different prefixes."""
from concurrent.futures import ProcessPoolExecutor
from hashlib import sha256
from pathlib import Path

import numpy as np

from v3_cycle_approach import capture
from v3_cycle_archive import open_prefix
from v3_cycle_factor import first_shift
from v3_cycle_interactions import complete
from v3_cycle_material import _trial
from v3_cycle_replay import load
from v3_cycle_run import CycleActor, digest, identity
from v3_cycle_stress import all_cases, weights
from v3_cycle_stress_report import paired, summarize_group
from v3_cycle_testbench import signature
from v3_cycle_train import record_once
from v3_dataset import check


def equivalence(book,nominal,out,spec,parent=False):
    """Compare action bytes on identical recorded histories in two different processes."""
    check(identity()==spec['source' if parent else 'code'],'Unexpected controller version')
    result = {}
    for seed,arm in spec['arms'].items():
        folder = book.parent/'confirm/g4'/('adaptive'+seed)
        with open_prefix(folder,'g4SL') as p:
            data = _trial(p)
        obs = data['obs']
        flag = obs[:,119]
        check(data['identity'][1]==arm['original'] and np.isin(flag,[0.,1.]).all()
              and set(flag)=={0.,1.} and flag[0]==flag[-1]==0.,'Invalid reference history')

        def replay(mode):
            actor = weights(book,dict(mode=mode,seed=int(seed)))
            key = 'actor' if mode=='speed' else mode
            check(digest(actor)==arm[key],'Unrecognized reference actor')
            net = CycleActor(actor,digest(nominal))
            return np.stack([net.step(x) for x in obs])

        v = replay('speed')
        if parent:
            w = replay('joint')
            check(np.array_equal(v[:,[0,2,3]],w[:,[0,2,3]]) and
                  all(np.any(v[flag==bit,1]!=w[flag==bit,1]) for bit in (0,1)),
                  'Need nontrivial isolated steering controls on both sides of the gate')
            v = np.where(flag[:,None]==1,w,v)
        result[seed] = dict(frames=len(obs),valid=int(flag.sum()),
                            inputs=sha256(obs.tobytes()).hexdigest(),actions=sha256(v.tobytes()).hexdigest())
    proof = dict(plan=digest(out/'plan.json'),replay=result)
    if parent:
        record_once(out/'reference.json',proof)
    else:
        check(load(out/'reference.json')==proof,'Action-level equivalence failed')
        record_once(out/'equivalence.json',proof)
        print('Reproduced reference actions',sum(r['frames'] for r in result.values()),
              'with valid weights',sum(r['valid'] for r in result.values()))


def prefix(a,b,u,v):
    """Audited signals strictly before the earlier load measurement."""
    t = min(u['weigh'],v['weigh'])
    n = (t+4)//5
    check(t>0 and all(len(x['cmd'])>=t and len(x['obs'])>=n and len(x['action'])>=n
          and not np.any(x['obs'][:n,119]) for x in (a,b)),'Missing history or premature loaded state')
    same = {k:np.array_equal(a[k][:j],b[k][:j]) for k,j in
            (('obs',n),('action',n),('cmd',t),('force',t))}
    onset = first_shift(a,b)
    valid = v['first_loaded']
    late = bool(onset['matched'] and valid is not None and onset['action_tick']>=valid
                and onset['command_tick'] is not None and onset['command_tick']>=onset['action_tick'])
    eq = bool(u['weigh']==v['weigh'] and np.array_equal(a['grid'],b['grid']) and all(same.values()))
    return dict(same=same,exact=eq,estimate_equal=u['estimate']==v['estimate'],first=onset,
                matched_after=late,steering_first=late and onset['axes']==[1])


def one(args):
    tag,seed,k,items,base = args
    # Apply the very same force/window, charging and distance checks as stress.
    row = summarize_group(('poses',int(seed),k,items,base))
    row['part'] = tag
    signals,info = {},{}
    for name,(r,f) in items.items():
        signals[name],info[name] = capture(f,k,r)
        data = info[name]
        check(r['physical']['pass'] or not r['passed'],'Invalid completion')
        row['modes'][name].update(ok=r['physical']['pass'],estimate=data['estimate'],
                minimum=data['minimum'],mean=data['mean'],weigh=data['weigh'],valid=data['first_loaded'])
    row['prefix'] = {}
    for m in items:
        if m!='conditional':
            key = m+'_conditional'
            x = prefix(signals[m],signals['conditional'],info[m],info['conditional'])
            row['prefix'][m] = x
            row['shifts'][key] = x['first']
    return row


def differences(rows,seed=887020,draws=10000):
    """Stratified, paired 12-pose comparison, conditional minus whole-cycle spring."""
    by = {}
    for r in rows:
        by.setdefault(r['cluster'],[]).append(r)
    groups = [by[k] for z in 'SR' for k in sorted(by) if k.endswith(z)]
    check(len(by)==len(groups)==12 and sum(k.endswith('S')for k in by)==6 and
          all(len(x)==3 and len({r['seed'] for r in x})==3 and
              {r['spec']['medium'] for r in x}=={'wet','dirt','lime'} and
              len({r['spec']['seed'] for r in x})==1 for x in groups),'Incomplete held-out pose clusters')
    rng = np.random.default_rng(seed)
    samples = np.hstack([rng.multinomial(6,np.full(6,1/6),size=draws) for _ in range(2)])
    sample = np.vstack([np.ones((1,12),dtype=int),samples])

    def values(m):
        def add(k):
            return sample @ np.array([sum(r['modes'][m][k] for r in g)for g in groups])
        return dict(strict=add('passed')/36,physical=add('ok')/36,
                    qeff=3.6*add('kg')/add('seconds'),corrections=100*add('corrected')/add('ticks'))
    c,j = values('conditional'),values('joint')
    res = {}
    for k in c:
        x = c[k]-j[k]
        res[k] = dict(point=float(x[0]),ci95=np.quantile(x[1:],[.025,.975]).tolist())
    return res


def summary(rows):
    names = sorted(rows[0]['modes'])
    stats = paired(rows,names)
    for name in names:
        items = [r['modes'][name] for r in rows]
        stats['modes'][name].update(physical=sum(x['ok']for x in items),
                low=sum(x['estimate']<600 for x in items),under=sum(min(x['minimum'],x['mean'])<600 for x in items))
    stats['prefix'] = {a:{k:sum(r['prefix'][a][k] for r in rows)
                       for k in ('exact','estimate_equal','matched_after','steering_first')}
                       for a in names if a!='conditional'}
    return stats


def report(book,nominal,out,jobs):
    from v3_cycle_conditional import registration
    spec = registration(book,nominal)
    root = book.parent
    check(spec==load(out/'plan.json') and load(out/'equivalence.json')==load(out/'reference.json'),
          'Different conditional study')
    _,_,table = all_cases(book,nominal)
    _,_,primary,_,sources = complete(book,nominal)
    batch,proof = [],{}
    for tag,block in spec['assignments'].items():
        for seed,keys in block['cells'].items():
            label = 'adaptive'+seed
            folder = out/tag/seed
            evidence = signature(folder,keys)
            check(evidence==load(folder/'verified.json') and
                  load(folder/'protocol.json')['code']==spec['code'],'Missing conditional receipts')
            proof[tag+'/'+seed] = evidence
            new = load(folder/'evaluation.json')
            for k in keys:
                if tag=='history':
                    items = {m:(primary[a][k],sources[a][k]) for m,a in
                             [('original',label),('joint','joint-'+label)]}
                else:
                    modes = ('original','joint','speed') if tag=='factor' else ('original','joint')
                    items = {m:table[tag][m+seed][k] for m in modes}
                items['conditional'] = (new[k],folder)
                for m,(r,_) in items.items():
                    sha = spec['arms'][seed]['actor' if m in ('speed','conditional') else m]
                    check(r['spec']==keys[k] and r['actor']==sha,'Unmatched conditional assignment')
                batch.append((tag,seed,k,items,root))
    with ProcessPoolExecutor(max_workers=jobs) as pool:
        panel = list(pool.map(one,batch))
    groups = {tag:[g for g in panel if g['part']==tag]for tag in spec['assignments']}
    stats = {tag:summary(rows) for tag,rows in groups.items()}
    diff = differences(groups['poses'],spec['seed'],spec['draws'])
    record_once(out/'evidence.json',dict(cells=proof,plan=digest(out/'plan.json'),
                stress=digest(root/'stress/evidence.json'),interaction=digest(root/'interaction/evidence.json')))
    record_once(out/'report.json',dict(plan=digest(out/'plan.json'),summary=stats,intervals=diff,
                equivalence=digest(out/'equivalence.json'),cases=panel,evidence=digest(out/'evidence.json'),
                analysis=digest(Path(__file__))))
    for tag,x in stats.items():
        print(tag,x['prefix'])
    print(diff)
