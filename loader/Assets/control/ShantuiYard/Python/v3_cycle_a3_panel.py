"""A3 secondary endpoint. Never modify, reclassify or refit the primary study."""
import argparse
import csv
import io
from pathlib import Path

from v3_cycle_a3 import audit_goals, paths, registration, verify, SEEDS
from v3_cycle_contrast import contrast
from v3_cycle_design import read_plan
from v3_cycle_diagnostics import flat
from v3_cycle_factor import metrics
from v3_cycle_replay import load
from v3_cycle_run import digest, run_group
from v3_cycle_testbench import grid, pending, signature, verify_cell, verify_part
from v3_cycle_train import record_once
from v3_dataset import check


def closure(book,nominal,create=False):
    root,_=registration(book,nominal)
    plan=digest(root/'plan.json')
    history={}
    eligible={}
    for s in SEEDS:
        steps=[]
        for n in range(1,9):
            saved=paths(root,s,n)[-1]
            step=verify(root,nominal,s,n)
            trace=saved/'replication.json'
            check(step==load(saved/'step.json') and load(trace)==dict(
                step=digest(saved/'step.json'),plan=plan,exact=True),'Missing exact replay')
            u=load(saved/'update.json')
            steps.append(dict(**step,train=u['training'],replication=digest(trace),proof=u['proof'],
                              count=u['accounting']['course_pass'],price=u['price'],
                              price_next=u['price_next'],kl=u['stats']['kl'],changes=u['changes']))
            if not step['advance']:
                check(all(not paths(root,s,m)[-1].exists()for m in range(n+1,9)),
                      'Training after a held gate')
                break
        history[str(s)]=steps
        if len(steps)==8 and steps[-1]['advance']:
            eligible[str(s)]=steps[-1]['actor']
    order=[[str(s),k] for s,k in load(root/'plan.json')['order'] if str(s) in eligible]
    key=dict(plan=plan,primary=digest(book/'evaluation-plan.json'),seeds=eligible,steps=history,order=order)
    record=root/'sealed.json'
    if create:
        check(not (root/'test').exists(),'Already exposed to test')
        record_once(record,key)
    check(load(record)==key, 'Changed A3 deployment')
    return root,key


def deployment(book,nominal,projects,start,count,jobs):
    root,key=closure(book,nominal)
    # The primary physical panel is required to be complete before the supplement.
    _,plan=grid(book,book.parent/'confirm',nominal)
    order=key['order']
    check(projects and 0<=start<start+count<=len(order) and jobs>0,'Wrong A3 deployment block')
    targets={k:plan['planned'][k]for k in sorted(plan['groups']['unseen'])}
    folder=root/'test'
    models={s:root/s/'save08/actor.npz'for s in key['seeds']}
    pending_keys={s:set(pending(folder/s,actor,nominal,targets))for s,actor in models.items()}
    check(not any(k in pending_keys[s] for s,k in order[:start]),'Missing preceding A3 test')
    tasks=[(folder/s,models[s],[k])for s,k in order[start:start+count] if k in pending_keys[s]]
    if tasks:
        run_group(tasks,nominal,projects)
    if start+count==len(order):
        for s,model in models.items():
            verify_cell(folder/s,model,nominal,targets,jobs)


def summarize(book,nominal):
    root,key=closure(book,nominal)
    folder=root/'test'
    raw,plan=grid(book,book.parent/'confirm',nominal)
    names=sorted(plan['groups']['unseen'])
    selected={k:plan['planned'][k]for k in names}
    cluster={k:plan['cluster'][k]for k in names}
    trained,neutral,proof={},{},{}
    observations=[]
    for s,actor in key['seeds'].items():
        target=folder/s
        verify_part(target,actor,nominal,selected)
        proof[s]=signature(target,selected)
        check(proof[s]==load(target/'verified.json'),'A3 evidence changed')
        data=load(target/'evaluation.json')
        check(set(data)==set(names) and all(r['spec']==selected[k] and r['actor']==actor and
              r['name']==k and r['scope']=='full' and r['physical']['lpv_solves']==0
              for k,r in data.items()),'Unmatched test set')
        audit_goals(data)
        trained[s]={k:raw['adaptive'+s][k]for k in names}
        neutral[s]=data
        for k in names:
            observations.append(dict(flat('A3-'+s,cluster[k],data[k],155.),
                                     index_sha256=proof[s]['archives'][k]))
    record=dict(seeds=list(key['seeds']),complete=len(key['seeds'])==len(SEEDS),
                primary=digest(book.parent/'confirm/sealed.json'),seal=digest(root/'sealed.json'),
                evidence=proof,templates=names,comparison=None)
    if observations:
        b=io.StringIO(newline='')
        writer=csv.DictWriter(b,fieldnames=list(observations[0]))
        writer.writeheader()
        writer.writerows(observations)
        path=root/'rollouts.csv'
        if not path.exists():
            with path.open('xb') as stream:
                stream.write(b.getvalue().encode())
        check(path.read_bytes()==b.getvalue().encode(),'Changed A3 table')
        record['table']=digest(path)
        result=contrast(neutral,trained,cluster=cluster)
        record['comparison']=result
        record['metrics']={k:metrics([x for rows in group.values() for x in rows.values()])
                           for k,group in [('constant',neutral),('adaptive',trained)]}
        print('With variable target minus A3',result['paired']['qeff_diff_tph'])
    record_once(root/'report.json',record)
    print('A3 paired seeds',record['seeds'],'three-seed coverage',record['complete'])


if __name__=='__main__':
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument('book',type=Path)
    cli.add_argument('nominal',type=Path)
    cli.add_argument('projects',nargs='*',type=Path)
    cli.add_argument('--mode',required=True,choices=('seal','test','summarize'))
    cli.add_argument('--start',type=int,default=0)
    cli.add_argument('--count',type=int,default=1)
    cli.add_argument('--jobs',type=int,default=4)
    a=cli.parse_args()
    if a.mode=='test':
        deployment(a.book,a.nominal,a.projects,a.start,a.count,a.jobs)
    else:
        check(not a.projects,'Unexpected workers')
        if a.mode=='seal':
            _,p=closure(a.book,a.nominal,True)
            print('Eligible A3 seeds',p['seeds'],'test size',len(p['order']))
        else:
            summarize(a.book,a.nominal)
