"""Local challenge around the observed 521/g4SL failure.

Hold every network tensor fixed except the two forward speed coefficients.
This deployment study is exploratory; do not append it to the primary panel.
"""
import argparse
from pathlib import Path

import numpy as np

from v3_cycle_design import artifact, read_plan
from v3_cycle_factor import verify_lesion
from v3_cycle_highheap import variant
from v3_cycle_interactions import verified
from v3_cycle_replay import load
from v3_cycle_run import CycleActor, digest, run_group, trial, write
from v3_cycle_testbench import pending, verify_cell
from v3_dataset import check

SETTINGS = {'off':(0.,0.), 'primary':(.28,0.), 'steady':(.25,0.), 'shock':(.25,.32)}
ANCHOR = 'g4SL'
MODES = tuple(SETTINGS)
CONTRASTS = (('steady','shock'), ('off','primary'), ('primary','steady'), ('primary','shock'))
FROM_PANEL = {'off':'high/adaptive521', 'primary':'confirm/g4/adaptive521',
              'shock':'stress/factor/speed521'}


def allocate(origin):
    """One anchor and twelve new, independent local draws with matched sensor seeds."""
    check(origin == trial('S','lime',1.097,15203106,spawn=[-10.103,-12.862,.013]),
          'This experiment was specified only for 521/g4SL')
    rng = np.random.default_rng(803579)
    local = {}
    for i in range(12):
        pose = np.array(origin['spawn'])+rng.uniform(-1.,1.,3)*[.025,.025,.003]
        local[f'l{i+1:02}'] = trial('S','lime',1.097,47250100+i,spawn=pose.round(6).tolist())
    order = [[str(a),str(k)] for k in rng.permutation(list(local)) for a in rng.permutation(MODES)]
    order.append(['steady',ANCHOR])
    return dict(anchor=origin, local=local, reused=FROM_PANEL, order=order,
                settings={a:list(x) for a,x in SETTINGS.items()},
                comparisons=[list(x) for x in CONTRASTS],
                primary='Mean paired change in peak absolute lift deviation (mm), shock minus steady, '
                        'new complete low-carry windows only. Report missing and all failures.',
                other='Report >2 mm, dual limits, correction counts, haul seconds and 155 s per failure.',
                scope='After observing one failure. One material, height, assignment family and trained seed. '
                      'The selected anchor is separate. No deployment or checkpoint selection.',
                sampling='Resample whole new pose-sensor assignments jointly, no pooling with anchor.',
                resamples=10000, seed=803580)


def assignment(spec, label):
    check(label in MODES,'Unregistered control')
    tasks = dict(spec['local'])
    if label not in FROM_PANEL:
        tasks[ANCHOR] = spec['anchor']
    return tasks


def isolate(source, target, create=False):
    with np.load(source,allow_pickle=False) as raw:
        values = dict(raw)
    check(np.array_equal(values['slowdown'],np.asarray(SETTINGS['primary'],np.float32)),
          'Unexpected main setting')
    values['slowdown'] = np.asarray(SETTINGS['steady'],np.float32)
    if create:
        with target.open('xb') as stream:
            np.savez_compressed(stream,**values)
    with np.load(target,allow_pickle=False) as raw:
        check(sorted(raw.files)==sorted(values) and
              all((raw[k].dtype,raw[k].shape,raw[k].tobytes())==(v.dtype,v.shape,v.tobytes())
                  for k,v in values.items()),'Unregistered change to the curve actor')


def plan(book, nominal, out, create=False):
    root = book.parent
    roster = read_plan(book)
    spec = allocate(roster['planned'][ANCHOR])
    a = 'adaptive521'
    models = dict(off=root/'high/adaptive521.npz', primary=artifact(book,a),
                  steady=out/'steady.npz', shock=root/'blend/s521n08.npz')
    seal = load(root/'confirm/sealed.json')
    verify_lesion(models['primary'],models['off'],root/'high/adaptive521.json',seal['actors'][a])
    variant(models['primary'],nominal,models['shock'],'blend')
    original = load(root/'high/adaptive521/evaluation.json')[ANCHOR]
    check(original['spec']==spec['anchor'] and original['actor']==digest(models['off']) and
          original['physical']['lift_mm']>2. and load(root/'stress/plan.json')['arms']['speed521']['actor']
          ==digest(models['shock']),'Mismatched index event')
    check(spec['anchor']==load(root/'stress/plan.json')['arms']['speed521']['factor'][ANCHOR]
          and digest(nominal)==load(root/'stress/plan.json')['nominal'],'Incorrect reference data')
    if create:
        out.mkdir(exist_ok=False,parents=True)
    isolate(models['primary'],models['steady'],create)
    CycleActor(models['steady'],digest(nominal))
    paths = ('confirm/sealed.json','high/result.json','stress/plan.json','diagnostics/forces.json')
    spec.update(models={a:digest(p) for a,p in models.items()},nominal=digest(nominal),
                dependencies={s:digest(root/s)for s in paths},code=digest(Path(__file__)),
                report=digest(Path(__file__).with_name('v3_cycle_shock_report.py')))
    if create:
        write(out/'plan.json',spec)
    check(spec==load(out/'plan.json'),'Modified local stress plan or checkpoints')
    return spec,models


def references(book, nominal, spec):
    stage = book.parent
    sources = {}
    for a,rel in FROM_PANEL.items():
        path = stage/rel
        key = load(path/'verified.json')
        u = load(path/'protocol.json')
        r = load(path/'evaluation.json')[ANCHOR]
        raw = load(path/(ANCHOR+'.index.json'))
        check(r['actor']==spec['models'][a]==u['actor'] and r['spec']==spec['anchor']==u['trials'][ANCHOR]
              and r['scope']=='full' and u['nominal']==digest(nominal) and
              key['results']==digest(path/'evaluation.json') and key['protocol']==digest(path/'protocol.json')
              and key['archives'][ANCHOR]==digest(path/(ANCHOR+'.index.json')) and
              digest(path/(ANCHOR+'.tar.xz'))==raw['sha256'],'Changed indexed reference')
        sources[a] = (r,path)
    return sources


def deploy(book, nominal, out, projects, jobs):
    spec,models = plan(book,nominal,out)
    references(book,nominal,spec)
    check(projects and jobs>0,'Missing local simulation worker')
    todo = {a:set(pending(out/a,models[a],nominal,assignment(spec,a),role='negative')) for a in MODES}
    for i in range(0,len(spec['order']),8):
        batch = [(out/a,models[a],[k])for a,k in spec['order'][i:i+8] if k in todo[a]]
        if batch:
            run_group(batch,nominal,projects)
    for a in MODES:
        verify_cell(out/a,models[a],nominal,assignment(spec,a),jobs,role='negative')


def trials(book,nominal,out):
    spec,models = plan(book,nominal,out)
    anchors = references(book,nominal,spec)
    records = {ANCHOR:anchors,**{k:{}for k in spec['local']}}
    proofs = {}
    for a in MODES:
        data,proofs[a] = verified(out/a,digest(models[a]),nominal,assignment(spec,a))
        for k,r in data.items():
            check(a not in records[k],'Duplicate arm')
            records[k][a] = (r,out/a)
    check(len(records)==13 and all(set(x)==set(MODES) for x in records.values()),'Incomplete control blocks')
    return spec,records,proofs


if __name__=='__main__':
    p = argparse.ArgumentParser(description=__doc__)
    for arg in ('book','nominal','out'):
        p.add_argument(arg,type=Path)
    p.add_argument('projects',nargs='*',type=Path)
    p.add_argument('--prepare',action='store_true')
    p.add_argument('--jobs',type=int,default=2)
    opts=p.parse_args()
    if opts.prepare:
        check(not opts.projects,'Workers are only needed for deployment')
        print('Locked assignments:',len(plan(opts.book,opts.nominal,opts.out,True)[0]['order']))
    else:
        deploy(opts.book,opts.nominal,opts.out,opts.projects,opts.jobs)
