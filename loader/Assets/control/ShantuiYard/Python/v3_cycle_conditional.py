"""Post-study ablation of *when* the steering spring change enters the same policy.

Only the weight-valid observation can change the coefficient. Keep the
original controller, all previous signatures and the default bridge intact.
A temporary source tree has a separate, checked protocol identity.
"""
import argparse
from contextlib import contextmanager, ExitStack
from hashlib import sha256
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory

import numpy as np

from v3_cycle_design import SEEDS
from v3_cycle_interactions import verified
from v3_cycle_replay import load
from v3_cycle_run import CONTROL, YARD, ROS, digest, fresh, identity, run_group, write
from v3_cycle_stress import all_cases, design, weights
from v3_cycle_testbench import pending, verify_cell
from v3_dataset import check
from v3_travel_backend import restore

MODULE = ROS/'v3_cycle_actor.py'
PARTS = ('history','poses','factor')
OLD = b"    route = latent(x, scores, gain, ops, params['equilibrium_mm'], params['log_turn'])\n"
NEW = b"""    # Post-study comparison only. Preserve all four actions and the original checkpoint.
    valid = x[..., 119]
    base = params['log_turn']
    spring = (np.float32(1.)-valid)*base[2] + valid*np.float32(np.log(.050))
    turns = ops.stack(tuple(spring if j == 2 else v+valid*np.float32(0.)
                            for j,v in enumerate(base)), axis=0)
    route = latent(x, scores, gain, ops, params['equilibrium_mm'], turns)
"""


def revision(src):
    check(src.count(OLD)==1 and NEW not in src,'Unexpected original action readout')
    return src.replace(OLD,NEW)


def revised_identity(previous,source):
    key = str(MODULE)
    before = previous['source']
    check(sha256(source).hexdigest()==before[key],'Controller revision does not match protocol')
    return dict(previous,source={**before,key:sha256(revision(source)).hexdigest()})


def allocation(stress,main):
    tasks = {}
    rng = np.random.default_rng(2095073)
    for tag in PARTS:
        cells = {}
        for seed in SEEDS:
            label = str(seed)
            if tag=='history':
                cells[label] = {'g1RW':main['planned']['g1RW']}
            elif tag=='factor':
                cells[label] = stress['previous']
            else:
                cells[label] = {k:v['task'] for k,v in stress['poses'].items() if v['seed']==seed}
        pairs = [[s,k] for s in sorted(cells) for k in sorted(cells[s])]
        order = [pairs[i] for i in rng.permutation(len(pairs))]
        check(len(order)==dict(history=3,poses=36,factor=30)[tag] and
              all(not (x['disable'] or x['sample'] or x['goal']) for c in cells.values() for x in c.values()),
              'The actor must use mean actions on each complete assignment')
        tasks[tag] = dict(cells=cells,order=order)
    return tasks


def model(book,seed):
    return weights(book,dict(mode='speed',seed=int(seed)))


def registration(book,nominal):
    base = book.parent
    stress = design(book,nominal)
    primary = load(book/'evaluation-plan.json')
    old = identity()
    updated = revised_identity(old,(YARD/MODULE).read_bytes())
    check(old==load(base/'confirm/g4/adaptive417/protocol.json')['code'],'Changed control source')
    parents = {}
    for seed in map(str,SEEDS):
        sha = digest(model(book,seed))
        check(sha==stress['arms']['speed'+seed]['actor'],'Speed parent mismatch')
        parents[seed] = dict(actor=sha,original=stress['arms']['original'+seed]['actor'],
                             joint=stress['arms']['joint'+seed]['actor'])
    return dict(arms=parents,assignments=allocation(stress,primary),source=old,code=updated,
                nominal=digest(nominal),script=digest(Path(__file__)),
                analysis=digest(Path(__file__).with_name('v3_cycle_conditional_report.py')),
                approach=digest(base/'diagnostics/approach.json'),reference=digest(base/'stress/plan.json'),
                note='Exploratory after seeing g1RW steering and load changes, prior to stress deployment. '
                     'No fitting or parameter selection. Same weights as speed-only. New controller hash.',
                treatment='float32 log spring = (1-x119)*log_turn[2]+x119*log(0.050). '
                          'Original turn before weighing and after discharge. Same dual speed prior.',
                history='Three matched g1RW assignments. Compare original, whole-cycle and gated steering.',
                primary='New 12 pose clusters. Gated minus whole-cycle steering. Paired strict completion, '
                        'matched pre-weigh histories versus original, force limit and net rate. '
                        'Stratified bootstrap by route, preserve all three materials per pose.',
                secondary='g4 only, existing two clusters. Compare to the corresponding speed-only model. '
                          'Diagnostic, no population interval. Separate from pose completion.',
                draws=10000,seed=887020)


def snapshot(dest):
    """Copy only local source code. No executable, scene, package cache or weights."""
    yard = dest/'Assets/control/ShantuiYard'
    files = set(CONTROL)
    for pattern in ('Python/*.py','ROS2/src/*/*/*.py'):
        files.update(p.relative_to(YARD) for p in YARD.glob(pattern) if not p.name.startswith('test_'))
    for key in sorted(files):
        src = YARD/key
        target = yard/key
        check(src.is_file() and not src.is_symlink() and src.resolve().is_relative_to(YARD.parent)
              and target.resolve().is_relative_to(dest) and not target.exists(),'Unexpected source file')
        data = src.read_bytes()
        target.parent.mkdir(parents=True,exist_ok=True)
        with target.open('xb') as f:
            f.write(revision(data) if key==MODULE else data)
    return yard


@contextmanager
def workers(projects,protocol):
    """Only accept the idle, already validated replica installations from the parent study."""
    check(len(set(p.resolve() for p in projects))==len(projects),'Duplicate simulation copy')
    previous = (YARD/MODULE).read_bytes()
    expected = revision(previous)
    check(sha256(expected).hexdigest()==protocol['code']['source'][str(MODULE)],'Unexpected patch')

    def undo(worker,file,stamp):
        fresh(worker)
        if file.read_bytes()==previous and stamp.read_text()==sha256(previous).hexdigest():
            return
        check(not stamp.is_symlink() and stamp.read_text()==digest(file)==sha256(expected).hexdigest(),'Unrecognized controller stamp')
        restore(file,previous,expected)
        restore(stamp,sha256(previous).hexdigest().encode(),sha256(expected).hexdigest().encode())

    with ExitStack() as stack:
        for p in projects:
            _,folder = fresh(p)
            installed = folder/MODULE.name
            stamp = p/'Library'/('v3installed-'+MODULE.name+'.sha256')
            check(installed.is_file() and not installed.is_symlink() and installed.read_bytes()==previous
                  and stamp.is_file() and stamp.resolve()==stamp and stamp.read_text()==digest(installed),
                  'Require the signed isolated parent installation')
            stack.callback(undo,p,installed,stamp)
        yield


def deploy(book,nominal,out,projects,mode,jobs):
    """This entry is called only in the freshly built source copy."""
    spec = load(out/'plan.json')
    check(spec['code']==identity() and spec['source']!=spec['code'] and digest(nominal)==spec['nominal']
          and digest(Path(__file__))==spec['script'] and 0<jobs<=8,'Unexpected conditional source tree')
    if mode=='check':
        check(not projects,'No simulators needed')
        from v3_cycle_conditional_report import equivalence
        return equivalence(book,nominal,out,spec)
    for tag in PARTS:
        block = spec['assignments'][tag]
        folder = out/tag
        if tag==mode:
            check(1<=len(projects)<=4,'Require isolated workers')
            folder.mkdir(exist_ok=True)
            todo = {s:set(pending(folder/s,model(book,s),nominal,rows,role='negative'))
                    for s,rows in block['cells'].items()}
            queue = [(folder/s,model(book,s),[k]) for s,k in block['order'] if k in todo[s]]
            if queue:
                run_group(queue,nominal,projects)
        for seed,rows in block['cells'].items():
            actor = model(book,seed)
            sha = spec['arms'][seed]['actor']
            check(digest(actor)==sha,'Changed model')
            if mode==tag:
                verify_cell(folder/seed,actor,nominal,rows,jobs,role='negative')
            verified(folder/seed,sha,nominal,rows)
        if tag==mode:
            print('Verified',tag,len(block['order']))
            return
    check(mode=='report' and not projects,'Unknown deployment stage')


def run(book,nominal,out,projects,mode,jobs):
    check(out.parent==book.parent.parent and out!=book.parent,'Use a sibling supplement directory')
    spec = registration(book,nominal)
    if mode=='prepare':
        check(not projects and not (book.parent/'stress/factor').exists() and
              not (book.parent/'stress/poses').exists(),'Register before original pose evaluation')
        out.mkdir(parents=True,exist_ok=False)
        write(out/'plan.json',spec)
        print('Registered conditional steering',digest(out/'plan.json'),flush=True)
        mode = 'check'
    check(load(out/'plan.json')==spec,'Changed protocol')
    if mode!='check':
        check((book.parent/'stress/report.json').is_file(),'Finish the original high-heap study')
        check(load(out/'equivalence.json')['plan']==digest(out/'plan.json'),'Run equivalence check')
        if mode!='report':
            all_cases(book,nominal)
    else:
        from v3_cycle_conditional_report import equivalence
        equivalence(book,nominal,out,spec,parent=True)
    check(bool(projects)==(mode in PARTS),'Specify replicas for physical trials only')
    with TemporaryDirectory(prefix='v3-observed-') as tmp,workers(projects,spec):
        copy = snapshot(Path(tmp).resolve())
        call = [sys.executable,'-B',str(copy/'Python'/Path(__file__).name),str(book),str(nominal),
                str(out),*map(str,projects),'--mode',mode,'--jobs',str(jobs),'--parent',str(YARD)]
        subprocess.run(call,cwd=copy/'Python',check=True)
    if mode=='report':
        from v3_cycle_conditional_report import report
        report(book,nominal,out,jobs)


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    for name in ('book','nominal','out'):
        cli.add_argument(name,type=Path)
    cli.add_argument('projects',nargs='*',type=Path)
    cli.add_argument('--mode',choices=('prepare','check',*PARTS,'report'),required=True)
    cli.add_argument('--jobs',type=int,default=3)
    cli.add_argument('--parent',type=Path,help=argparse.SUPPRESS)
    a = cli.parse_args()
    args = [a.book.resolve(),a.nominal.resolve(),a.out.resolve(),[p.resolve() for p in a.projects],
            a.mode,a.jobs]
    if a.parent is None:
        run(*args)
    else:
        ref = a.parent.resolve(strict=True)
        check(ref!=YARD and (YARD/MODULE).read_bytes()==revision((ref/MODULE).read_bytes())
              and digest(Path(__file__))==digest(ref/'Python'/Path(__file__).name) and
              all(w!=ref.parents[2] and not w.is_relative_to(ref.parents[2]) for w in args[3]),
              'Invalid control origin or non-isolated worker')
        deploy(*args)


if __name__=='__main__':
    main()
