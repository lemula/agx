"""Freeze and run isolated V3 motion batches. One editor copy per worker."""
from concurrent.futures import ThreadPoolExecutor, as_completed
from hashlib import sha256
import json
import os
from pathlib import Path
from queue import Empty, SimpleQueue
import subprocess
import sys
import time

from v3_collect import YARD, plan, write

sys.path.insert(0, str(YARD/'ROS2/src/shantui_yard'))
from shantui_yard.v3_travel import COURSES, MODES
sys.path.pop(0)

ROS = Path('ROS2/src/shantui_yard/shantui_yard')
CODE = [ROS/n for n in ('v3_travel.py', 'v3_shadow.py', 'v3_pilot.py', 'v3_observation.py',
                        'v3_rl_actor.py', 'v3_bc_actor.py', 'v3_dynamics.py', 'v3_geometry.py',
                        'indoor_bridge.py', 'mission.py', 'observation_log.py', 'v3_short.py')]
CODE += [Path('Runtime/YardDriver.cs'), Path('../LPV_MPC/Shantui/ShantuiElectricDrive.cs'),
         Path('Editor/V3Fixture.cs')]


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def source(folder):
    return {str(k): digest(folder/k) for k in CODE}


def trial(course, seed, *, mode='policy', program='S', fixture='standard', height=1., sample=None):
    empty = not COURSES[course].loaded
    if (mode not in MODES or program not in ('S', 'R') or not .90 <= height <= 1.10
            or fixture not in ('standard', 'cross') or not 1 <= seed < 2**31
            or (sample is not None and (mode != 'policy' or not 1 <= sample < 2**31))):
        raise ValueError('Invalid travel assignment')
    return dict(course=course, seed=seed, mode=mode, program=program, height=height,
                fixture='empty' if empty else fixture, sample=sample)


def freeze(out, actor, nominal, trials, role, *, runtime=None):
    from v3_travel_backend import identity
    if not trials or any(not name.isalnum() for name in trials):
        raise ValueError('No valid trials')
    noisy = role in ('train', 'stress')
    if any((s['sample'] is None) == noisy for s in trials.values()):
        raise ValueError('Sample only during training')
    if len({s['sample'] for s in trials.values()}) != (len(trials) if noisy else 1):
        raise ValueError('Repeated exploration seed')
    out.mkdir(parents=True, exist_ok=False)
    for code in sorted({s['program'] for s in trials.values()}):
        write(out/f'plan_{code}.json', plan(code))
    write(out/'protocol.json', dict(actor_sha256=digest(actor), nominal_sha256=digest(nominal),
                                    **identity(runtime), trials=trials, role=role,
                                    criteria='zero fallback, safe stop every leg, <=2 mm carry error, '
                                             'loaded gate alignment, clearance and verified delivery'))


def execute(out, actor, nominal, project, editor, domain, name):
    from v3_travel_backend import verify
    protocol = json.loads((out/'protocol.json').read_text())
    s = protocol['trials'][name]
    folder = project/'Assets/control/ShantuiYard'
    if (not name.isalnum() or list(out.glob(name+'.*')) or not 1 <= domain <= 101
            or digest(actor) != protocol['actor_sha256'] or digest(nominal) != protocol['nominal_sha256']
            or project.resolve() == YARD.parents[2].resolve()):
        raise ValueError('Need a fresh trial, matched frozen models and an isolated editor copy')
    verify(folder, protocol)
    filename = out/f"plan_{s['program']}.json"
    if json.loads(filename.read_text()) != plan(s['program']):
        raise ValueError('Unapproved instruction')
    prefix = out/name
    env = {k: v for k, v in os.environ.items() if not k.startswith(('YARD_', 'SHANTUI_OBF_'))}
    env.update(YARD_OUTPUT=str(prefix), YARD_DISPATCH_PLAN=str(filename), YARD_TRAFFIC='0',
               YARD_CAPTURE='0', YARD_AGENT='off', YARD_V3_PILOT='1', YARD_V3_RECORD='1',
               YARD_LOCALIZER='', YARD_SIM_DOMAIN=str(domain), YARD_SENSOR_SEED=str(s['seed']),
               YARD_V3_EMPTY='travel' if s['fixture'] == 'empty' else '', YARD_V3_SCENE=s['fixture'],
               YARD_V3_HEIGHT=str(s['height']), YARD_SPAWN='-10,-12.8,0', YARD_V3_TRAVEL=s['course'],
               YARD_V3_WRITER=s['mode'], YARD_V3_NOMINAL=str(nominal), YARD_V3_RL=str(actor))
    if s['sample'] is not None:
        env['YARD_V3_SAMPLE'] = str(s['sample'])
    cmd = [str(editor), '-batchmode', '-noaudio', '-projectPath', str(project),
           '-executeMethod', 'ShantuiYard.Editor.YardTrial.Run', '-logFile', f'{prefix}.log']
    print('Start', out.name, name, domain, flush=True)
    start = time.monotonic()
    # Some Linux editors abort in Mono's socket startup before opening
    # a scene. Never retry a physical failure or discard a partial trace.
    attempts = 0
    while True:
        ret = subprocess.run(cmd, cwd=project, env=env, check=False)
        log = out/f'{name}.log'
        if (ret.returncode != -6 or attempts >= 2 or set(out.glob(name+'.*')) != {log}
                or 'ToFileDescriptor' not in log.read_text(errors='replace')):
            break
        attempts += 1
        startup = out/'prestart'
        startup.mkdir(exist_ok=True)
        evidence = startup/f'{name}.{attempts}.log'
        if evidence.exists():
            raise FileExistsError(evidence)
        log.rename(evidence)
        print('Retained editor startup failure', name, attempts, flush=True)
    record = dict(name=name, runtime_s=round(time.monotonic()-start, 3), unity=ret.returncode,
                  prestart_aborts=attempts, protocol_sha256=digest(out/'protocol.json'))
    write(out/f'{name}.run.json', record)
    print('End', name, ret.returncode, record['runtime_s'], flush=True)
    if not (out/f'{name}.shadow.npz').is_file():
        raise RuntimeError('Missing simulation trace '+name)


def run(out, actor, nominal, projects, names=None, first_domain=91, editor=None):
    if names is None:
        names = list(json.loads((out/'protocol.json').read_text())['trials'])
    if not names or len(set(names)) != len(names):
        raise ValueError('Repeated trial name')
    run_queue([(out, actor, name) for name in names], nominal, projects, first_domain, editor)


def run_queue(jobs, nominal, projects, first_domain=91, editor=None):
    """Run independent, already frozen trials. Never cross a policy-update boundary."""
    editor = editor or Path.home()/'Unity/Hub/Editor/2022.3.62f3/Editor/Unity'
    if not projects or len(set(map(Path.resolve, projects))) != len(projects):
        raise ValueError('Duplicate project')
    if not jobs or len({(folder.resolve(), key) for folder, _, key in jobs}) != len(jobs):
        raise ValueError('Empty queue or repeated output')

    pending = SimpleQueue()
    for job in jobs:
        pending.put(job)

    def worker(i):
        while True:
            try:
                out, actor, name = pending.get_nowait()
            except Empty:
                return
            execute(out.resolve(), actor.resolve(), nominal.resolve(), projects[i].resolve(),
                    editor, first_domain+i, name)

    with ThreadPoolExecutor(max_workers=len(projects)) as pool:
        for task in as_completed([pool.submit(worker, i) for i in range(len(projects))]):
            task.result()
