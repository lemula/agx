"""Frozen, opt-in cycle experiments. Requires fresh, disposable Unity project copies."""
from concurrent.futures import ThreadPoolExecutor, as_completed
from contextlib import ExitStack, contextmanager
from hashlib import sha256
import json
import math
import os
from pathlib import Path
import queue
import subprocess
import time

import numpy as np

from v3_collect import plan, write
from v3_travel_run import YARD, ROS, CODE, digest
from v3_travel_backend import installed, replace, restore
from shantui_yard.v3_cycle_actor import FORMAT, CycleActor, D_MAX
from shantui_yard.v3_rl_actor import RESERVE

BRIDGE = ROS/'indoor_bridge.py'
MODULES = tuple(ROS/f'v3_{name}.py' for name in
                ('curve_actor', 'cycle_actor', 'cycle_io', 'cycle_motion', 'cycle_ramp'))
CONTROL = tuple(CODE) + MODULES + (
    ROS/'fusion.py', ROS/'node.py', Path('Editor/YardTrial.cs'), Path('Editor/V3CycleMaterial.cs'),
    Path('Runtime/DualYard.cs'), Path('ROS2/sim.sh'),
    Path('ROS2/src/shantui_planning/shantui_planning/entry.py'),
    Path('ROS2/src/shantui_scoop/shantui_scoop/coordination.py'))
SUPPORTED = ('sand', 'rock', 'dirt', 'wet', 'lime')
HELD_OUT = frozenset(('dirt', 'wet', 'lime'))


def init_actor(initial, nominal, dest, slowdown=(.28, 0.), goal=1.17, seed=10473):
    """Use the phase-3 calibrated arm which skipped all PPO parameter updates."""
    if not .75 <= goal < D_MAX:
        raise ValueError('Initial target out of range')
    with np.load(initial, allow_pickle=False) as record:
        if str(record['format']) != RESERVE:
            raise ValueError('Need a common pre-PPO policy')
        data = {k: record[k] for k in record.files if k != 'format'}
    rng = np.random.default_rng(seed)
    data.update(slowdown=np.asarray(slowdown, np.float32), work_log=np.zeros(12, np.float32),
                goal_weight=rng.normal(0., .01, (192,)).astype(np.float32),
                goal_bias=np.array([math.log(goal/(D_MAX-goal))], np.float32),
                cycle_sigma=np.log(np.array([.00125, .004, .013, .012], np.float32)))
    with dest.open('xb') as f:
        np.savez_compressed(f, format=FORMAT, **data)
    CycleActor(dest, digest(nominal))


def bridge():
    """Inject two imports only in an isolated installed bridge, never the working project."""
    data = (YARD/BRIDGE).read_bytes()
    for item in ('Pilot', 'Shadow'):
        src = f'from .v3_{item.lower()} import {item}'.encode()
        dst = f'from .v3_cycle_io import Cycle{item} as {item}'.encode()
        if data.count(src) != 1:
            raise ValueError('Unknown lockstep recorder version')
        data = data.replace(src, dst)
    return data


def identity():
    return dict(format=FORMAT, source={str(n): digest(YARD/n) for n in CONTROL},
                deployed_bridge=sha256(bridge()).hexdigest())


def fresh(project):
    p = project.resolve(strict=True)
    yard = (p/'Assets/control/ShantuiYard').resolve(strict=True)
    if (p == YARD.parents[2] or not yard.is_relative_to(p) or yard.is_relative_to(YARD)
            or not (p/'ProjectSettings/ProjectVersion.txt').is_file()
            or (p/'Temp/UnityLockfile').exists()):
        raise ValueError('An idle, isolated Unity project is required')
    folder = installed(yard).resolve()
    if not folder.is_relative_to(yard):
        raise ValueError('Require independent ROS installation')
    return yard, folder


def verify(project, expected, cycle=True):
    yard = project/'Assets/control/ShantuiYard'
    folder = installed(yard)
    for path in CONTROL:
        if path not in MODULES and digest(yard/path) != expected['source'][str(path)]:
            raise ValueError('Experiment source mismatch ' + str(path))
        if path.parent == ROS:
            target = expected['deployed_bridge'] if path == BRIDGE and cycle else expected['source'][str(path)]
            if digest(folder/path.name) != target:
                raise ValueError('Installed ROS module mismatch ' + path.name)


@contextmanager
def deployment(projects, *, cycle=True):
    if not projects or len(set(p.resolve() for p in projects)) != len(projects):
        raise ValueError('Specify separate simulation copies')
    expected = identity()
    with ExitStack() as stack:
        for p in projects:
            yard, folder = fresh(p)
            for module in MODULES:
                f = folder/module.name
                if f.is_symlink():
                    raise ValueError('Untrusted package path')
                if f.exists():
                    old = f.read_bytes()
                    if old == (YARD/module).read_bytes():
                        continue
                    # Only copies produced by this explicit deployment may be refreshed.
                    stamp = p/'Library'/('v3installed-'+module.name+'.sha256')
                    if not stamp.is_file() or stamp.read_text() != digest(f):
                        raise ValueError('Unrecognized experimental installation')
                replace(f, (YARD/module).read_bytes())
                (p/'Library'/('v3installed-'+module.name+'.sha256')).write_text(digest(f))
            path = folder/BRIDGE.name
            old, new = (YARD/BRIDGE).read_bytes(), bridge()
            if path.is_symlink() or path.read_bytes() != old:
                raise ValueError('Unrecognized installed bridge')
            if cycle:
                replace(path, new)
                stack.callback(restore, path, old, new)
            verify(p, expected, cycle)
        yield


def trial(program, material, height, seed, *, sample=None, disable='', goal=None,
          spawn=(-10., -12.8, 0.)):
    if (program not in ('S', 'R') or material not in SUPPORTED or not .90 <= height <= 1.10 or
            type(seed) is not int or not 1 <= seed < 2**31 or
            sample is not None and (type(sample) is not int or not 1 <= sample < 2**31) or
            disable not in ('', 'speed', 'rate', 'lift', 'curl', 'all') or
            goal is not None and not .65 <= goal <= D_MAX or
            len(spawn) != 3 or any(not math.isfinite(q) for q in spawn) or
            abs(spawn[0]+10.) > .15 or abs(spawn[1]+12.8) > .15 or abs(spawn[2]) > .02):
        raise ValueError('Invalid isolated cycle trial')
    return dict(program=program, medium=material, height=height, seed=seed, sample=sample,
                disable=disable, goal=goal, spawn=list(spawn))


def freeze(out, actor, nominal, trials, role, scope='full', *, teacher=False):
    if (role not in ('pilot', 'train', 'dev', 'test', 'negative', 'diagnostic', 'repeat') or
            scope not in ('cut', 'tail', 'full') or not trials or
            not all(k.isascii() and k.isalnum() for k in trials)):
        raise ValueError('Invalid experiment design')
    for item in trials.values():
        if item != trial(item['program'], item['medium'], **{k: v for k, v in item.items()
                                                            if k not in ('program', 'medium')}):
            raise ValueError('Unexpected trial format')
        if role in ('train', 'dev', 'pilot') and item['medium'] in HELD_OUT:
            raise ValueError('Reserved physical family cannot enter development')
        if role != 'negative' and (item['disable'] or item['goal'] is not None):
            raise ValueError('Intervention outside the negative control')
        if role not in ('pilot', 'train', 'diagnostic', 'repeat') and item['sample'] is not None:
            raise ValueError('Validation must use mean actions')
    if role == 'train':
        seeds = {x['sample'] for x in trials.values()}
        if len(trials) != 16 or None in seeds or len(seeds) != len(trials) or teacher:
            raise ValueError('Require 16 on-policy trajectories per update')
    if teacher and (scope != 'full' or any(x['sample'] or x['disable'] or x['goal'] for x in trials.values())):
        raise ValueError('Reference controllers do not use interventions or exploration')
    if not teacher:
        CycleActor(actor, digest(nominal))
    out.mkdir(parents=True, exist_ok=False)
    for code in sorted({s['program'] for s in trials.values()}):
        write(out/f'plan_{code}.json', plan(code))
    write(out/'protocol.json', dict(actor=None if teacher else digest(actor), nominal=digest(nominal),
                                    code=identity(), scope=scope, role=role, teacher=teacher,
                                    trials=trials, max_ticks=15500, rate_hz=20))


def execute(out, actor, nominal, project, domain, name, protocol, editor):
    spec = protocol['trials'][name]
    teacher = protocol['teacher']
    verify(project, protocol['code'], not teacher)
    filename = out/f"plan_{spec['program']}.json"
    assignment = plan(spec['program'])
    if (not name.isalnum() or list(out.glob(name+'.*')) or not 1 <= domain <= 101 or
            json.loads(filename.read_text()) != assignment or
            digest(nominal) != protocol['nominal'] or not teacher and digest(actor) != protocol['actor']):
        raise ValueError('Changed model, instruction or repeated trial')
    prefix = out/name
    env = {k: v for k, v in os.environ.items() if not k.startswith(('YARD_', 'SHANTUI_OBF_'))}
    # Separate Unity's CoreBusinessMetrics SQLite journals in concurrent
    # headless projects. Do not copy personal editor configuration.
    settings = project/'Library/V3WorkerConfig'
    settings.mkdir(mode=0o700, exist_ok=True)
    if settings.is_symlink() or not settings.resolve().is_relative_to(project):
        raise ValueError('Unexpected worker configuration path')
    env['XDG_CONFIG_HOME'] = str(settings)
    env.update(YARD_OUTPUT=str(prefix), YARD_DISPATCH_PLAN=str(filename), YARD_TRAFFIC='0',
               YARD_CAPTURE='0', YARD_AGENT='off', YARD_V3_PILOT='1', YARD_V3_RECORD='1',
               YARD_LOCALIZER='', YARD_SIM_DOMAIN=str(domain), YARD_SENSOR_SEED=str(spec['seed']),
               YARD_V3_CONTACT='1', YARD_V3_SCENE='standard', YARD_V3_HEIGHT=str(spec['height']),
               YARD_V3_MEDIUM=spec['medium'], YARD_V3_SITE=assignment['steps'][0]['source'],
               # Protocol, ROS and the recorder use radians. DispatchPanel's
               # text entry uses degrees, including in unattended batch mode.
               YARD_SPAWN=','.join(map(str, (*spec['spawn'][:2], math.degrees(spec['spawn'][2])))),
               YARD_V3_NOMINAL=str(nominal))
    if not teacher:
        env.update(YARD_V3_TRAVEL='circuit', YARD_V3_WRITER='policy', YARD_V3_RL=str(actor),
                   YARD_V3_CYCLE=protocol['scope'], YARD_V3_DISABLE=spec['disable'])
        if spec['goal'] is not None:
            env['YARD_V3_GOAL'] = str(spec['goal'])
        if spec['sample'] is not None:
            env['YARD_V3_SAMPLE'] = str(spec['sample'])
    command = [str(editor), '-batchmode', '-noaudio', '-projectPath', str(project),
               '-executeMethod', 'ShantuiYard.Editor.YardTrial.Run', '-logFile', f'{prefix}.log']
    print('Start', out, name, domain, flush=True)
    start = time.monotonic()
    result = subprocess.run(command, cwd=project, env=env, check=False, timeout=600)
    record = dict(name=name, runtime_s=round(time.monotonic()-start, 3), unity=result.returncode,
                  protocol_sha256=digest(out/'protocol.json'))
    write(out/f'{name}.run.json', record)
    print('End', out.name, name, result.returncode, record['runtime_s'], flush=True)
    if not (out/f'{name}.shadow.npz').exists():
        raise RuntimeError('Incomplete simulation trace ' + name)


def run(out, actor, nominal, projects, *, names=None, domain=71, editor=None, compress=False):
    run_group([(out, actor, names)], nominal, projects, domain=domain, editor=editor, compress=compress)


def run_group(batches, nominal, projects, *, domain=71, editor=None, compress=True):
    """Fill vacant workers across consecutive cells with the same bridge.

    The queue holds complete rollouts. Never switch models inside an editor
    session or share the reference and policy bridges in one deployment.
    """
    nominal = nominal.resolve()
    projects = [p.resolve() for p in projects]
    editor = editor or Path.home()/'Unity/Hub/Editor/2022.3.62f3/Editor/Unity'
    if not batches or not projects or domain < 1 or domain + len(projects) - 1 > 101:
        raise ValueError('Invalid queue')
    pending = queue.SimpleQueue()
    expected, teacher, seen = identity(), None, set()
    for out, actor, names in batches:
        out = out.resolve()
        actor = actor.resolve() if actor else None
        protocol = json.loads((out/'protocol.json').read_text())
        if (protocol['code'] != expected or protocol['nominal'] != digest(nominal)
                or protocol['actor'] != (digest(actor) if actor else None)
                or protocol['teacher'] != (actor is None)):
            raise ValueError('Code or checkpoint changed after freezing')
        if teacher is not None and teacher != protocol['teacher']:
            raise ValueError('Different bridges in one deployment')
        teacher = protocol['teacher']
        names = list(protocol['trials']) if names is None else names
        if not names or not set(names).issubset(protocol['trials']):
            raise ValueError('Invalid queue')
        for key in names:
            if (out, key) in seen:
                raise ValueError('Repeated rollout')
            seen.add((out, key))
            pending.put((out, actor, key, protocol))
    runner = execute
    if compress:
        from v3_cycle_archive import collect
        runner = collect

    def worker(j):
        time.sleep(.42*j)  # spread concurrent editor/cache startup
        while True:
            try:
                folder, model, key, spec = pending.get_nowait()
            except queue.Empty:
                return
            runner(folder, model, nominal, projects[j], domain+j, key, spec, editor)

    with deployment(projects, cycle=not teacher):
        with ThreadPoolExecutor(max_workers=len(projects)) as pool:
            for task in as_completed([pool.submit(worker, j) for j in range(len(projects))]):
                task.result()
