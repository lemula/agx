"""Fixed, paired simulation designs for V3 development. Runs never overwrite a trial."""
import argparse
import json
import os
from pathlib import Path
import subprocess
import sys
import time

YARD = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(YARD / 'ROS2/src/shantui_agent'))
from shantui_agent.contract import compile_choices, validate_plan
sys.path.pop(0)
sys.path.insert(0, str(YARD / 'ROS2/src/shantui_yard'))
from shantui_yard.v3_empty import experiments
sys.path.pop(0)


# Each row is an entire geometric template. Both material assignments use the
# same height, start pose, sensor seed, dispatch program and camera appearance.
# Reserve templates are used as whole pairs only, in order, if an attempt fails.
TEMPLATES = (
    ('S', 1., (-10, -12.8, 0), 1173),
    ('R', 1.01, (-10, -12.8, 0), 2174),
    ('S', .98, (-8, -16, 20), 3175),
    ('R', 1.02, (-5, -14, 180), 4176),
    ('S', 1.03, (-3, -16, 90), 5177),
    ('R', .97, (-7, -13, -10), 6178),
    ('S', .99, (4, -15.5, 26), 7179),
    ('R', 1.04, (-10, -14, 8), 8180),
    ('SR', .985, (-9, -13, 0), 9181),
    ('RS', 1.015, (-8, -15, 0), 10182),
    ('R', .975, (-10, -12.8, 0), 11183),
    ('S', 1.025, (-10, -14, 8), 12184),
    ('SR', .995, (-10, -12.8, 0), 13185),
    ('RS', 1.005, (-10, -12.8, 0), 14186),
    ('R', .96, (-9, -13, 0), 15187),
    ('S', .965, (-10, -12.8, 0), 16188),
)
LABELS = {'S': '干砂铲1斗', 'R': '碎石铲1斗', 'SR': '先干砂后碎石，各1斗', 'RS': '先碎石后干砂，各1斗'}


def plan(code):
    # The instruction selects stations. Physical material is recorded only by
    # independent native probes, never inferred from that instruction.
    ops = {'S': dict(source='S02', hopper='H03', loads=1),
           'R': dict(source='S01', hopper='H04', loads=1)}
    return validate_plan(compile_choices(LABELS[code], dict(groups=[ops[c] for c in code], alternate=False)))


def design():
    trials = {}
    for index, (code, scale, pose, seed) in enumerate(TEMPLATES, 1):
        for suffix, assignment in [('a', 'standard'), ('b', 'cross')]:
            trials[f'p{index:02}{suffix}'] = dict(pair=index, program=code, height=scale,
                                                  pose=list(pose), seed=seed, fixture=assignment)
    for name, (role, i, delay) in experiments().items():
        trials[name] = dict(empty=name, program='S', height=1., pose=[-10, -12.8, 0],
                            seed=20200+i, fixture='empty', role=role, delay=delay)
    return trials


def write(path, obj):
    with path.open('x', encoding='utf-8') as stream:
        json.dump(obj, stream, indent=2, ensure_ascii=False, allow_nan=False)
        stream.write('\n')


def prepare(out):
    out.mkdir(parents=True, exist_ok=True)
    for name in LABELS:
        write(out / f'plan_{name}.json', plan(name))
    write(out / 'design.json', design())


def simulate(out, trial, spec, editor, project, domain, nominal=None, bc=None, native=False, ballast=None):
    prefix = out / trial
    if not trial.isalnum() or any(out.glob(trial + '.*')):
        raise ValueError(f'Refusing to overwrite {trial}')
    filepath = out / f"plan_{spec['program']}.json"
    if json.loads(filepath.read_text(encoding='utf-8')) != plan(spec['program']):
        raise ValueError('Plan does not match the approved design')
    env = {k: v for k, v in os.environ.items() if not k.startswith(('YARD_', 'SHANTUI_OBF_'))}
    env.update(YARD_OUTPUT=str(prefix), YARD_DISPATCH_PLAN=str(filepath), YARD_TRAFFIC='0',
               YARD_CAPTURE='0', YARD_AGENT='off', YARD_V3_PILOT='1', YARD_V3_RECORD='1',
               YARD_LOCALIZER='', YARD_SIM_DOMAIN=str(domain), YARD_SENSOR_SEED=str(spec['seed']),
               YARD_V3_EMPTY=spec.get('empty', ''), YARD_V3_SCENE=spec['fixture'],
               YARD_V3_HEIGHT=str(spec['height']), YARD_SPAWN=','.join(map(str, spec['pose'])))
    if native:
        env['YARD_V3_CONTACT'] = '1'
    if ballast is not None:
        if spec.get('role') != 'test' or ballast not in (0, 200, 400, 600):
            raise ValueError('Ballast requires a separate held-out motion')
        env['YARD_V3_BALLAST_KG'] = str(ballast)
    short = spec.get('empty') == 'short'
    if short:
        if not bc or not nominal or native or ballast is not None:
            raise ValueError('Short simulations require the dedicated short-test runner')
        env['YARD_V3_SHORT'] = trial
    if nominal:
        if not nominal.is_file() or ('empty' in spec and not short):
            raise ValueError('Shadow requires a fitted nominal model and a dispatch task')
        env['YARD_V3_NOMINAL'] = str(nominal.resolve())
    if bc:
        if not nominal or not bc.is_file():
            raise ValueError('BC requires both a nominal response and frozen weights')
        env['YARD_V3_BC'] = str(bc.resolve())
    cmd = [str(editor), '-batchmode', '-noaudio', '-projectPath', str(project),
           '-executeMethod', 'ShantuiYard.Editor.YardTrial.Run', '-logFile', f'{prefix}.log']
    print('Start', trial, flush=True)
    started = time.monotonic()
    ret = subprocess.run(cmd, cwd=project, env=env, check=False)
    record = dict(trial=trial, runtime_s=round(time.monotonic()-started, 3), unity=ret.returncode)
    if ret.returncode == 0 and 'empty' not in spec:
        result = subprocess.run(['/usr/bin/python3', '-B', str(YARD/'Python/check_dispatch.py'),
                                 f'{prefix}.csv', str(filepath), '--output', f'{prefix}.report.json'],
                                stdout=subprocess.DEVNULL, check=False)
        record['dispatch'] = result.returncode
    write(out / f'{trial}.run.json', record)
    print(record, flush=True)
    return not record['unity'] and not record.get('dispatch')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('output', type=Path)
    parser.add_argument('--prepare', action='store_true')
    parser.add_argument('--trials', nargs='+', help='IDs from design.json, serial within one project')
    parser.add_argument('--project', type=Path, default=YARD.parents[2])
    parser.add_argument('--domain', type=int, default=96)
    parser.add_argument('--shadow', type=Path, help='nominal.json for read-only online verification')
    parser.add_argument('--bc', type=Path, help='optional frozen actor.npz for shadow inference only')
    parser.add_argument('--native', action='store_true', help='write AGX cutting measurements to an audit-only file')
    parser.add_argument('--ballast-kg', type=int, choices=(0, 200, 400, 600),
                        help='separate validation fixture for held-out empty motion programs')
    parser.add_argument('--unity', type=Path, default=Path.home()/'Unity/Hub/Editor/2022.3.62f3/Editor/Unity')
    args = parser.parse_args()
    out = args.output.resolve()
    if args.prepare:
        prepare(out)
    if args.trials:
        specs = json.loads((out/'design.json').read_text(encoding='utf-8'))
        if specs != design() or not set(args.trials).issubset(specs):
            parser.error('Unrecognized design or trial ID')
        # Keep the entire failure ledger. Never relabel a partial trial as a success.
        passed = [simulate(out, name, specs[name], args.unity.resolve(), args.project.resolve(),
                           args.domain, args.shadow, args.bc, args.native, args.ballast_kg) for name in args.trials]
        sys.exit(0 if all(passed) else 1)
