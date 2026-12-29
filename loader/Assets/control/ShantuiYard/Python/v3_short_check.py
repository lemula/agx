"""Isolated short forward/reverse tests, separate from dispatch and the 20 demonstrations."""
import argparse
import csv
import json
from pathlib import Path
import sys

import numpy as np

from v3_collect import YARD, plan, simulate, write
from v3_dataset import ACTION_SCALE, Nominal, Encoder, pre_control, write_json
from v3_trace import DELTA, check, fingerprint, read_pairs, windows

sys.path.insert(0, str(YARD/'ROS2/src/shantui_yard'))
from shantui_yard.v3_bc_actor import Actor
from shantui_yard.v3_short import CASES, FIRST, SECOND, THIRD, FOURTH, Ramp, SPEED
sys.path.pop(0)


SECTIONS = ('design.json', 'recovery_design.json', 'guard_design.json', 'steering_design.json',
            'frozen_design.json')


def section(name):
    return next((i for i, names in enumerate((FIRST, SECOND, THIRD, FOURTH)) if name in names), 4)


def spec(part=0):
    return {name: dict(empty='short', program='S', height=1., pose=[-10, -12.8, 0],
                       seed=seed, fixture='empty', signed_distance_m=d, controller=mode)
            for name, (d, seed, mode) in CASES.items() if section(name) == part}


def prepare(root):
    folder = root/'short'
    folder.mkdir(exist_ok=False)
    write(folder/'plan_S.json', plan('S'))
    for i, path in enumerate(SECTIONS):
        write(folder/path, spec(i))


def weights(root, name):
    if CASES[name][-1] == 'recovery':
        return root/'short/recovery/actor.npz'
    return root/('short/refit' if CASES[name][-1].startswith('refit') else 'bc')/'actor.npz'


def frozen(root):
    folder = root/'short'
    return dict(files={str(p.relative_to(root)): fingerprint(p)
                       for p in (folder/'frozen_design.json', root/'nominal.json',
                                 root/'bc/actor.npz', folder/'refit/actor.npz')},
                adapter=fingerprint(YARD/'ROS2/src/shantui_yard/shantui_yard/v3_short.py'),
                first_motion_tick=115, speed_limit_mps=SPEED,
                criterion=('EmptyComplete plus independent physical stop checks and both carry strokes '
                           'within 2 mm throughout every travel step. No further model selection.'))


def run(root, names, project, unity, domain):
    folder = root/'short'
    for name in names:
        i = section(name)
        design = spec(i)
        check(json.loads((folder/SECTIONS[i]).read_text()) == design, 'Unexpected short-leg design')
        if i == 4:
            lock = folder/'freeze.json'
            if not lock.exists():
                check(not any((folder/f'{n}.run.json').exists() for n in design), 'Incomplete freeze')
                write(lock, frozen(root))
            check(json.loads(lock.read_text()) == frozen(root), 'Model or adapter changed after freeze')
        # Record guard stops and timeouts as failures. Infrastructure failures are
        # different: they are not allowed to pass subsequent trajectory audits.
        simulate(folder, name, design[name], unity, project, domain,
                 root/'nominal.json', weights(root, name))


def load_short(root, name):
    folder = root/'short'
    with (folder/f'{name}.obs.jsonl').open() as f, (folder/f'{name}.exec.csv').open(newline='') as g:
        pairs = read_pairs(f, csv.DictReader(g), short=True)
        f.seek(0)
        rows = [json.loads(line) for line in f]
    with np.load(folder/f'{name}.shadow.npz', allow_pickle=False) as a:
        shadow = {k: a[k] for k in a.files}
    return rows, pairs, shadow


def training_pair(root, name):
    check(name in CASES and name.startswith('a'), 'Only auxiliary teacher trials are training data')
    rows, (states, sent, valid, stages, events, _), shadow = load_short(root, name)
    check(rows[-1]['cmd']['stage'] == 'EmptyComplete' and valid.all()
          and all(r['short']['trial'] == name and r['short']['writer'] == 'lpv'
                  for r in rows[:-1] if r['stage_pre'] == 'ToBay'), 'Incomplete teacher leg')
    gear = 1 if CASES[name][0] > 0 else -1
    a = windows(states, sent, valid, stages, events, direction=np.where(stages == 'ToBay', gear, 0))
    n = len(a['tick'])
    x = shadow['observation'][:n]
    check(x.shape == (n, 160) and np.array_equal(a['tick'], shadow['tick'][:n])
          and str(shadow['nominal_sha256']) == fingerprint(root/'nominal.json'), 'Misaligned training input')
    # Burn in the original preparation, supervise only the independent leg.
    mask = a['mask'] & (stages[a['tick']] == 'ToBay')[:, None]
    return x, (a['target']/ACTION_SCALE).astype(np.float32), mask


def inspect_leg(root, name):
    folder = root/'short'
    distance, seed, mode = CASES[name]
    compare = mode == 'lpv'
    sign = 1 if distance > 0 else -1
    rows, (_, sent, valid, stages, _, peak), shadow = load_short(root, name)
    status = json.loads((folder/f'{name}.run.json').read_text())
    cmd = rows[-1]['cmd']
    passed = cmd['stage'] == 'EmptyComplete'
    check(passed or cmd['reason'] in ('Empty short-test envelope', 'Short-test timeout or path deviation',
                                       'Unexpected tracker solve or terminal overshoot',
                                       'Short leg terminal tolerance'), 'Unexpected interruption or software fault')
    check(status['trial'] == name and status['unity'] == (0 if passed else 1)
          and bool(cmd['reason']) != passed and valid.all(), 'Bad short trial termination')
    check(json.loads((folder/f'{name}.plan.json').read_text()) == plan('S'), 'Wrong test plan')
    with (folder/f'{name}.csv').open(newline='') as f:
        truth = list(csv.DictReader(f))
    check(int(truth[-1]['tick']) == len(sent) and all(int(o['sensor_seed']) == seed and
          float(o['bucket_kg']) == 0. and not int(o['moving']) and not int(o['delivered']) for o in truth),
          'Unexpected physical trial, load or traffic')
    start = int(np.flatnonzero(stages == 'ToBay')[0])
    check(start == 115 and np.all(stages[:start] == 'Prepare') and np.all(stages[start:] == 'ToBay')
          and not sent[:start, :2].any(), 'Changed preparation')
    check((int(truth[-1]['solves']) > 0) == compare, 'Unexpected LPV solve count')
    digest = fingerprint(root/'nominal.json')
    policy = weights(root, name)
    check(str(shadow['bc_sha256']) == fingerprint(policy) and str(shadow['nominal_sha256']) == digest and
          np.array_equal(shadow['tick'], np.arange(0, len(rows), 5)) and
          np.array_equal(shadow['reset'], shadow['tick'] == 0), 'Unexpected actor, nominal, cadence or reset')
    actor = Actor(policy, digest)
    encoder = Encoder(Nominal.load(root/'nominal.json'))
    check(np.all(abs(np.diff(sent[start-1:], axis=0)) <= DELTA+2e-6)
          and np.min(sent[start:, 0]*sign) >= -1.e-6 and np.max(abs(sent[start:, 0])) <= SPEED+1.e-6,
          'Direction, slew or speed limit violated')
    ramp = Ramp.for_mode(sign, mode)
    corrected, err = False, 0.
    for k, row in enumerate(rows):
        check(row['supervisor']['teacher'] == 'isolated-short-test-v1' and row['short']['trial'] == name,
              'Mixed short test')
        previous = sent[k-1] if k else None
        step = encoder.step(pre_control(row), previous, corrected)
        proposal = None
        if k % 5 == 0:
            proposal = actor.step(step.actor)
            check(np.array_equal(step.actor, shadow['observation'][k//5]) and
                  np.array_equal(proposal, shadow['bc'][k//5]), f'{name}: replay mismatch at tick {k}')
        if k == len(sent):
            break
        check(row['short']['writer'] == ('prepare' if k < start else mode), 'Multiple control paths')
        corrected = row['short']['changed']
        if k < start:
            continue
        check(step.si[75] == 1 and step.si[69] == sign and
              abs(row['path_pre']['length']-abs(distance)) < 1.e-6 and
              abs(row['path_pre']['speed_limit']-SPEED) < 1.e-7, 'Bad path inputs')
        if not compare:
            target, limits = ramp.step(k, previous, proposal, step.si[68],
                                       [row['obs']['lift'], row['obs']['curl']], row['obs']['gamma'])
            err = max(err, float(np.max(abs(target-sent[k]))))
            check(err < 2.e-6 and all(row['short'][key] == v for key, v in limits.items()),
                  f'{name}: incorrect action, provenance or flag at {k}')
    pose = np.array([[float(o[k]) for k in ('x', 'y', 'yaw', 'gamma', 'lift', 'curl')]
                     for o in truth if int(o['tick']) >= start])
    tx, ty = rows[start]['path_pre']['goal'][:2]
    end_error = np.hypot(pose[-1, 0]-tx, pose[-1, 1]-ty)
    final = rows[-1]['obs']
    e = np.array([[r['obs']['lift']-.07, r['obs']['curl']-.095] for r in rows[start:]])
    if passed:
        check(end_error <= .14 and abs(pose[-1, 2]) <= .06 and abs(pose[-1, 3]) <= .009
              and abs(final['speed']) < .025 and abs(final['wheel_speed']) <= .035
              and abs(final['gamma']) < .0091, 'Bad independent terminal check')
    changed = {key+'_steps': int(sum(r['short'].get(key, False) for r in rows[start:-1]))
               for key in ('changed', 'parking', 'opposite', 'slew', 'projected',
                           'carry_limit', 'brake_limit', 'hinge_limit')}
    # Count *actual* corrections separately. A flag can be set for an
    # arbitrarily small numerical clip. Reconstruct the proposed, unbounded
    # ramp independently of the adapter, starting at the last real receipt.
    if not compare:
        idx = np.arange(start, len(sent))
        anchor = idx-idx % 5
        previous = sent[anchor-1]
        requested = shadow['bc'][anchor//5].astype(float)*ACTION_SCALE
        requested[:, 2:] += previous[:, 2:]
        unconstrained = previous+(requested-previous)*((idx % 5+1)/5.)[:, None]
        frac = np.abs(unconstrained-sent[idx])/(5*DELTA)
        for j, key in enumerate(('speed', 'rate', 'lift', 'curl')):
            changed[key+'_over_1pct'] = int((frac[:, j] > .01).sum())
        changed['any_over_1pct'] = int((frac.max(axis=1) > .01).sum())
        changed['any_over_10pct'] = int((frac.max(axis=1) > .10).sum())
    else:
        changed.update({k+'_over_1pct': None for k in ('speed', 'rate', 'lift', 'curl', 'any')})
        changed['any_over_10pct'] = None
    if cmd['reason'] == 'Unexpected tracker solve or terminal overshoot':
        check(not int(truth[-1]['solves']) and end_error > .17, 'Unexplained solver or endpoint fault')
    if cmd['reason'] == 'Empty short-test envelope':
        check(not -.005 <= final['lift'] <= .11 or not -.005 <= final['curl'] <= .1151,
              'Unexplained short-test envelope fault')
    return dict(name=name, distance_m=distance, controller=mode, stopped=passed,
                reason=cmd['reason'], travel_steps=len(sent)-start, start=start, seed=seed,
                vectors=len(shadow['tick']), end_error_m=float(end_error),
                signed_progress_m=sign*(pose[-1, 0]+10.), peak_lateral_m=float(max(abs(pose[:, 1]+12.8))),
                end_hinge_rad=final['gamma'], end_speed_mps=final['speed'],
                peak_lift_deviation_m=float(abs(e[:, 0]).max()),
                peak_curl_deviation_m=float(abs(e[:, 1]).max()), end_lift_m=final['lift'], end_curl_m=final['curl'],
                carry_at_stop=bool(passed and np.max(abs(e[-1])) <= .002),
                within_carry_entire_leg=bool(passed and np.max(abs(e)) <= .002),
                lpv_solves=int(truth[-1]['solves']), max_command_error=max(max(peak), err), **changed)


def audit(root):
    folder = root/'short'
    check(json.loads((folder/'freeze.json').read_text()) == frozen(root), 'Frozen check mismatch')
    for i, path in enumerate(SECTIONS):
        check(json.loads((folder/path).read_text()) == spec(i), 'Changed short test design')
    digest = fingerprint(root/'nominal.json')
    models = {k: fingerprint(root/k/'actor.npz') for k in ('bc', 'short/refit', 'short/recovery')}
    for sub, parent in [('short/refit', 'bc'), ('short/recovery', 'short/refit')]:
        data = json.loads((root/sub/'protocol.json').read_text())
        metrics = json.loads((root/sub/'metrics.json').read_text())
        check(data['nominal'] == digest and models[parent] == data['parent'] and
              metrics['model_sha256'] == models[sub], 'Broken checkpoint lineage')
        check(sorted(data['auxiliary']) == [f'a{i}' for i in range(1, 9)], 'Unexpected training legs')
        if sub.endswith('recovery'):
            check(data['corrections'] == [f'{p}{k}' for p in ('b', 'r') for k in range(1, 7)],
                  'Changed recovery input list')
        for key, value in data['hashes'].items():
            check((root/key).resolve().is_relative_to(root.resolve()) and fingerprint(root/key) == value,
                  'Changed training data')
    all_rows = [inspect_leg(root, name) for name in CASES]
    grouped = {}
    # Verify that the comparison starts from the same accepted commands,
    # sensors and path, also when a new policy is tested on an old leg.
    for family in ('tbzrwscgj', 'uvhkl', 'mnp'):
        for i in range(1, 7):
            reference = None
            for prefix in family:
                name = prefix+str(i)
                with np.load(folder/f'{name}.shadow.npz', allow_pickle=False) as a:
                    prefix_x = a['observation'][:24]  # before the first differing travel action
                with (folder/f'{name}.exec.csv').open() as f:
                    cmds = [next(f) for _ in range(116)]
                if reference is not None:
                    check(np.array_equal(prefix_x, reference[0]) and cmds == reference[1],
                          f'{name} handover mismatch')
                reference = (prefix_x, cmds)
    for prefix in 'atbzrwscgjuvhklmnp':
        part = [r for r in all_rows if r['name'][0] == prefix]
        grouped[prefix] = dict(controller=part[0]['controller'], runs=len(part),
                               stopped=sum(int(q['stopped']) for q in part),
                               carry_at_stop=sum(int(q['carry_at_stop']) for q in part),
                               within_carry_entire_leg=sum(int(q['within_carry_entire_leg']) for q in part),
                               forward=sum(int(q['stopped'] and q['distance_m'] > 0) for q in part),
                               reverse=sum(int(q['stopped'] and q['distance_m'] < 0) for q in part),
                               peak_lift_mm=max(r['peak_lift_deviation_m'] for r in part)*1000,
                               peak_curl_mm=max(r['peak_curl_deviation_m'] for r in part)*1000,
                               flags=sum(r['changed_steps'] for r in part),
                               by_reason={k: sum(r[k+'_steps'] for r in part) for k in
                                          ('brake_limit', 'carry_limit', 'hinge_limit', 'opposite', 'slew')},
                               changes={key: None if part[0][key] is None else sum(r[key] for r in part)
                                        for key in part[0] if '_over_' in key},
                               steps=sum(r['travel_steps'] for r in part))
    with (folder/'ledger.csv').open('w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=list(all_rows[0]))
        writer.writeheader()
        writer.writerows(all_rows)
    result = dict(models=models, nominal=digest, runs=len(all_rows), summary=grouped,
                  online_vectors=sum(r['vectors'] for r in all_rows),
                  replay_max_abs=max(r['max_command_error'] for r in all_rows),
                  matched_handover=True, additional_conditions=sorted(z for z in CASES if z[0] in 'uvhkl'),
                  definitions={'stopped': 'EmptyComplete and independent physical terminal checks',
                               'carry_at_stop': 'stopped with both actual strokes within 2 mm of 70/95 mm',
                               'within_carry_entire_leg': 'same stroke condition for every travel step and end',
                               'group': ('a training; t,b,z,r,w,s development; u,v,h new lengths; '
                                         'c,g,k,j,l post-hoc guards; m,n,p frozen short-leg checks')})
    write_json(folder/'summary.json', result)
    return result


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('root', type=Path)
    parser.add_argument('--prepare', action='store_true')
    parser.add_argument('--trials', nargs='+', choices=tuple(CASES))
    parser.add_argument('--audit', action='store_true')
    parser.add_argument('--project', type=Path, default=YARD.parents[2])
    parser.add_argument('--domain', type=int, default=96)
    parser.add_argument('--unity', type=Path, default=Path.home()/'Unity/Hub/Editor/2022.3.62f3/Editor/Unity')
    args = parser.parse_args()
    root = args.root.resolve()
    if args.prepare:
        prepare(root)
    if args.trials:
        run(root, args.trials, args.project.resolve(), args.unity.resolve(), args.domain)
    if args.audit:
        print(audit(root)['summary'])
    if not (args.prepare or args.trials or args.audit):
        parser.error('Choose --prepare, --trials or --audit')
