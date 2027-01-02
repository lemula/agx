"""Independent replay of the sensor-to-action path, actuator and physical ledgers.

Uses accepted 100 Hz commands as history, never the policy's latest proposal.
Reconstructs even partial trials. A non-accepted terminal Hold is not an action.
"""
from collections import Counter
import csv
import json
from pathlib import Path
import sys

import numpy as np

import v3_drive_audit as electric
from v3_cycle_audit import audit
from v3_cycle_material import verify as verify_material, contact
from v3_cycle_run import CycleActor, identity, digest, plan
from v3_trace import ACT, check, DELTA
sys.path.insert(0, str(Path(__file__).resolve().parents[1]/'ROS2/src/shantui_planning'))
from shantui_yard.v3_cycle_io import CycleEncoder
sys.path.pop(0)
from shantui_yard.v3_cycle_ramp import CycleRamp
from shantui_yard.v3_dynamics import Nominal
from shantui_yard.v3_observation import pre_control


def load(path):
    return json.loads(path.read_text())


def file(prefix, ext):
    return Path(f'{prefix}.{ext}')


def evidence(prefix, protocol, actor, nominal):
    name = prefix.name
    spec = protocol['trials'][name]
    rec = load(file(prefix, 'run.json'))
    check(rec['name'] == name and rec['protocol_sha256'] == digest(prefix.parent/'protocol.json') and
          digest(nominal) == protocol['nominal'] and digest(actor) == protocol['actor'],
          'Run/checkpoint mismatch')
    check(not protocol['teacher'] and protocol['code'] == identity(), 'Unexpected cycle software')
    instruction = plan(spec['program'])
    target = prefix.parent/f"plan_{spec['program']}.json"
    check(load(target) == instruction, 'Wrong dispatch plan')
    with file(prefix, 'csv').open() as f:
        first = next(csv.DictReader(f))
    check(first['source'] == instruction['steps'][0]['source'] and
          int(first['sensor_seed']) == spec['seed'] and all(
              abs(float(first[k])-v) < 1.e-5 for k, v in zip(('start_x', 'start_y', 'start_yaw'), spec['spawn'])),
          'Physical assignment mismatch')
    medium = verify_material(prefix, first['source'], spec['medium'], spec['height'])
    native = contact(prefix)
    result = audit(prefix, target)
    check(native['frames'] == result['ticks']+1, 'Native trace does not match execution')
    return spec, rec, medium, native, result


def arrays(prefix, protocol, spec):
    with file(prefix, 'obs.jsonl').open() as reader:
        rows = [json.loads(line) for line in reader]
    with file(prefix, 'exec.csv').open() as stream:
        executed = list(csv.DictReader(stream))
    n = len(executed)-1
    check(n > 0 and len(rows) in (n, n+1), 'Inconsistent end of trial')
    sent = np.asarray([[v[k+'_cmd'] for k in ACT] for v in executed[:-1]], dtype=float)
    check(np.isfinite(sent).all(), 'Invalid receipt')
    drive = electric.read(prefix.parent, prefix.name, sent, rows)
    with np.load(file(prefix, 'shadow.npz'), allow_pickle=False) as saved:
        shadow = {k: saved[k] for k in saved.files}
    ticks = np.arange(0, len(rows), 5)
    m = len(ticks)
    check(np.array_equal(shadow['tick'], ticks) and np.array_equal(shadow['reset'], ticks == 0)
          and str(shadow['actor_sha256']) == protocol['actor'] and
          str(shadow['nominal_sha256']) == protocol['nominal'] and
          int(shadow['sample']) == (spec['sample'] or -1), 'Model version or policy grid')
    for k, shape in dict(observation=(m, 160), action=(m, 4), mu=(m, 4), z=(m, 4),
                         logp=(m,), mask=(m, 4), log_std=(m, 4), goals=(m, 2),
                         rise=(m,), elapsed_ms=(len(rows),), inference_ms=(m,)).items():
        check(shadow[k].shape == shape and np.isfinite(shadow[k]).all(), 'Bad recorded '+k)
    return rows, sent, drive, shadow


def replay(prefix, spec, protocol, actor, nominal):
    rows, sent, drive, shadow = arrays(prefix, protocol, spec)
    net = CycleActor(actor, digest(nominal), spec['sample'], goal_lock=spec['goal'])
    encoder = CycleEncoder(Nominal.load(nominal))
    adapter = CycleRamp(spec['disable'])
    changed = False
    errors = np.zeros(4)
    scheduled = np.zeros_like(sent)
    lock = np.zeros(len(sent), dtype=bool)
    slew = lock.copy()
    upper = np.empty_like(sent)
    for k, row in enumerate(rows):
        ack = sent[k-1] if k else None
        record = row['travel']
        check(row['supervisor']['teacher'] == 'isolated-cycle-v1' and record['writer'] == 'cycle'
              and record['scope'] == protocol['scope'] and record['disabled'] == spec['disable'],
              'Unexpected writer, stage or intervention')
        obs = encoder.step(pre_control(row), ack, changed)
        x = obs.si
        a = None
        if k % 5 == 0:
            i = k//5
            a = net.step(obs.actor)
            terms = dict(observation=obs.actor, action=a, z=net.z, mu=net.mu, mask=net.mask,
                         log_std=net.log_std, rise=net.rise, goals=(net.prediction, net.goal))
            for key, arr in terms.items():
                # The legacy float32 goal dot product can differ by a few
                # ULPs between BLAS kernels. Record sub-micrometre tolerance.
                same = np.array_equal(arr, shadow[key][i])
                if key == 'goals':
                    same = max(abs(shadow[key][i]-arr)) < 2.e-7
                check(same, f'{key} replay failed at {k}')
            check(abs(net.logp-shadow['logp'][i]) <= 1.e-6, 'Policy likelihood mismatch')
        if k == len(sent):
            break
        m = row['obs']
        if not k:
            ack = np.array([0., 0., m['lift'], m['curl']])
        path = row['path_pre']
        cap = path['speed_limit'] if path else float(x[70])
        if row['stage_pre'] == 'Reverse':
            cap = min(cap, .375+max(0., m['lift']-.036)*9.)
        out, guard = adapter.step(k, ack, a, int(x[69]), cap, (m['lift'], m['curl']))
        for key, value in guard.items():
            if isinstance(value, list):
                check(max(abs(np.asarray(value)-record[key])) <= 2.e-6, 'Guard replay mismatch')
            else:
                check(value == record[key], 'Guard event mismatch')
        cmd = row['cmd']
        errors = np.maximum(errors, abs(sent[k]-out))
        check(max(abs(out-np.array([cmd[ch] for ch in ACT]))) <= 2.e-6, 'Not the policy command')
        changed = bool(record['changed'] or cmd['waiting'] or cmd['reason'])
        scheduled[k] = guard['raw']
        upper[k] = abs(scheduled[k]-sent[k])/(5.*DELTA)
        lock[k] = guard['lock']
        slew[k] = guard['slew']
    check(np.max(errors) <= 2.e-6, 'Unity receipt disagreement')
    info = electric.summarize(drive, np.arange(len(sent)), upper, lock)
    active = ~lock
    top = upper.max(axis=1) > .01
    bottom = electric.intervention(drive)
    corrected = (top | bottom) & active
    stage = np.array([r['stage_pre'] for r in rows[:len(sent)]])
    info.update(lock=int(lock.sum()), upper=int(top.sum()), upper_outside=int((top & active).sum()),
                axis_outside=(upper[active] > .01).sum(0).tolist(), slew=int(slew.sum()),
                stage_outside=dict(Counter(stage[corrected].tolist())),
                stage_steps=dict(Counter(stage.tolist())), max_error=errors.tolist())
    check(info['combined_outside'] == int(corrected.sum()), 'Correction accounting')
    x = shadow['observation']
    act = x[:, 120].astype(bool)
    g = shadow['goals'][act, 1]
    info['goal'] = None if not len(g) else dict(first=float(g[0]), last=float(g[-1]),
                                                low=float(min(g)), high=float(max(g)), n=len(g))
    return info, shadow, stage, upper, bottom, lock


def evaluate(prefix, actor, nominal):
    protocol = load(prefix.parent/'protocol.json')
    spec, proc, material, native, physical = evidence(prefix, protocol, actor, nominal)
    drive, shadow, stage, delta, bottom, lock = replay(prefix, spec, protocol, actor, nominal)
    n = physical['ticks']
    final = physical['final']
    # Weighed deliberately ends without a station receipt. YardTrial returns
    # 1 for any non-delivery. Only this curriculum can accept that exact pair.
    partial = protocol['scope'] == 'cut'
    expected = 0 if final == 'Complete' else 1
    normal = proc['unity'] == expected
    cut_ok = bool(physical.get('cut_pass', False) and final == 'Weighed' and partial and normal)
    passed = bool(normal and physical['pass'] and n < protocol['max_ticks'] and not partial)
    reason = physical['reason'] if normal else f"Unexpected editor exit {proc['unity']}"
    return dict(name=prefix.name, spec=spec, scope=protocol['scope'], actor=protocol['actor'],
                passed=passed, course_pass=cut_ok if partial else passed, unity=proc['unity'],
                exit_ok=normal, reason='' if cut_ok or passed else reason, ticks=n,
                decisions=(n+4)//5, kg=physical['kg'], seconds=n*.01, drive=drive,
                material=material, native=native, physical=physical)
