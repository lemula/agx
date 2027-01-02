"""Independent B0 replay and dispatch audit for a frozen, single-bucket simulation.

The V3 encoder records observations here. It never issues commands. Keep the
ordinary LPV solves and the original dispatch acceptance, including rolling
pre-lift at the hopper. No Gaussian action, drive-guard or policy stop evidence
exists for this controller.
"""
from collections import Counter, deque
import csv
import json
from pathlib import Path
from statistics import fmean
from types import SimpleNamespace

import numpy as np

import check_dispatch as dispatch
# Only the policy-independent clock/receipt/truth join and millimetre conversion.
from v3_cycle_audit import _carry, _read
from v3_cycle_material import contact, verify
from v3_cycle_run import digest, identity, plan, trial
from v3_dataset import Encoder, Nominal, pre_control
from v3_trace import ACT, check
from v3_travel_data import spatial_errors
from shantui_yard.v3_geometry import LegCursor

TEACHER = 'common-admittance-v1'
MAX_TICKS = 15500
TRANSIT = {'ToBay': ('ToBay',), 'haul': ('ExitBay', 'EnterDock'), 'ReturnPark': ('ReturnPark',)}


def _file(prefix, ext):
    return Path(f'{prefix}.{ext}')


def _evidence(prefix, nominal):
    folder = prefix.parent
    protocol = folder/'protocol.json'
    p = json.loads(protocol.read_text())
    proc = json.loads(_file(prefix, 'run.json').read_text())
    name = prefix.name
    check(name.isascii() and name.isalnum() and name == proc['name'] and
          proc['protocol_sha256'] == digest(protocol) and type(proc['unity']) is int and
          p['nominal'] == digest(nominal), 'Reference run or model mismatch')
    check(p['teacher'] is True and p['actor'] is None and p['scope'] == 'full' and
          p['role'] in ('pilot', 'dev', 'test', 'negative', 'diagnostic', 'repeat') and
          p['max_ticks'] == MAX_TICKS and p['rate_hz'] == 20 and p['code'] == identity() and
          not _file(prefix, 'drive.csv').exists(), 'Expected a frozen full B0 reference')
    spec = p['trials'][name]
    check(spec == trial(spec['program'], spec['medium'], spec['height'], spec['seed'],
                        spawn=spec['spawn']), 'Reference contains an intervention or exploration')
    target = folder/f"plan_{spec['program']}.json"
    check(json.loads(target.read_text()) == plan(spec['program']), 'Incorrect reference plan')
    return spec, proc['unity'], target


def _assignment(step, spec, truth):
    for r in truth:
        check(r['source'] == step['source'] and r['receiver'] == step['hopper'] and
              r['sensor_seed'] == spec['seed'] and
              all(abs(r[key]-v) < 1.e-5 for key, v in zip(dispatch.ROUTE_FIELDS[:3], spec['spawn'])),
              'Reference assignment, seed or initial pose mismatch')
    # On a controller exception the bridge creates a fresh actionless Fault
    # command. Its numeric diagnostics, including solves, default to zero.
    solves = [r['solves'] for r in truth]
    if truth[-1]['stage'] == 'Fault' and solves[-1] == 0:
        solves.pop()
    check(solves[0] == 0 and all(v == int(v) for v in solves) and
          all(a <= b for a, b in zip(solves, solves[1:])), 'Invalid LPV solve counter')


def _shadow(prefix, nominal, rows, exe):
    """Replay the common pre-action encoder using only preceding drive receipts."""
    with np.load(_file(prefix, 'shadow.npz'), allow_pickle=False) as z:
        check(set(z.files) == {'tick', 'observation', 'elapsed_ms', 'nominal_sha256'} and
              str(z['nominal_sha256']) == digest(nominal), 'Not a reference-only V3 shadow')
        ticks, x, elapsed = z['tick'], z['observation'], z['elapsed_ms']
    check(np.issubdtype(ticks.dtype, np.integer) and np.array_equal(ticks, np.arange(0, len(rows), 5)) and
          x.shape == (len(ticks), 160) and np.isfinite(x).all() and x.dtype == np.float32 and
          elapsed.shape == (len(rows),) and np.all(np.isfinite(elapsed) & (elapsed >= 0.)),
          'Incomplete or misaligned reference observation clock')
    encoder = Encoder(Nominal.load(nominal))
    changed = False
    deviation = np.zeros(160)
    for k, r in enumerate(rows):
        check(r['supervisor']['teacher'] == TEACHER and 'travel' not in r and 'short' not in r,
              'Non-reference control source')
        previous = [exe[k-1][a+'_cmd'] for a in ACT] if k else None
        obs = encoder.step(pre_control(r), previous, changed)
        if not k % 5:
            deviation = np.maximum(deviation, abs(obs.actor-x[k//5]))
        changed = bool(r['cmd']['waiting'] or r['cmd']['reason'])
    # Match the phase-2 recorder parity check. Only the six nominal-model
    # residuals have a tolerance for single-precision BLAS roundoff.
    check(np.all(deviation[:138] == 0.) and np.all(deviation[144:] == 0.) and
          np.all(deviation[138:144] <= 1.e-6), 'Reference observation replay mismatch')
    work = encoder.work
    meta = dict(vectors=len(ticks), max_abs_error=float(deviation.max()),
                contact_tick=work.contact_tick, weigh_tick=work.weigh_tick,
                estimate_kg=work.kg if work.weigh_tick is not None else None)
    return x, meta


def _travel(rows, exe, truth, x):
    """Nearest rear-axle projection on ground truth, independent of the path cursor."""
    errors, peaks = {}, {'loaded': [], 'empty': []}
    indices = {key: [] for key in TRANSIT}
    low = False
    for k, r in enumerate(rows[:len(exe)-1]):
        stage = r['stage_pre']
        for key, phases in TRANSIT.items():
            if stage not in phases:
                continue
            indices[key].append(k)
            # V3 measures the sealed posture on all of ExitBay and until
            # 5 m remain on EnterDock, sampled on the 20 Hz observation grid.
            # B0 can change direction between 20 Hz observations. On that
            # handover, never carry forward the previous leg's end distance.
            if stage == 'EnterDock':
                if k % 5 == 0:
                    low = x[k//5, 68]*np.float32(30.) >= 5.
                elif r['path_pre'].get('geometry') is not None:
                    guide = LegCursor().project(r['obs'], r['path_pre'])
                    check(guide is not None, 'Unverified dock handover')
                    low = np.float32(guide[1])/np.float32(30.)*np.float32(30.) >= 5.
            if stage != 'EnterDock' or low:
                peaks['loaded' if key == 'haul' else 'empty'].append((k, *_carry(exe[k], stage)))
            break
    for key, ids in indices.items():
        if ids:
            check(ids[-1]-ids[0]+1 == len(ids), 'Repeated reference travel section')
            samples = spatial_errors(SimpleNamespace(rows=rows, truth=truth, ticks=ids))
            if len(samples):
                errors[key] = float(np.sqrt(np.mean(samples[:, 0]**2)))
    stats = dict(truth_lateral_rmse_m=errors)
    for part, data in peaks.items():
        prefix = '' if part == 'loaded' else 'empty_'
        stats[prefix+'carry_steps'] = len(data)
        for j, axis in enumerate(('lift', 'curl'), 1):
            peak = max(data, key=lambda v: v[j]) if data else None
            stats[prefix+axis+'_mm'] = peak[j] if peak else None
            stats[prefix+axis+'_tick'] = peak[0] if peak else None
    return stats


def _inventory(step, rows, truth):
    """Use the physical weigh/verify windows even if the later drive home failed."""
    scale = step['hopper'].lower()+'_kg'
    inside = step['hopper'].lower()+'_inside'
    result = dict(kg=None, payload_kg=None, minimum_bucket_kg=None, particles_kg=None,
                  residual_kg=None, receipt_gain_kg=None, scale_span_kg=None, tipped=False)
    tip = next((t for t in truth if t['stage'] == 'Tip'), None)
    window = deque(maxlen=100)
    dwell = 0
    for r in rows:
        s, m = r['stage_pre'], r['obs']
        if s == 'Tip':
            held = (abs(m['lift']-.40) < .0015 and abs(m['curl']+.14) < .002 and abs(m['speed']) < .025)
            dwell = dwell+1 if held else 0
            if dwell >= 165:
                result['tipped'] = True
        if s == 'Verify':
            if abs(m['speed']) <= .025 and abs(m['lift']-.07) <= .002 and abs(m['curl']-.095) <= .002:
                window.append(m['hopper_kg'])
            else:
                window.clear()
    if tip is not None:
        result['last_scale_gain_kg'] = truth[-1][scale]-tip[scale]
        if len(window) == 100:
            base = rows[int(tip['tick'])]['obs']['hopper_kg']
            result.update(receipt_gain_kg=fmean(window)-base, scale_span_kg=max(window)-min(window))
    for stage in ('Weigh', 'Verify'):
        part = [r for r in truth if r['stage'] == stage]
        if not part:
            continue
        try:
            observed = dispatch.weighing(part)
        except ValueError:
            continue  # A failed physical run can terminate partway through weighing.
        if stage == 'Weigh':
            result.update(payload_kg=fmean(r['carried_kg'] for r in observed),
                          minimum_bucket_kg=min(r['bucket_kg'] for r in observed))
        elif tip is not None:
            gain = fmean(r[scale] for r in observed)-tip[scale]
            spread = max(r[scale] for r in observed)-min(r[scale] for r in observed)
            result.update(raw_gain_kg=gain, particles_kg=fmean(r[inside] for r in observed)-tip[inside],
                          residual_kg=max(fmean(r[k] for r in observed) for k in ('carried_kg', 'bucket_kg')))
            if spread < 25. and result['scale_span_kg'] is not None and result['scale_span_kg'] < 25.:
                result['kg'] = gain
    return result


def _physical(step, rows, exe, truth, trace, target, x, meta):
    n, final = len(exe)-1, exe[-1]['stage']
    check(final in ('Complete', 'Fault') or any(exe[-1][k] for k in ('hits', 'traffic_hits', 'emergency')),
          'Unexpected reference terminal')
    errors = {}

    def reject(reason, tick=None):
        errors.setdefault(reason, tick)

    if final != 'Complete':
        reason = rows[-1]['cmd']['reason'] if len(rows) > n else 'sensor frame rejected'
        reject(reason or final, n)
    if n >= MAX_TICKS:
        reject('Cycle timeout', MAX_TICKS)
    overload = peak = 0
    for k, q in enumerate(exe):
        if q['hits'] or q['traffic_hits'] or q['emergency']:
            reject('Collision or emergency stop', k)
        hard = max(abs(q['left_n']), abs(q['right_n'])) > 105000. or abs(q['curl_n']) > 109000.
        overload = overload+1 if hard else 0
        peak = max(peak, overload)
        if overload > 25 or abs(q['split']) >= .005 or abs(q['gamma']) > .415:
            reject('Actuator protection', k)
        if k < n:
            m = rows[k]['obs']
            if not (m['valid'] and m['enabled'] and m['clear']) or m['stop']:
                reject('Invalid measurement or clearance', k)
    stats = _travel(rows, exe, truth, x)
    ledger = _inventory(step, rows, truth)
    # No policy evidence hooks here. The ordinary dispatch audit must prove
    # the LPV solve increments, entry, pose, transfer and final parking itself.
    report = dispatch.audit(trace, target)
    if final == 'Complete':
        for item in report.get('errors', ()):
            reject(item)
        if not report['task_completed']:
            reject('Incomplete LPV dispatch')
        if meta['contact_tick'] is None or meta['weigh_tick'] is None:
            reject('Missing measured contact or weighing')
        seal = next((r for r in truth if r['stage'] == 'Seal'), None)
        if (not seal or meta['estimate_kg'] is None or meta['estimate_kg'] < 600. or
                abs(seal['estimate_kg']-meta['estimate_kg']) > .02):
            reject('Unconfirmed or insufficient load estimate')
        if not ledger['tipped'] or ledger['kg'] is None:
            reject('Incomplete discharge or unstable receipt')
        elif abs(ledger['kg']-ledger['receipt_gain_kg']) >= 25.:
            reject('Scale and measured receipt disagree')
        if set(stats['truth_lateral_rmse_m']) != set(TRANSIT):
            reject('Missing travel evidence')
        if not stats['carry_steps'] or not stats['empty_carry_steps']:
            reject('Missing carry interval')
    for key, value in stats['truth_lateral_rmse_m'].items():
        if value > .15:
            reject(key+' rear lateral RMSE exceeds 15 cm')
    for prefix in ('', 'empty_'):
        for axis in ('lift', 'curl'):
            value = stats[prefix+axis+'_mm']
            if value is not None and value > 2.:
                reject(('empty ' if prefix else 'loaded ')+axis+' exceeds 2 mm', stats[prefix+axis+'_tick'])
    physical = dict(ticks=n, final=final, lpv_solves=int(max(r['solves'] for r in truth)),
                    stage_steps=dict(Counter(r['stage_pre'] for r in rows[:n])),
                    hits=max(r['hits']+r['traffic_hits'] for r in exe), peak_overload_ticks=peak,
                    weighed=meta['weigh_tick'] is not None, contact_tick=meta['contact_tick'],
                    weigh_tick=meta['weigh_tick'], estimate_kg=meta['estimate_kg'],
                    parked=bool(final == 'Complete' and report.get('transit')),
                    dispatch_passed=report['task_completed'], errors=errors, reason=' | '.join(errors),
                    **stats, **ledger)
    physical['pass'] = bool(not errors and report['task_completed'])
    return physical


def evaluate(prefix: Path, nominal: Path) -> dict:
    """Return physical and process outcomes separately. A bad ledger raises ValueError."""
    prefix, nominal = Path(prefix), Path(nominal)
    try:
        spec, unity, target = _evidence(prefix, nominal)
        step, rows, exe, truth, trace, _ = _read(prefix, target)
        _assignment(step, spec, truth)
        material = verify(prefix, step['source'], spec['medium'], spec['height'])
        native = contact(prefix)
        check(native['frames'] == len(exe), 'Native trace does not match reference execution')
        x, meta = _shadow(prefix, nominal, rows, exe)
        physical = _physical(step, rows, exe, truth, trace, target, x, meta)
        n = physical['ticks']
        normal = unity == (0 if physical['final'] == 'Complete' else 1)
        passed = bool(normal and physical['pass'])
        reason = physical['reason'] if normal else f'Unexpected editor exit {unity}'
        result = dict(name=prefix.name, spec=spec, scope='full', actor=None, passed=passed,
                      course_pass=passed, unity=unity, exit_ok=normal, reason=reason, ticks=n,
                      decisions=None, seconds=n*.01, kg=physical['kg'], drive=None,
                      material=material, native=native, physical=physical, shadow=meta)
        json.dumps(result, allow_nan=False)
        return result
    except (OSError, TypeError, IndexError, KeyError, AttributeError, OverflowError, csv.Error) as exc:
        raise ValueError(f'Invalid reference evidence at {prefix}: {exc}') from exc
