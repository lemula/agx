"""Offline torque-ceiling exposure during loaded travel, apart from command corrections.

The actuator can reach its shaft-torque bound even when the accepted stroke
setpoint is unchanged. Force proximity cannot reconstruct power limiting or
the counterfactual motion of an unbounded actuator. No signal is sent to the actor.
"""
import argparse
import csv
import json
from pathlib import Path

import numpy as np

from v3_collect import write
from v3_trace import check
from v3_travel_report import csv_rows, read

# Shantui_Electric prefab and ShantuiElectricDrive.ScrewAxis.MaxForce.
LIFT_FORCE = 2.*np.pi*.88*400./.020
CURL_FORCE = 2.*np.pi*.88*420./.020


def force_mask(force):
    check(force.ndim == 2 and force.shape[1] == 3 and np.isfinite(force).all(),
          'Three finite actuator forces required')
    gap = np.asarray([LIFT_FORCE, LIFT_FORCE, CURL_FORCE])-np.abs(force)
    check((gap >= -1.).all(), 'Measured force exceeds the configured ceiling')
    return abs(gap) <= 1.


def runs(mask):
    padded = np.r_[False, mask, False].astype(int)
    transitions = np.diff(padded)
    return list(zip(np.flatnonzero(transitions == 1), np.flatnonzero(transitions == -1)))


def trial_stats(folder, key, r):
    """Inspect each active pre-action frame. Use the previous accepted lift position."""
    with (folder/f'{key}.exec.csv').open() as stream:
        logs = list(csv.DictReader(stream))
    t = np.arange(r['t0'], r['t1']+1)
    check(len(t) == r['steps'] and t[0] > 0 and t[-1] < len(logs) and
          all(int(logs[k]['tick']) == k and logs[k-1]['accepted'] == '1' for k in t),
          'Invalid transport evidence')
    with np.load(folder/f'{key}.shadow.npz', allow_pickle=False) as a:
        check(str(a['actor_sha256']) == r['actor_sha256'], 'Changed policy')
        x = a['observation'][t//5]
    incoming = t >= r['legs'][1]['start_tick'] if len(r['legs']) > 1 else np.zeros(len(t), bool)
    transport = ~incoming | (30.*x[:, 68] >= 5.)
    sustained = transport & incoming & (abs(.415*x[:, 4]) >= .33)
    force = np.array([[float(logs[k][c]) for c in ('left_n', 'right_n', 'curl_n')] for k in t])
    lift, target, speed, gamma = np.array([
        [float(logs[k]['lift']), float(logs[k-1]['lift_cmd']),
         float(logs[k]['speed']), float(logs[k]['gamma'])] for k in t]).T
    ceiling = force_mask(force)
    both = ceiling[:, :2].all(1)
    touched = ceiling[:, :2].any(1) & transport
    error = (lift-.070)*1000.
    outside = (abs(error) > 2.) & transport
    check(abs(abs(error[transport]).max()-r['carry_peak_mm'][0]) < .001, 'Different loaded peak')
    peak = int(np.argmax(abs(error)*transport))
    clips = runs(touched)
    details = []
    for begin, end in clips:
        j = begin+int(np.argmax(abs(error[begin:end])))
        details.append(dict(first_tick=int(t[begin]), last_tick=int(t[end-1]),
                            steps=int(end-begin), simultaneous=int(both[begin:end].sum()),
                            peak_tick=int(t[j]), signed_error_mm=float(error[j]),
                            target_mm=float(1000.*(target[j]-.07)), tracking_mm=float(1000.*(lift[j]-target[j])),
                            gamma_rad=float(gamma[j]), speed_mps=float(speed[j]),
                            remaining_m=float(30.*x[j, 68]), reference_rad=float(.415*x[j, 4])))
    measure = dict(active_steps=len(t), carry_steps=int(transport.sum()),
                   bent_steps=int(sustained.sum()),
                   median_bend_speed_mps=float(np.median(speed[sustained])) if sustained.any() else None,
                   p90_bend_speed_mps=float(np.quantile(speed[sustained], .9)) if sustained.any() else None,
                   lift_active=int(ceiling[:, :2].any(1).sum()), curl_active=int(ceiling[:, 2].sum()),
                   lift_carry=int(touched.sum()), both_carry=int((both & transport).sum()),
                   lift_carry_runs=len(clips), peak_run=max([int(b-a) for a, b in clips], default=0),
                   lift_bent=int((touched & sustained).sum()), outside=int(outside.sum()),
                   simultaneous=int((outside & touched).sum()), peak_tick=int(t[peak]),
                   signed_error_mm=float(error[peak]), target_mm=float(1000.*(target[peak]-.07)),
                   tracking_mm=float(1000.*(lift[peak]-target[peak])),
                   lift_force_n=float(abs(force[peak, :2]).max()), peak_at_ceiling=bool(touched[peak]),
                   peak_both_at_ceiling=bool(both[peak]), peak_speed_mps=float(speed[peak]),
                   peak_gamma_rad=float(gamma[peak]), peak_remaining_m=float(30.*x[peak, 68]))
    return measure, details


def summarize(rows):
    keys = ('active_steps', 'carry_steps', 'bent_steps', 'lift_active', 'curl_active', 'lift_carry',
            'both_carry', 'lift_carry_runs', 'lift_bent', 'outside', 'simultaneous')
    totals = {key: sum(v[key] for v in rows) for key in keys}
    speeds = [v['median_bend_speed_mps'] for v in rows if v['median_bend_speed_mps'] is not None]
    return dict(n=len(rows), passed=sum(v['passed'] for v in rows),
                affected=sum(v['lift_carry'] > 0 for v in rows),
                longest=max(v['peak_run'] for v in rows),
                outside_cases=sum(v['outside'] > 0 for v in rows),
                worst_mm=max(abs(v['signed_error_mm']) for v in rows),
                mean_bend_mps=float(np.mean(speeds)) if speeds else None, **totals)


def peak_history(folder, key, tick, radius=40):
    """Unfiltered 100 Hz measurements for a diagnosed, never selected-on, event."""
    with (folder/f'{key}.exec.csv').open() as stream:
        logs = list(csv.DictReader(stream))
    rows = []
    check(tick > radius and tick+radius < len(logs), 'Incomplete peak window')
    for j in range(tick-radius, tick+radius+1):
        r, prev = logs[j], logs[j-1]
        check(int(r['tick']) == j and r['stage'] == 'EnterDock' and prev['accepted'] == '1',
              'Missing input before peak')
        rows.append(dict(name=key, tick=j, relative_s=(j-tick)*.01,
                         lift_mm=1000.*(float(r['lift'])-.070),
                         target_mm=1000.*(float(prev['lift_cmd'])-.070),
                         left_kn=abs(float(r['left_n']))/1000., right_kn=abs(float(r['right_n']))/1000.,
                         hinge_rad=float(r['gamma']), speed_mps=float(r['speed'])))
    return rows


def evaluation_groups(root):
    from v3_travel_challenge import designs, MODELS
    from v3_travel_replicates import CHECKPOINTS
    from v3_travel_stress import ARMS
    from v3_travel_tail import LABELS
    from v3_travel_value import ENDPOINTS, tests
    from v3_travel_refine import ROUNDS, COUNT
    groups = ['validation/policy', 'validation/circuit', 'reverse/freshRef', 'reverse/freshNew',
              'nonregression/policy', 'additional/selected', 'reverse/noisyRef', 'reverse/noisyNew']
    groups += ['replicates/test/'+name for name in CHECKPOINTS]
    groups += ['robustness/'+name for name in ARMS]+['tail/'+name for name in LABELS]
    groups += ['approach/'+model+'-'+label for model in MODELS for label in designs()]
    groups += ['value/test/'+name+'/'+label for name in ENDPOINTS for label in tests()]
    groups += ['speed/test/'+label for label in tests()]
    groups += ['guard/test/'+label for label in tests()]
    groups += [f'refine/g{i:02}/p{j}/rollouts' for i in range(ROUNDS) for j in range(COUNT)]
    groups += ['refine/test/'+arm+'/'+label for arm in ('primary', 'parent', 'refined')
               for label in tests()]
    groups += ['confirm/test/'+k+'/'+label for k in ('primary', 'candidate') for label in tests()]
    groups += ['pace/test/lpv/route']
    groups += [f'pace/test/{k}/{group}' for k in ('primary', 'fitted', 'trained')
               for group in ('route', 'loop', 'noise')]
    groups += [f'shock/g{i:02}/p{j}/rollouts' for i in range(5) for j in range(6)]
    groups += [f'shock/test/{k}/{group}' for k in ('primary', 'candidate')
               for group in ('haul', 'loop', 'noise')]
    if (root/'speed/reference').is_dir():
        groups += ['speed/reference/'+label for label in tests()]
    return groups


def report(root, nominal, output):
    from v3_travel_run import digest, source, YARD
    groups = evaluation_groups(root)
    summary, measures, events = {}, [], []
    for group in groups:
        base = root/group
        expected = json.loads((base/'protocol.json').read_text())
        check(expected['code'] == source(YARD) and expected['nominal_sha256'] == digest(nominal),
              'Changed runtime')
        _, data = read(base, expected['trials'], expected['role'])
        values = []
        for key, r in data.items():
            if r['spec']['course'] not in ('haul', 'circuit'):
                continue
            section = r.get('sections', {}).get('haul') if 'sections' in r else r
            if section is None:
                continue
            fields, cases = trial_stats(base, key, section)
            info = dict(group=group, name=key, seed=r['spec']['seed'], program=r['spec']['program'],
                        actor_sha256=r['actor_sha256'])
            values.append(dict(**info, passed=section['passed'], **fields))
            events.extend(dict(**info, **row) for row in cases)
        check(values, 'No completed handover for the force audit')
        measures.extend(values)
        summary[group] = summarize(values)
    output.mkdir(exist_ok=False)
    write(output/'summary.json', dict(lift_n=LIFT_FORCE, curl_n=CURL_FORCE, tolerance_n=1.,
                                      groups=summary))
    csv_rows(output/'trials.csv', measures)
    csv_rows(output/'episodes.csv', events)
    worst = max((v for v in measures if v['group'] == 'reverse/freshRef'),
                key=lambda v: abs(v['signed_error_mm']))
    csv_rows(output/'peak.csv', peak_history(root/worst['group'], worst['name'], worst['peak_tick']))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    for label in ('root', 'nominal', 'output'):
        parser.add_argument(label, type=Path)
    args = parser.parse_args()
    report(args.root, args.nominal, args.output)
