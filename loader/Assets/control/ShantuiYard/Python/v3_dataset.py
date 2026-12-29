"""Reconstruct causal V3 observations and separate labels, truth and phase diagnostics."""
import argparse
import csv
import json
from math import radians
from pathlib import Path
import sys

import numpy as np

from check_dispatch import audit
from v3_collect import design, plan
from v3_trace import SAMPLES, check, fingerprint, read_pairs, windows

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/'ROS2/src/shantui_yard'))
from shantui_yard.v3_dynamics import Nominal
from shantui_yard.v3_observation import Encoder, NAMES, SCALES, TRAVEL, normalize, pre_control, schema
sys.path.pop(0)


# Global adapter units. Per-leg limits and guards are supplied separately.
ACTION_SCALE = np.array([2., .30, .084*.05, .115*.05])
ID = {key: i for i, key in enumerate(NAMES)}


def write_json(path, data):
    path.write_text(json.dumps(data, indent=2, allow_nan=False, ensure_ascii=False)+'\n', encoding='utf-8')


def verify_fixture(folder, name, spec):
    with (folder/f'{name}.fixture.csv').open(newline='') as f:
        grid = list(csv.DictReader(f))
    materials = {}
    for st, cx in [('S01', -12.3), ('S02', 0.)]:
        points = [p for p in grid if p['station'] == st]
        expected = (st == 'S01') != (spec['fixture'] == 'cross')
        check({(round(float(p['x'])-cx, 2), round(float(p['z']), 2)) for p in points} ==
              {(x, z) for x in (-.9, 0., .9) for z in (2.6, 3.2, 5.5)}, 'Incomplete voxel grid')
        for p in points:
            check(abs(float(p['friction_deg'])-(44 if expected else 39)) < .01 and
                  abs(float(p['density'])-1474) < .01 and abs(float(p['cohesion_pa'])) < .01 and
                  (round(float(p['z']), 2) != 3.2 or abs(float(p['height_m'])-.66*spec['height']) < .01),
                  f'{name}: physical condition mismatch')
        materials[st] = 'gravel' if expected else 'sand'
    return materials


def accepted(folder, name, spec):
    original = folder/f"plan_{spec['program']}.json"
    for p in [original, folder/f'{name}.plan.json']:
        check(json.loads(p.read_text()) == plan(spec['program']), f'{name}: plan changed')
    report = audit(folder/f'{name}.csv', original)
    check(report['passed'] and report['task_completed'] and report['final_stage'] == 'Complete',
          f'{name}: failed dispatch audit')
    expected = [*spec['pose'][:2], radians(spec['pose'][2])]
    check(np.allclose(report['transit']['start_xzyaw'], expected, atol=2e-5, rtol=0),
          f'{name}: wrong starting pose')
    with (folder/f'{name}.csv').open(newline='') as f:
        rows = list(csv.DictReader(f))
    check(all(int(r['sensor_seed']) == spec['seed'] and not int(r['moving']) for r in rows),
          f'{name}: seed or cross traffic mismatch')
    with (folder/f'{name}.obs.jsonl').open() as f, (folder/f'{name}.exec.csv').open(newline='') as g:
        pairs = read_pairs(f, csv.DictReader(g))
    check(int(rows[-1]['tick']) == len(pairs[1]), 'Audit does not cover the episode')
    for r in rows[:-1]:
        k = int(r['tick'])
        check(abs(float(r['cmd'])-pairs[1][k, 0]) <= 5.1e-5 and
              abs(float(r['rate'])-pairs[1][k, 1]) <= 5.1e-5, 'Command disagreement')
    return report, rows, pairs


def replay(folder, name, sent, model):
    """Consume current sensing and the previous receipt. Never read this tick's cmd to build x_t."""
    enc = Encoder(model)
    n = len(sent)+1
    si = np.zeros((n, 160), dtype=np.float32)
    response = np.zeros((n, 3, 6), dtype=np.float64)
    valid = np.zeros((n, 6), dtype=bool)
    cycles = np.zeros(n, dtype=np.int32)
    revisions = np.zeros(n, dtype=np.int32)
    corrected = False
    contact_pose = {}
    with (folder/f'{name}.obs.jsonl').open() as f:
        for k, line in enumerate(f):
            r = json.loads(line)
            check(r['supervisor']['teacher'] == 'common-admittance-v1',
                  f'{name}: specialized control in learning set')
            state = pre_control(r)
            cik = cycles[k] = state['cycle_pre']
            if state['path_pre'] is not None:
                revisions[k] = state['path_pre']['revision']
            sample = enc.step(state, sent[k-1] if k else None, corrected)
            si[k] = sample.si
            response[k] = sample.actual, sample.predicted, sample.residual
            valid[k] = sample.valid
            if k == enc.work.contact_tick:
                contact_pose[int(cik)] = (k, enc.work.normal)
            # Log intervention only after building the observation.
            corrected = bool(r['cmd']['waiting'] or r['cmd']['reason'])
    check(len(contact_pose) == max(cycles), f'{name}: missed physical contact')
    return si, response, valid, cycles, revisions, contact_pose


def bucket_metrics(name, idx, result, rows, exe, si, response, valid, stages, cycles, contacts):
    use = cycles == idx
    def first(stage):
        return int(np.flatnonzero(use & (stages == stage))[0])
    t, (nx, ny) = contacts[idx]
    reverse, weigh, seal, tip = map(first, ('Reverse', 'Weigh', 'Seal', 'Tip'))
    for key, begin, end in [('contact', first('Probe'), first('Fill')),
                            ('reverse_permitted', first('Breakout'), reverse+1),
                            ('weight_valid', weigh+147, seal+1), ('tip_permitted', first('Dock'), tip+1)]:
        on = np.flatnonzero(use & (si[:, ID[key]] > .5))
        check(len(on) and begin <= on[0] < end, f'{name}: {key} outside the permission interval')
    check(abs(t-first('Cut')+1) <= 2, f'{name}: mismatched contact time')
    reference_kg = float(next(r['estimate_kg'] for r in rows
                              if int(r['cycle']) == idx and r['stage'] == 'Seal'))
    estimated = float(si[seal, ID['weighed_kg']])
    check(abs(reference_kg-estimated) < .02, f'{name}: unstable weight estimate')
    origin = exe[t]
    dz = np.array([(float(r['lip_x'])-float(origin['lip_x']))*nx +
                   (float(r['lip_z'])-float(origin['lip_z']))*ny for r in exe[t:reverse]])
    err = dz - si[t:reverse, ID['lip_now_m']]
    check(np.max(np.abs(err)) <= .05, f'{name}: projected blade differs from independent audit')
    early = slice(first('Approach'), first('Probe'))
    load = slice(t, reverse)
    return dict(cycle=idx, station=result['source'], hopper=result['hopper'],
                scale_kg=result['scale_gain_kg'], particles_kg=result['particles_gain_kg'],
                measured_payload_kg=estimated, contact_tick=t, probe_tick=first('Probe'),
                reverse_tick=reverse, weigh_tick=weigh, seal_tick=seal, tip_tick=tip,
                lip_peak_m=float(si[load, ID['lip_peak_m']].max()),
                lip_rmse_m=float(np.sqrt(np.mean(err**2))), lip_max_error_m=float(abs(err).max()),
                approach_force_n=response[early, 2, 4:].mean(axis=0).tolist(),
                contact_mean_force_n=response[load, 2, 4:].mean(axis=0).tolist(),
                contact_valid=int(valid[load, 4:].all(axis=1).sum()), contact_steps=reverse-t)


def process(folder, name, model, *, nominal_file=None):
    nominal_file = nominal_file or folder/'nominal.json'
    check(json.loads(nominal_file.read_text(encoding='utf-8')) == model.to_dict(),
          'Encoding model does not match its provenance')
    spec = design()[name]
    materials = verify_fixture(folder, name, spec)
    report, audit_rows, pairs = accepted(folder, name, spec)
    states, sent, valid, stages, events, peak = pairs
    si, response, mask, cycles, revisions, contacts = replay(folder, name, sent, model)
    with (folder/f'{name}.exec.csv').open(newline='') as f:
        exe = list(csv.DictReader(f))
    buckets = [bucket_metrics(name, i, cycle, audit_rows, exe, si, response, mask, stages, cycles, contacts)
               for i, cycle in enumerate(report['cycles'], 1)]
    for b in buckets:
        b['physical_material'] = materials[b['station']]
    # Never cross a reversal / guard / segment update with an unmarked label.
    flags = [ID[key] for key in ('contact', 'reverse_permitted', 'tip_permitted', 'guard_changed')]
    switch = (np.diff(revisions) != 0) | (np.diff(si[:, flags], axis=0) != 0).any(axis=1)
    block = windows(states, sent, valid, stages, events | switch, direction=si[:, ID['gear']])
    ticks = block['tick']
    x = normalize(si)
    target = block['target']/ACTION_SCALE
    check(np.all(np.abs(target) <= 1.0001), 'Infeasible normalized label')
    check(np.all((target[:, 0]*si[ticks, ID['gear']])[block['mask'][:, 0]] >= 0.),
          'Opposite speed label')
    use = block['mask'].all(axis=1)
    path = si[:, ID['path_valid']].astype(bool)
    moving = np.isin(stages, TRAVEL)
    check(np.all(path[moving]), 'Lost travel path')
    check(np.all(si[:, 138:144][~mask] == 0.) and np.isfinite(x).all(), 'Unmasked invalid feature')
    check(use.mean() >= .80, 'Insufficient four-channel labels')
    # A sampler resets memory only at the first observation of a new bucket.
    # The reset flag is external bookkeeping, never concatenated to the 160 inputs.
    reset = np.r_[True, np.diff(cycles[ticks]) != 0]
    check(reset.sum() == len(buckets), 'Invalid sequence boundary')
    # File for learning: no absolute coordinates, simulation truth, material, phase or cycle ID.
    np.savez_compressed(folder/f'{name}.policy.npz', observation=x[ticks],
                        next_observation=x[ticks+SAMPLES], target=target.astype(np.float32),
                        mask=block['mask'], tick=ticks, reset=reset, physical_target=block['target'],
                        ramp_rmse=block['ramp_rmse'])
    # Separate audit product retains native units, unclipped errors and timing.
    z = response[:, 2]/model.sigma
    np.savez_compressed(folder/f'{name}.signals.npz', si=si, actual=response[:, 0],
                        nominal=response[:, 1], residual=response[:, 2], valid=mask,
                        z_noise=z, stage_pre=stages, cycle=cycles, revision=revisions)
    def clipped(values):
        return [int(np.sum((np.abs(values[:, j]) >= 5) & mask[:, j])) for j in range(6)]
    out = dict(name=name, pair=spec['pair'], steps=len(sent), windows=len(ticks), usable=int(use.sum()),
               projected_stops=int(block['stop_projection'].sum()),
               channel_labels=block['mask'].sum(axis=0).tolist(), tail_ticks=len(sent) % SAMPLES,
               command_error=peak.tolist(), ramp_rmse=np.sqrt(np.mean(block['ramp_rmse'][use]**2, axis=0)).tolist(),
               duration_s=report['duration_s'], lateral_rmse_m=report['truth_lateral_rmse_m'],
               park_error_m=report['transit']['park_error_m'], buckets=buckets, legs=int(revisions.max()),
               travel_ticks=int(moving.sum()), travel_path_valid=int((path & moving).sum()),
               noise_clipped=clipped(z), actor_clipped=clipped(si[:, 138:144]),
               residual_valid=mask.sum(axis=0).tolist(), active_columns=(abs(si).max(axis=0)>0).tolist(),
               hashes={f'{name}.{s}': fingerprint(folder/f'{name}.{s}') for s in
                       ('exec.csv', 'obs.jsonl', 'fixture.csv', 'csv', 'plan.json', 'policy.npz', 'signals.npz')})
    out['hashes']['nominal.json'] = fingerprint(nominal_file)
    write_json(folder/f'{name}.quality.json', out)
    return out


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('folder', type=Path)
    parser.add_argument('names', nargs='+')
    args = parser.parse_args()
    model = Nominal.load(args.folder/'nominal.json')
    write_json(args.folder/'schema.json', {**schema(), 'action_scale': ACTION_SCALE.tolist()})
    for name in args.names:
        result = process(args.folder, name, model)
        print(name, result['steps'], result['usable'], 'accepted', flush=True)
