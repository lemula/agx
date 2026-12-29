"""Rebuild the V3 pilot dataset, audit matched prefixes and validate a separate shadow."""
import argparse
import csv
import json
from pathlib import Path
from statistics import fmean

import numpy as np

from v3_calibrate import calibrate
from v3_collect import design
from v3_dataset import (ACTION_SCALE, ID, Nominal, accepted, check, fingerprint, normalize, process,
                        replay, schema, verify_fixture, write_json)


def read(path):
    return json.loads(path.read_text(encoding='utf-8'))


def paired_probe(features, labels):
    """Leave a whole initial-scene pair out. Each held-out pair has one example of each class."""
    x = np.asarray(features, dtype=float)
    y = np.asarray(labels, dtype=float)
    check(x.shape[:2] == y.shape and np.all(np.sort(y, axis=1) == [-1, 1]), 'Unbalanced groups')
    scores = {'linear': [], 'rbf': []}
    for g in range(len(x)):
        train = x[np.arange(len(x)) != g].reshape(-1, x.shape[-1])
        signs = y[np.arange(len(x)) != g].ravel()
        center = train.mean(axis=0)
        scale = np.maximum(train.std(axis=0), 1e-5)
        a = (train-center)/scale
        b = (x[g]-center)/scale
        for key in scores:
            def kernel(u):
                if key == 'linear':
                    return u@a.T/a.shape[1]
                return np.exp(-np.mean((u[:, None]-a[None])**2, axis=2)/2)
            weights = np.linalg.solve(kernel(a)+.01*np.eye(len(a)), signs)
            prediction = np.where(kernel(b)@weights >= 0., 1., -1.)
            scores[key].append(float(np.mean(prediction == y[g])))
    return {k: dict(balanced_accuracy=fmean(v), by_pair=v) for k, v in scores.items()}


def paired_audit(folder, runs):
    """First loads only. Second loads have different histories even before contact."""
    summaries, early, late, labels = [], [], [], []
    for pair in sorted({r['pair'] for r in runs}):
        arm = [r for r in runs if r['pair'] == pair]
        check(len(arm) == 2, 'Incomplete pair')
        x, z = [], []
        for r in arm:
            with np.load(folder/(r['name']+'.signals.npz'), allow_pickle=False) as signals:
                x.append(normalize(signals['si']))
            with (folder/(r['name']+'.fixture.csv')).open(newline='') as f:
                z.append([(p['station'], p['x'], p['z'], p['height_m']) for p in csv.DictReader(f)])
        check(z[0] == z[1], 'Mismatched initial height samples')
        first = [r['buckets'][0] for r in arm]
        start = first[0]['probe_tick']
        check(start == first[1]['probe_tick'] and np.array_equal(x[0][:start], x[1][:start]),
              f'Pair {pair}: observable material difference before probing')
        end = min(b['contact_tick'] for b in first)
        diff = np.flatnonzero((x[0][:end] != x[1][:end]).any(axis=1))
        first_diff = int(diff[0]) if len(diff) else None
        # Equal-tick 200 ms windows. Summaries include the whole 160-D interface.
        for dst, t in [(early, start), (late, end)]:
            dst.append([np.concatenate((a[t-1], a[t-20:t].mean(axis=0),
                                        a[t-20:t].std(axis=0))) for a in x])
        labels.append([1 if b['physical_material'] == 'gravel' else -1 for b in first])
        summaries.append(dict(pair=pair, identical_until_probe=True, prefix_frames=start,
                              first_unequal_tick=first_diff, confirmed_contact_tick=end,
                              lead_s=None if first_diff is None else (end-first_diff)*.01,
                              toe_gap_m=None if first_diff is None else
                              float(x[0][first_diff, ID['toe_2_m']])*5.))
    return dict(pairs=summaries, before_probe=paired_probe(early, labels),
                before_confirmation=paired_probe(late, labels))


def aggregate(folder, runs):
    check(len(runs) == 20 and len({r['name'] for r in runs}) == 20, 'Expected twenty separate runs')
    check(len({r['hashes'][r['name']+'.exec.csv'] for r in runs}) == 20, 'Duplicate execution log')
    check(all(r['hashes']['nominal.json'] == fingerprint(folder/'nominal.json') for r in runs),
          'Model changed after encoding')
    buckets = [dict(name=r['name'], **b) for r in runs for b in r['buckets']]
    with (folder/'cycles.csv').open('w', newline='', encoding='utf-8') as f:
        writer = csv.DictWriter(f, fieldnames=list(buckets[0]))
        writer.writeheader()
        writer.writerows(buckets)
    # SI residuals, aligned by the measurement-based contact event, without truth feedback.
    with (folder/'contact_residuals.csv').open('w', newline='', encoding='utf-8') as f:
        writer = csv.writer(f)
        writer.writerow(['episode', 'cycle', 'tick', 'relative_s', 'lift_sum_n', 'nominal_lift_n',
                         'lift_residual_n', 'curl_n', 'nominal_curl_n', 'curl_residual_n',
                         'lift_valid', 'curl_valid', 'lip_instant_m', 'lip_peak_m', 'rear_m'])
        for r in runs:
            with np.load(folder/(r['name']+'.signals.npz'), allow_pickle=False) as a:
                si, y, p, e, v = [a[key] for key in ('si', 'actual', 'nominal', 'residual', 'valid')]
                for b in r['buckets']:
                    t = b['contact_tick']
                    for k in range(t-200, b['reverse_tick']):
                        writer.writerow([r['name'], b['cycle'], k, round((k-t)*.01, 2),
                                         y[k, 4], p[k, 4], e[k, 4], y[k, 5], p[k, 5], e[k, 5],
                                         int(v[k, 4]), int(v[k, 5]), si[k, 98], si[k, 97], si[k, 99]])
    stats = {k: sum(r[k] for r in runs) for k in ('steps', 'windows', 'usable', 'tail_ticks', 'projected_stops',
                                                   'travel_ticks', 'travel_path_valid')}
    for key in ('residual_valid', 'noise_clipped', 'actor_clipped', 'channel_labels'):
        stats[key] = np.sum([r[key] for r in runs], axis=0).tolist()
    stats['active_columns'] = int(np.any([r['active_columns'] for r in runs], axis=0).sum())
    for key in ('noise_clipped', 'actor_clipped'):
        stats[key+'_fraction'] = (np.array(stats[key])/stats['residual_valid']).tolist()
    stats.update(episodes=len(runs), loads=len(buckets), paired=paired_audit(folder, runs),
                 delivered_kg=sum(b['scale_kg'] for b in buckets),
                 max_mass_gap_kg=max(abs(b['particles_kg']-b['scale_kg']) for b in buckets),
                 max_lateral_rmse_m=max(r['lateral_rmse_m'] for r in runs),
                 max_park_error_m=max(r['park_error_m'] for r in runs),
                 max_lip_error_m=max(b['lip_max_error_m'] for b in buckets),
                 max_lip_rmse_m=max(b['lip_rmse_m'] for b in buckets),
                 total_duration_s=sum(r['duration_s'] for r in runs),
                 teacher_drive_max_abs=np.max([r['command_error'] for r in runs], axis=0).tolist(),
                 mean_contact_residual_n=np.mean([b['contact_mean_force_n'] for b in buckets], axis=0).tolist(),
                 mean_approach_residual_n=np.mean([b['approach_force_n'] for b in buckets], axis=0).tolist(),
                 nominal_sha256=fingerprint(folder/'nominal.json'),
                 trials=[r['name'] for r in runs])
    write_json(folder/'pilot.json', stats)
    return stats


def shadow_check(root, folder, name, *, native=True):
    with np.load(folder/f'{name}.shadow.npz', allow_pickle=False) as a:
        online = a['observation']
        ticks = a['tick']
        timing = a['elapsed_ms']
        check(str(a['nominal_sha256']) == fingerprint(root/'nominal.json'), 'Shadow model mismatch')
    # Separate numerical parity on the exact same inputs from the physics
    # repeatability of two different AGX simulations.
    verify_fixture(folder, name, design()[name])
    report, _, pairs = accepted(folder, name, design()[name])
    model = Nominal.load(root/'nominal.json')
    si, _, _, cycles, _, contacts = replay(folder, name, pairs[1], model)
    offline = normalize(si)
    n = len(offline)
    check(np.array_equal(ticks, np.arange(0, n, 5)) and timing.shape == (n,)
          and np.all(np.isfinite(timing) & (timing >= 0))
          and online.shape == (len(ticks), 160) and np.isfinite(online).all(),
          'Incomplete shadow horizon')
    delta = abs(offline[ticks]-online)
    # Compare discrete bits and all non-model features exactly. Single-precision
    # cancellation after the matrix product can differ across BLAS processes.
    check(np.all(delta[:, :138] == 0.) and np.all(delta[:, 144:] == 0.)
          and np.all(delta[:, 138:144] <= 1e-6), 'Online/offline encoder mismatch')
    check(read(root/f'{name}.plan.json') == read(folder/f'{name}.plan.json'), 'Changed plan')
    same = {ext: fingerprint(root/f'{name}.{ext}') == fingerprint(folder/f'{name}.{ext}')
            for ext in ('fixture.csv', 'exec.csv', 'csv', 'obs.jsonl')}
    check(same['fixture.csv'], 'Changed physical fixture')
    reference = read(root/f'{name}.report.json')
    with (root/f'{name}.exec.csv').open() as a, (folder/f'{name}.exec.csv').open() as b:
        first_diff = next((i for i, (p, q) in enumerate(zip(csv.DictReader(a), csv.DictReader(b)))
                           if p != q), None)
    result = dict(name=name, ticks=n, vectors=len(ticks), within_tolerance=True,
                  identical=bool(np.all(delta == 0.)), differing_values=int((delta != 0.).sum()),
                  maximum_abs_error=float(delta.max()),
                  repeat_match=same, first_different_execution_tick=first_diff,
                  repeat_duration_delta_s=report['duration_s']-reference['duration_s'],
                  repeat_receipt_delta_kg=[round(x['scale_gain_kg']-y['scale_gain_kg'], 3)
                                           for x, y in zip(report['cycles'], reference['cycles'])],
                  latency_ms_p50_p95_p99_max=np.percentile(timing, [50, 95, 99, 100]).tolist(),
                  native_enabled=native, cycles=[])
    if not native:
        check(not (folder/f'{name}.contact.csv').exists(), 'Unexpected native contact audit')
        result['cycles'] = [dict(cycle=c, confirmed=t) for c, (t, _) in contacts.items()]
        return result
    with (folder/f'{name}.contact.csv').open(newline='') as f:
        measured = list(csv.DictReader(f))
    check([int(r['tick']) for r in measured] == list(range(n)), 'Incomplete native contact audit')
    value = np.array([[float(r[c]) for c in ('contact_n', 'separation_n', 'deformation_n',
                                            'inner_kg', 'total_kg')] for r in measured])
    check(np.isfinite(value).all(), 'Nonfinite independent force')
    for cycle, (t, _) in contacts.items():
        def phase_tick(stage):
            return int(np.flatnonzero((cycles == cycle) & (pairs[3] == stage))[0])
        start, end = phase_tick('Probe'), phase_tick('Reverse')
        cut = value[start:end]
        def event(values, threshold):
            hit = np.flatnonzero(values >= threshold)
            return start+int(hit[0]) if len(hit) else None
        result['cycles'].append(dict(cycle=cycle, confirmed=t, native_1n=event(cut[:, 0], 1.),
                                     separation_1n=event(cut[:, 1], 1.), deformation_1n=event(cut[:, 2], 1.),
                                     native_100n=event(cut[:, 0], 100.), inner_1kg=event(cut[:, 3], 1.),
                                     total_1kg=event(cut[:, 4], 1.), peak_native_n=float(cut[:, 0].max())))
        if 'penetration_n' in measured[0]:
            penetration = np.array([float(r['penetration_n']) for r in measured[start:end]])
            valid = np.array([int(r['penetration_valid']) for r in measured[start:end]])
            check(np.isfinite(penetration).all() and np.all((valid == 1) | (penetration == 0.)),
                  'Invalid native penetration force')
            onset = event(penetration, 1.)
            check(onset is not None, 'Missing independent penetration measurement')
            result['cycles'][-1].update(penetration_1n=onset, confirm_lag_s=(t-onset)*.01,
                                        penetration_peak_n=float(penetration.max()),
                                        toe_at_onset_m=float(si[onset, ID['toe_2_m']]))
            if cycle == 1:
                with np.load(root/f'{name}.signals.npz', allow_pickle=False) as original:
                    same_prefix = np.array_equal(offline[:onset], normalize(original['si'][:onset]))
                pair = next(x for x in read(root/'pilot.json')['paired']['pairs']
                            if x['pair'] == design()[name]['pair'])
                first_diff = pair['first_unequal_tick']
                result['cycles'][-1].update(prefix_matches_main=bool(same_prefix),
                                            first_unequal_tick=first_diff,
                                            offset_ticks=None if first_diff is None else first_diff-onset)
    return result


def validate(folder, pairs, shadows=()):
    check(read(folder/'design.json') == design(), 'Trial declarations changed')
    check(len(pairs) == 10 and len(set(pairs)) == 10, 'Select ten complete templates')
    calibrate(folder)
    model = Nominal.load(folder/'nominal.json')
    write_json(folder/'schema.json', {**schema(), 'action_scale': ACTION_SCALE.tolist()})
    rows = []
    for pair in pairs:
        for suffix in ('a', 'b'):
            name = f'p{pair:02}{suffix}'
            result = process(folder, name, model)
            rows.append(result)
            print(name, result['steps'], result['usable'], flush=True)
    summary = aggregate(folder, rows)
    if shadows:
        checks = [shadow_check(folder, folder/'shadow', name) for name in shadows]
        write_json(folder/'shadow_report.json', checks)
    return summary


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('folder', type=Path)
    parser.add_argument('--pairs', type=int, nargs='+', default=list(range(1, 11)))
    parser.add_argument('--shadows', nargs='*', default=[])
    args = parser.parse_args()
    summary = validate(args.folder, args.pairs, args.shadows)
    print({k: summary[k] for k in ('episodes', 'loads', 'steps', 'windows', 'usable')})
