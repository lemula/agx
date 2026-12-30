"""Aggregate matched AGX evidence. Strictly separate training, validation and probes."""
import argparse
import csv
import json
from pathlib import Path

import numpy as np

from v3_trace import check, fingerprint
from v3_travel_cases import disturbances
from v3_travel_suite import ARMS, verify
from v3_travel_select import aggregate
from v3_collect import write


COMPARISONS = ('policy', 'initial', 'noPPO', 'noModulation', 'lpv')


def read(folder, design, role):
    p = json.loads((folder/'protocol.json').read_text())
    rows = json.loads((folder/'evaluation.json').read_text())
    check(p['trials'] == design and p['role'] == role and set(design) == set(rows), 'Wrong test group')
    for k, r in rows.items():
        check(r['name'] == k and r['spec'] == design[k] and r['actor_sha256'] == p['actor_sha256']
              and r['command_replay_error'] is not None, 'Incomplete trace validation')
    return p, rows


def common_distance(a, b):
    """Equal weight per paired trial, then equal weight per reached 20 cm point."""
    stats = {}
    for k in a:
        samples = []
        for x, y in zip(a[k].get('legs', ()), b[k].get('legs', ())):
            check(x['index'] == y['index'], 'Different leg numbering')
            if x.get('forward') != y.get('forward'):
                break
            samples.extend(zip(x.get('lateral_every_20cm_m', []), y.get('lateral_every_20cm_m', [])))
        if samples:
            rx, ry = np.sqrt(np.mean(np.square(samples), axis=0))
            stats[k] = dict(count=len(samples), a_m=float(rx), b_m=float(ry), delta_m=float(rx-ry))
    delta = [s['delta_m'] for s in stats.values()]
    return dict(paired=len(stats), no_shared_distance=sorted(set(a)-set(stats)),
                mean_delta_m=float(np.mean(delta)) if delta else None,
                median_delta_m=float(np.median(delta)) if delta else None,
                lower=sum(v < 0 for v in delta), details=stats)


def paired(a, b):
    check(set(a) == set(b), 'Missing paired result')
    exact = [key for key in a if a[key]['prefix_sha256'] == b[key]['prefix_sha256']]
    both = [key for key in a if a[key]['passed'] and b[key]['passed']]
    details = dict(n=len(a), prefix_identical=len(exact), joint_pass=len(both),
                   unmatched_prefixes=sorted(set(a)-set(exact)),
                   excluded_from_timing=sorted(set(a)-set(both)))
    if all('handover_state' in r for r in [*a.values(), *b.values()]):
        delta = np.array([np.subtract(a[k]['handover_state'], b[k]['handover_state']) for k in a])
        details.update(max_start_gap_m=float(np.linalg.norm(delta[:, :2], axis=1).max()),
                       max_initial_discrepancy=abs(delta).max(0).tolist())
    if all('legs' in r for r in [*a.values(), *b.values()]):
        details['common_progress'] = common_distance(a, b)
    if both:
        details.update(seconds_a=sum(a[k]['duration_s'] for k in both),
                       seconds_b=sum(b[k]['duration_s'] for k in both),
                       mean_delta_rmse_m=float(np.mean([a[k]['spatial_rmse'][0]-b[k]['spatial_rmse'][0]
                                                       for k in both])))
    return details


def by_direction(a, b):
    """20 cm bins on mutually reached legs, separately by direction and load.

    Each bin counts once for the distance-weighted RMS. Never append zeros
    to an early termination or discard a trial for failing its final check.
    Separate endpoint times include only cases accepted by both controllers.
    """
    check(set(a) == set(b), 'Missing directional pair')
    out = {}
    for k, primary in a.items():
        alternative = b[k]
        course = primary['spec']['course']
        check(course == alternative['spec']['course'], 'Different courses')
        load = 'loaded' if course == 'haul' else 'empty'
        for x, y in zip(primary['legs'], alternative['legs']):
            check(x['index'] == y['index'] and x['forward'] == y['forward'], 'Different directed legs')
            label = load + ('_forward' if x['forward'] else '_reverse')
            record = out.setdefault(label, dict(legs=0, bins=0, squared_m2=[0., 0.],
                                                joint_legs=0, joint_time_s=[0., 0.], no_common_bins=[]))
            record['legs'] += 1
            p, q = [leg.get('lateral_every_20cm_m', []) for leg in (x, y)]
            n = min(len(p), len(q))
            if n:
                record['bins'] += n
                for j, samples in enumerate((p, q)):
                    record['squared_m2'][j] += float(np.sum(np.square(samples[:n])))
            else:
                record['no_common_bins'].append([k, x['index']])
            if primary['passed'] and alternative['passed']:
                record['joint_legs'] += 1
                for j, leg in enumerate((x, y)):
                    record['joint_time_s'][j] += leg['steps']/100.
    for item in out.values():
        item['rmse_m'] = ([float(np.sqrt(v/item['bins'])) for v in item['squared_m2']]
                          if item['bins'] else [None, None])
    return out


def historical(root, now):
    """Phase 2 used the original stop window. Compare interventions on the
    same physical step denominator, not the extra new truth-stop verdict.
    """
    with (root/'short/ledger.csv').open() as f:
        records = {row['name']: row for row in csv.DictReader(f)}
    summary = {}
    for tag in ('m', 'n', 'p'):
        old = []
        for i in range(1, 7):
            row, cur = records[tag+str(i)], now['s'+str(i)]
            check(int(row['seed']) == cur['spec']['seed'] and int(row['start']) == cur['t0'] == 115,
                  'Unmatched straight replay')
            old.append(row)
        steps = sum(int(r['travel_steps']) for r in old)
        summary[tag] = dict(name=old[0]['controller'], steps=steps,
                            stopped=sum(r['stopped'] == 'True' for r in old),
                            passed=sum(r['stopped'] == r['within_carry_entire_leg'] == 'True'
                                       for r in old))
        if tag != 'm':
            for threshold in (1, 10):
                key = f'any_over_{threshold}pct'
                summary[tag][key] = sum(int(r[key]) for r in old)
    return summary


def stability(before, after):
    p1, a = read(before, disturbances(), 'stress')
    p2, b = read(after, disturbances(), 'stress')
    check(p1['code'] == p2['code'] and p1['nominal_sha256'] == p2['nominal_sha256'],
          'Different paired code or nominal model')
    stats = paired(a, b)
    # Identical random seeds do not make granular simulation bit-exact.
    # Publish all outcomes, plus the stricter identical-receipt subset.
    exact = [k for k in a if a[k]['prefix_sha256'] == b[k]['prefix_sha256']]
    stats['exact_receipts'] = dict(trials=exact)
    for label, results in [('before', a), ('after', b)]:
        stats[label] = aggregate(list(results.values()))
        stats['exact_receipts'][label] = aggregate([results[k] for k in exact]) if exact else None
        full = [r['prelift_peak_mm'] for r in results.values() if r['prelift_peak_mm'] is not None]
        if full:
            stats[label].update(prelift_max_mm=np.max(full, axis=0).tolist(),
                                prelift_mean_of_peaks_mm=np.mean(full, axis=0).tolist(),
                                n_prelift=len(full))
    return stats


def posture_trace(folder, key, r):
    """Split pre-action stroke error into accepted-target and tracking terms.

    The observed actuator position at k can only respond to commands through
    k-1. Keep transient high force distinct from software guard interventions.
    All values here are diagnostics after deployment, never policy features.
    """
    with (folder/f'{key}.exec.csv').open() as f:
        trace = list(csv.DictReader(f))
    ticks = np.arange(r['t0'], r['t1']+1)
    check(len(ticks) == r['steps'] and ticks[0] > 0 and ticks[-1] < len(trace),
          'Unexpected carry interval')
    loaded = r['spec']['course'] == 'haul' or (
        r['spec']['course'] == 'circuit' and trace[ticks[0]]['stage'] == 'ExitBay')
    if loaded and len(r['legs']) > 1:
        with np.load(folder/f'{key}.shadow.npz', allow_pickle=False) as a:
            check(str(a['actor_sha256']) == r['actor_sha256'], 'Different carry checkpoint')
            remaining = a['observation'][ticks//5, 68]*30.
        ticks = ticks[(ticks < r['legs'][1]['start_tick']) | (remaining >= 5.)]
    check(all(int(trace[i]['tick']) == i and int(trace[i-1]['tick']) == i-1
              and trace[i-1]['accepted'] == '1' for i in ticks), 'Missing previous actuator receipt')
    goal = [.070, .112 if loaded else .095]
    measured = np.array([[float(trace[i][c]) for c in ('lift', 'curl')] for i in ticks])
    previous = np.array([[float(trace[i-1][c]) for c in ('lift_cmd', 'curl_cmd')] for i in ticks])
    forces = abs(np.array([[float(trace[i][c]) for c in ('left_n', 'right_n', 'curl_n')] for i in ticks]))
    error = 1000.*(measured-goal)
    target_error = 1000.*(previous-goal)
    tracking = 1000.*(measured-previous)
    check(np.allclose(abs(error).max(0), r['carry_peak_mm'], rtol=0., atol=.0011),
          'Independent stroke reconstruction failed')
    check(np.allclose(error, target_error+tracking, rtol=0., atol=1.e-10),
          'Inconsistent previous-receipt decomposition')
    return ticks, error, target_error, tracking, forces


def posture_diagnostics(folder, key, r):
    ticks, error, target_error, tracking, forces = posture_trace(folder, key, r)
    strength = forces[:, :2].max(1)
    info = dict(carry_ticks=len(ticks), lift_high_force=int((strength > 105000).sum()),
                curl_high_force=int((forces[:, 2] > 109000).sum()),
                lift_force_peak_n=float(strength.max()), curl_force_peak_n=float(forces[:, 2].max()))
    for j, axis in enumerate(('lift', 'curl')):
        index = int(np.argmax(abs(error[:, j])))
        info.update({axis+'_'+name: value for name, value in dict(
            peak_tick=int(ticks[index]), measured_error_mm=float(error[index, j]),
            target_error_mm=float(target_error[index, j]), tracking_error_mm=float(tracking[index, j]),
            max_target_error_mm=float(abs(target_error[:, j]).max()),
            force_at_peak_n=float((strength if j == 0 else forces[:, 2])[index]),
            outside_2mm=int((abs(error[:, j]) > 2.).sum())).items()})
    return info


def flat_row(model, key, r, folder=None):
    c = r['corrections'] or {}
    drive = r['drive'] or {}
    dispatch = r['dispatch']
    delivery = dispatch['cycles'][0] if dispatch and dispatch['cycles'] else {}
    end = r['legs'][-1]
    return dict(model=model, name=key, course=r['spec']['course'], seed=r['spec']['seed'],
                program=r['spec']['program'], fixture=r['spec']['fixture'], material=r['material'],
                height=r['spec']['height'], sample=r['spec']['sample'], start=r['t0'],
                final=r['final'], reason=r['reason'], complete=r['complete'], passed=r['passed'],
                unity_exit=r.get('unity_exit'), physical_passed=r.get('physical_passed', r['passed']),
                speed_truth_ok=r['truth_stops_ok'], seconds=r['duration_s'], steps=r['steps'],
                corrections=c.get('any_over_1pct'), large=c.get('any_over_10pct'),
                intent_lock=c.get('intent_lock'), outside_lock=c.get('outside_lock_over_1pct'),
                hinge_block=drive.get('hinge_block'), target_clamp=drive.get('target_clamp'),
                windup_clamp=drive.get('windup_clamp'), motor_limit=drive.get('motor_limit_any'),
                drive_guard=drive.get('drive_guard'), combined=drive.get('combined'),
                combined_outside=drive.get('combined_outside'), with_motor=drive.get('with_motor'),
                lift_peak_mm=r['carry_peak_mm'][0], curl_peak_mm=r['carry_peak_mm'][1],
                rear_rmse_m=r['spatial_rmse'][0], front_rmse_m=r['spatial_rmse'][1],
                edge_rmse_m=r['spatial_rmse'][2], peak_hinge_rad=r['max_abs_hinge_rad'],
                endpoint_m=end['distance_m'], yaw_rad=end['yaw_rad'],
                payload_kg=delivery.get('carried_kg'), gain_kg=delivery.get('scale_gain_kg'),
                residual_kg=delivery.get('residual_kg'), receipt_pct=delivery.get('receipt_percent'),
                prefix_sha256=r['prefix_sha256'], actor_sha256=r['actor_sha256'],
                recovery_s=(r['recovery'] or {}).get('stable_2mm_s'),
                recovery_ok=(r['recovery'] or {}).get('met_probe'),
                gate_height_m=(end['gate'] or {}).get('height_m'),
                replay_error=r['command_replay_error'], p99_pipeline_ms=r['pipeline_p99_ms'],
                **(posture_diagnostics(folder, key, r) if folder else {}))


def leg_rows(model, key, row):
    for v in row['legs']:
        error = v.get('spatial_rmse', [None]*3)
        drift = v.get('carry_end_mm', [None]*2)
        yield dict(model=model, name=key, course=row['spec']['course'], leg=v['index'],
                   forward=v['forward'], start=v['start_tick'], end=v['tick'], steps=v['steps'],
                   reference_m=v['length_m'], progress_bins=len(v.get('lateral_every_20cm_m', [])),
                   rear_rmse_m=error[0], front_rmse_m=error[1], edge_rmse_m=error[2],
                   rear_peak_m=v.get('peak_lateral_m'), endpoint_m=v['distance_m'],
                   yaw_rad=v['yaw_rad'], hinge_rad=v['hinge_rad'], max_speed_mps=v['max_speed_26_mps'][0],
                   max_wheel_mps=v['max_speed_26_mps'][1], stable=v['truth_stable'],
                   carry_end_lift_mm=drift[0], carry_end_curl_mm=drift[1],
                   locks=v.get('intent_lock'), two_intents=v.get('two_intents'), accepted=v['passed'])


def csv_rows(path, rows):
    with path.open('x', newline='', encoding='utf-8-sig') as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def motion_summary(rows):
    """Summarize all reached legs, retaining failures and sensor/physical stop differences."""
    by_direction = {}
    for load, loaded in [('empty', False), ('loaded', True)]:
        for direction, forwards in [('forward', True), ('reverse', False)]:
            parts = [leg for r in rows.values() if (r['spec']['course'] == 'haul') == loaded
                     for leg in r['legs'] if leg['forward'] == forwards]
            if not parts:
                continue
            error = [s['spatial_rmse'][0] for s in parts if 'spatial_rmse' in s]
            by_direction[load+'_'+direction] = dict(
                legs=len(parts), steps=sum(s['steps'] for s in parts),
                per_leg_mean_rmse_m=float(np.mean(error)) if error else None,
                physical_stops=sum(s['truth_stable'] for s in parts),
                within_endpoint=sum(s['passed'] for s in parts),
                max_end_m=max(s['distance_m'] for s in parts),
                max_yaw_rad=max(s['yaw_rad'] for s in parts))
    return by_direction


def report(root, phase2, target):
    verify(root)
    selection = json.loads((root/'selection.json').read_text())
    sets = {}
    rows = []
    legs = []
    for label, (ref, role, spec) in ARMS.items():
        folder = root/'validation'/label
        p, suite = read(folder, spec, role)
        check(all(r['drive'] is not None for r in suite.values()), 'Missing actuator validation')
        check(p['code'] == selection['code'] and p['nominal_sha256'] == selection['nominal_sha256']
              == fingerprint(phase2/'nominal.json'), 'Unmatched deployment')
        if label in ('policy', 'negative', 'extended', 'circuit'):
            check(p['actor_sha256'] == selection['selected'], 'Post-selection actor change')
        else:
            check(p['actor_sha256'] == fingerprint(root/ref/'actor.npz'), 'Wrong baseline')
        sets[label] = suite
        for k, item in suite.items():
            parts = ({'circuit_'+key: value for key, value in item['sections'].items()}
                     if label == 'circuit' else {label: item})
            for section, part in parts.items():
                rows.append(flat_row(section, k, part, folder))
                legs.extend(leg_rows(section, k, part))
    neutral = json.loads((root/'noModulation/ablation.json').read_text())
    check(neutral['source'] == selection['selected'] and neutral['actor_sha256'] ==
          fingerprint(root/'noModulation/actor.npz') and fingerprint(root/'selected/actor.npz') ==
          selection['selected'], 'Wrong modulation ablation')
    with np.load(root/'noModulation/actor.npz', allow_pickle=False) as a, \
            np.load(root/'selected/actor.npz', allow_pickle=False) as b:
        check(set(a) == set(b) and all((not a[k].any() if k in ('head.4.weight', 'head.4.bias')
                                       else np.array_equal(a[k], b[k])) for k in a),
              'Other parameters changed in ablation')
    groups = {}
    for group, prefixes in [('paired', ('s',)), ('fresh', ('f',)), ('straight', ('s', 'f')),
                            ('curve', ('h',)), ('reversal', ('hr',)), ('loaded', ('l',)),
                            ('all', ('s', 'f', 'h', 'hr', 'l'))]:
        subset = {}
        for label in COMPARISONS:
            subset[label] = {k: r for k, r in sets[label].items() if k[:-1] in prefixes}
        groups[group] = {label: aggregate(list(suite.values())) for label, suite in subset.items()}
        for ref in COMPARISONS[1:]:
            groups[group]['paired_vs_'+ref] = paired(subset['policy'], subset[ref])
    integrated = sets['circuit']
    summary = dict(attempts=len(integrated), passed=sum(r['passed'] for r in integrated.values()),
                   active_steps=sum(r['steps'] for r in integrated.values()),
                   physical_steps=sum(r['physical_steps'] for r in integrated.values()),
                   stages={stage: aggregate([r['sections'][stage] for r in integrated.values()
                                             if stage in r['sections']])
                           for stage in ('ToBay', 'haul', 'ReturnPark')
                           if any(stage in r['sections'] for r in integrated.values())})
    target.mkdir(exist_ok=False, parents=True)
    csv_rows(target/'trials.csv', rows)
    csv_rows(target/'legs.csv', legs)
    negative = sets['negative']
    write(target/'summary.json', dict(selected=selection['selected'], groups=groups, circuit=summary,
                                     directions={k: motion_summary(sets[k]) for k in COMPARISONS},
                                     shared_distance={k: by_direction(sets['policy'], sets[k])
                                                      for k in COMPARISONS[1:]},
                                     editor_errors={label: {key: v['unity_exit'] for key, v in suite.items()
                                                            if v.get('unity_exit', 0) not in (0, 1)}
                                                    for label, suite in sets.items()},
                                     historical=historical(phase2, sets['policy']),
                                     noisy=stability(root/'holdBefore', root/'holdAfter'),
                                     negatives={k: dict(reason=r['reason'], complete=r['complete'],
                                                       passed=r['passed']) for k, r in negative.items()},
                                     probes={k: r['recovery'] or r['passed'] for k, r in sets['extended'].items()}))
    check(not any(r['complete'] for r in negative.values()), 'Unexpected success with a disabled action')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ('root', 'phase2', 'target'):
        parser.add_argument(key, type=Path)
    args = parser.parse_args()
    report(args.root, args.phase2, args.target)
