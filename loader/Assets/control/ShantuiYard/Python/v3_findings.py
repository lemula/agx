"""Exploratory diagnostics on complete pilot buckets. Separate from all policy inputs."""
import argparse
import csv
from pathlib import Path

import numpy as np

from v3_dataset import ID, check, write_json
from v3_validate import read


def save_rows(path, rows):
    with path.open('w', newline='', encoding='utf-8') as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def describe(data):
    values = np.asarray(data, dtype=float)
    check(values.ndim == 1 and np.isfinite(values).all(), 'Invalid scalar summary')
    return dict(n=int(values.size), mean=float(values.mean()), median=float(np.median(values)),
                minimum=float(values.min()), maximum=float(values.max()), positive=int((values > 0.).sum()))


def load_summary(folder, names):
    diagnostics, signals = [], {}
    coverage = np.zeros((3, 3), int)
    activity = np.zeros(160, bool)
    fit = []
    for name in names:
        quality = read(folder/(name+'.quality.json'))
        with np.load(folder/(name+'.signals.npz'), allow_pickle=False) as data:
            si, err, valid, stage, cycles = [data[k] for k in ('si', 'residual', 'valid', 'stage_pre', 'cycle')]
        with np.load(folder/(name+'.policy.npz'), allow_pickle=False) as p:
            fit.append(p['ramp_rmse'][p['mask'].all(1)])
        activity |= np.asarray(quality['active_columns'])
        with (folder/(name+'.csv')).open(newline='') as f:
            rows = {int(r['tick']): r for r in csv.DictReader(f)}
        # Same pose/velocity bins as the independent empty check. Omit final hold.
        np.add.at(coverage, (np.digitize(si[:-1, ID['lift_m']], [.015, .18]),
                             (si[:-1, ID['speed_mps']] >= -.08).astype(int)
                             + (si[:-1, ID['speed_mps']] > .08).astype(int)), 1)
        for b in quality['buckets']:
            c = b['cycle']
            t, end = b['contact_tick'], b['reverse_tick']
            switch = int(np.flatnonzero((cycles == c) & (stage == 'Breakout'))[0])-1
            check(rows[switch]['stage'] == 'Breakout' and t < switch < end,
                  'Missing transition on the execution clock')
            # The teacher integrates speed. The V3 encoder projects the blade on
            # the entry normal. The latter is independently checked against Unity.
            depth = si[:, ID['lip_peak_m']]
            peak = float(depth[t:end].max())
            maximum = t+int(depth[t:end].argmax())
            check(np.all(valid[t:end, 4:]), 'Partial contact force support')
            update = dict(name=name, cycle=c, material=b['physical_material'],
                          confirm_tick=t, breakout_command_tick=switch, peak_tick=maximum,
                          teacher_advance_m=float(rows[switch]['advance']),
                          lip_at_breakout_m=float(depth[switch]), lip_peak_m=peak,
                          post_breakout_m=peak-float(depth[switch]),
                          time_to_peak_s=round((maximum-switch)*.01, 2),
                          rear_at_breakout_m=float(si[switch, ID['rear_advance_m']]),
                          curl_at_breakout_m=float(si[switch, ID['curl_m']]),
                          approach_lift_n=b['approach_force_n'][0], approach_curl_n=b['approach_force_n'][1],
                          loading_lift_n=float(err[t:end, 4].mean()), loading_curl_n=float(err[t:end, 5].mean()),
                          first_sec_lift_n=float(err[t:t+100, 4].mean()),
                          first_sec_curl_n=float(err[t:t+100, 5].mean()),
                          first_sec_depth_m=float(depth[t+100]), scale_kg=b['scale_kg'],
                          weighed_kg=b['measured_payload_kg'], scale_minus_estimate_kg=b['scale_kg']-b['measured_payload_kg'])
            diagnostics.append(update)
            if c == 1:
                signals[name] = (update, si[:t+100].copy(), err[:t+100, 4:].copy(), valid[:t+100, 4:].copy())
    return diagnostics, signals, dict(
        zero_columns=[k for k, i in ID.items() if not activity[i]],
        pose_velocity_counts=coverage.tolist(),
        fit_rmse_four_valid=np.sqrt(np.mean(np.vstack(fit)**2, axis=0)).tolist())


def first_load_pairs(prefixes, signals):
    pairs = []
    for p in prefixes:
        key = p['pair']
        by_material = {}
        t = p['first_unequal_tick']
        check(t is not None and t >= 20, 'No matched prefix to analyze')
        for suffix in ('a', 'b'):
            name = f'p{key:02}{suffix}'
            row, si, err, valid = signals[name]
            check(valid[t:t+10].all(), 'Missing initial response')
            by_material[row['material']] = (name, row, si, err)
        rock, sand = (by_material[key] for key in ('gravel', 'sand'))
        # These are the exact four acknowledged commands, observed with
        # one tick of lag. Report any mismatch rather than selecting good pairs.
        h = slice(ID['exec_lag_1_speed'], ID['exec_lag_1_valid']+1)
        equal = np.array_equal(rock[2][t+1:t+11, h], sand[2][t+1:t+11, h])
        force = (rock[3][t:t+10]-sand[3][t:t+10]).mean(0)
        out = dict(pair=key, gravel=rock[0], sand=sand[0], first_difference_tick=t,
                   equal_first_100ms_commands=equal, lift_difference_100ms_n=float(force[0]),
                   curl_difference_100ms_n=float(force[1]))
        for field in ('first_sec_lift_n', 'first_sec_curl_n', 'first_sec_depth_m', 'lip_peak_m', 'scale_kg'):
            out['delta_'+field] = rock[1][field]-sand[1][field]
        pairs.append(out)
    return pairs


def findings(folder):
    pilot, calib = read(folder/'pilot.json'), read(folder/'calibration.json')
    loads, signals, report = load_summary(folder, pilot['trials'])
    pairs = first_load_pairs(pilot['paired']['pairs'], signals)
    save_rows(folder/'depth_audit.csv', loads)
    save_rows(folder/'paired_response.csv', pairs)
    report.update(
        buckets={k: describe([r[k] for r in loads]) for k in loads[0]
                 if k not in ('name', 'cycle', 'material', 'confirm_tick', 'breakout_command_tick', 'peak_tick')},
        paired_rock_minus_sand={k: describe([r[k] for r in pairs]) for k in pairs[0]
                                if k.startswith(('delta_', 'lift_difference_', 'curl_difference_'))},
        identical_command_prefixes=sum(r['equal_first_100ms_commands'] for r in pairs),
        first_load_pairs=len(pairs),
        mean_scale_kg_by_material={k: describe([v['scale_kg'] for v in loads if v['material'] == k])
                                   for k in ('gravel', 'sand')})
    test = calib['splits']['test']
    report['relative_rmse_reduction'] = (1.-np.array(test['rmse'])/test['persistence_rmse']).tolist()
    check(sum(sum(r) for r in report['pose_velocity_counts']) == pilot['steps'], 'Pose coverage gap')
    write_json(folder/'findings.json', report)
    return report


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('folder', type=Path)
    print(findings(parser.parse_args().folder)['paired_rock_minus_sand'])
