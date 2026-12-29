"""Validate the fixed phase-one design and summarize the outputs of v3_phase1.sh."""
import csv
import json
from pathlib import Path
from statistics import fmean

from v3_response import require


CASES = {'sand': ['S02'], 'rock': ['S01'], 'mixed': ['S02', 'S01']}
MATERIALS = ('sand', 'gravel', 'sand_1550', 'gravel_1550')
LANES = ('left', 'center', 'right')


def summarize(folder):
    def read(name):
        return json.loads((folder / name).read_text(encoding='utf-8'))

    runs = {}
    for case, sources in CASES.items():
        with (folder / f'trace_{case}.csv').open(newline='') as stream:
            require(all(int(row['sensor_seed']) == 1173 and int(row['moving']) == 0
                        for row in csv.DictReader(stream)), f'{case}: unexpected seed or moving obstacle')
        audit = read(f'trace_{case}.report.json')
        q = read(f'trace_{case}.quality.json')
        cycles = audit['cycles']
        require(audit == read(f'ref_{case}.report.json') and q['legacy_audit_identical']
                and audit['passed'] and audit['task_completed']
                and [c['source'] for c in cycles] == sources, f'{case}: dispatch mismatch')
        runs[case] = dict(steps=q['accepted'], windows=q['windows_20hz'], usable=q['four_valid'],
                          duration_s=audit['duration_s'], lateral_rmse_m=audit['truth_lateral_rmse_m'],
                          park_error_m=audit['transit']['park_error_m'],
                          receipt_kg=[c['scale_gain_kg'] for c in cycles],
                          scale_minus_particles_kg=[round(c['scale_gain_kg'] - c['particles_gain_kg'], 2)
                                                    for c in cycles])
    report = read('response.json')
    fine = read('response_501.json')
    for lane, x in zip(LANES, [-.15, 0, .15]):
        for mat in MATERIALS:
            with (folder / f'v3_{lane}_{mat}.csv').open(newline='') as stream:
                row = next(csv.DictReader(stream))
                require(row['material'] == mat and row['pair_id'] == lane
                        and abs(float(row['lip_x']) - x) <= .01, f'{mat}/{lane}: wrong entry lane')
    for j, n in [(report, 251), (fine, 501)]:
        require(j['stations'] == n and j['commands_checked_ticks'] == [0, 1040]
                and j['pairing'] == 'pair_id' and not j['warnings']
                and set(j['materials']) == set(MATERIALS), 'Missing or incomplete response data')
        for mat in MATERIALS:
            params = j['materials'][mat]
            require(abs(params['density'] - (1550 if mat.endswith('_1550') else 1474)) < .01
                    and abs(params['friction_deg'] - (44 if mat.startswith('gravel') else 39)) < .01
                    and abs(params['cohesion_pa']) < .01, f'{mat}: unexpected AGX preset')
            lanes = [r['pair_id'] for r in j['trials'] if r['material'] == mat]
            require(sorted(lanes) == sorted(LANES), f'{mat}: incomplete pairing')
    means = {}
    for mat in MATERIALS:
        trials = [r for r in report['trials'] if r['material'] == mat]
        means[mat] = {k: fmean(r['station_mean'][k] for r in trials)
                      for k in ('lift_delta_n', 'curl_delta_n', 'slip')}
        means[mat]['advance_m'] = fmean(r['net_lip_advance_m'] for r in trials)
    contrasts = {}
    for tag, j in [('stations_251', report), ('stations_501', fine)]:
        contrasts[tag] = {p['right'] + ' minus ' + p['left']: {
            r['pair_id']: r['mean_delta']['lift_delta_n'] for r in p['pairs']}
            for p in j['comparisons']}
    totals = {k: sum(v[k] for v in runs.values()) for k in ('steps', 'windows', 'usable')}
    return dict(runs=runs, totals=totals, response_means=means, paired_lift_difference_n=contrasts)


def contrast_plot(summary, output):
    import matplotlib
    matplotlib.use('Agg')
    from matplotlib import pyplot as plt
    rows = [('gravel minus sand', 'Rock vs sand  /  1474 kg/m³'),
            ('gravel_1550 minus sand_1550', 'Rock vs sand  /  1550 kg/m³'),
            ('sand_1550 minus sand', '1550 vs 1474  /  Sand'),
            ('gravel_1550 minus gravel', '1550 vs 1474  /  Rock')]
    series = summary['paired_lift_difference_n']['stations_251']
    fig, ax = plt.subplots(figsize=(9.5, 4.25))
    fig.subplots_adjust(left=.31, bottom=.23, top=.77, right=.95)
    ink = '#193246'
    fig.text(.045, .89, 'Paired change in lift-cylinder load', weight='bold', size=16, color=ink)
    fig.text(.045, .81, 'Station mean per entry lane   /   Identical command sequence   /   Same pile geometry',
             color=ink, size=10)
    for i, (key, _) in enumerate(rows):
        values = list(series[key].values())
        ax.plot([min(values), max(values)], [i, i], color='#b8c8d2', lw=2, zorder=1)
    for lane, color, symbol in zip(LANES, ['#00756f', '#be5214', '#5362ae'], ['o', 's', '^']):
        ax.scatter([series[key][lane] for key, _ in rows], range(len(rows)), s=60, c=color,
                   edgecolor='white', marker=symbol, zorder=2, label=lane.capitalize())
    ax.scatter([fmean(series[key].values()) for key, _ in rows], range(len(rows)), marker='D',
               s=42, color=ink, edgecolor='white', label='Mean', zorder=3)
    ax.set_yticks(range(len(rows)), [title for _, title in rows])
    ax.set_ylim(3.5, -.5)
    ax.axvline(0, color=ink, lw=1)
    ax.set_xlabel('First condition minus second (N)', color=ink)
    ax.grid(axis='x', color='#e1e8ec')
    ax.spines[:].set_visible(False)
    ax.tick_params(colors=ink, length=0, pad=6)
    fig.legend(ncol=4, loc='lower center', frameon=False)
    fig.savefig(output, dpi=155)
    plt.close(fig)


if __name__ == '__main__':
    result = summarize(Path.cwd())
    contrast_plot(result, 'contrasts.png')
    Path('summary.json').write_text(json.dumps(result, indent=2, allow_nan=False) + '\n', encoding='utf-8')
    print(json.dumps(result['totals']))
