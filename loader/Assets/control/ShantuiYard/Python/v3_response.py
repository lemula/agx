"""Compare matched 100 Hz straight approaches, one Unity CSV per trial.

Group by material. Within each material supply repeats in the same order, or
include a constant pair_id column in every CSV. Select the unloaded tare and
subsequent probe windows explicitly when contact timing changes. All tick
bounds are inclusive. The analysis does not detect contact or infer soil force.
"""
import argparse
import csv
from itertools import combinations
import json
import math
from pathlib import Path
from statistics import fmean


HZ = 100
STATIONS = 251
TARE_START, TARE_END, PROBE_START = 700, 840, 850
PARAMS = ('density', 'friction_deg', 'cohesion_pa')
COMMANDS = ('speed_cmd', 'rate_cmd', 'lift_cmd', 'curl_cmd')
SENSORS = ('speed', 'wheel_speed', 'lift', 'curl', 'left_n', 'right_n', 'curl_n',
           'lip_x', 'lip_y', 'lip_z', 'reach')
FIELDS = ('tick', 'material') + PARAMS + SENSORS + COMMANDS
FORCES = ('lift_delta_n', 'curl_delta_n')
METRICS = FORCES + ('speed', 'wheel_gap_mps', 'slip', 'elapsed_s')


def require(condition, message):
    if not condition:
        raise ValueError(message)


def read_trial(path):
    rows = []
    with path.open(encoding='utf-8-sig', newline='') as data:
        reader = csv.DictReader(data)
        headers = reader.fieldnames or []
        missing = sorted(set(FIELDS) - set(headers))
        require(not missing, f'{path}: missing {missing}')
        require(len(set(headers)) == len(headers), f'{path}: duplicate column')
        settings = PARAMS + (('initial_height_m',) if 'initial_height_m' in headers else ())
        for row in reader:
            where = f'{path}:{reader.line_num}'
            require(None not in row and None not in row.values(), f'{where}: malformed row')
            row['material'] = row['material'].strip()
            require(row['material'], f'{where}: empty material')
            if 'pair_id' in row:
                row['pair_id'] = row['pair_id'].strip()
                require(row['pair_id'], f'{where}: empty pair_id')
            for name in settings + SENSORS + COMMANDS + ('tick',):
                try:
                    row[name] = float(row[name])
                except ValueError:
                    raise ValueError(f'{where}: invalid {name}') from None
                require(math.isfinite(row[name]), f'{where}: nonfinite {name}')
            require(row['tick'].is_integer() and row['tick'] >= 0, f'{where}: invalid tick')
            row['tick'] = int(row['tick'])
            if rows:
                require(row['tick'] == rows[-1]['tick'] + 1, f'{where}: discontinuous tick')
                for key in ('material', 'pair_id') + settings:
                    require(row.get(key) == rows[0].get(key), f'{where}: changed {key}')
            rows.append(row)
    require(rows, f'{path}: no samples')
    return rows


def slip(row):
    # Same forward traction proxy as traction_report. Low wheel speeds are
    # unobserved here, rather than counted as evidence of low slip.
    wheel = row['wheel_speed']
    return max(0., min(1., 1. - row['speed'] / wheel)) if wheel > .1 else None


def pose_gap(a, b):
    return max(abs(a[k] - b[k]) for k in ('lift', 'curl'))


def tare_response(row, tare, tolerance):
    """Average within a stroke tolerance, retaining sign and rejecting extrapolation."""
    # Unloaded suspension oscillations can move the strokes by nanometres.
    # Selecting just the nearest samples would condition tare on oscillator phase.
    gaps = [pose_gap(row, ref) for ref in tare]
    row['tare_gap_m'] = min(gaps)
    refs = [ref for gap, ref in zip(gaps, tare) if gap <= tolerance]
    row['lift_delta_n'] = row['curl_delta_n'] = None
    if len(refs) >= 3:
        row['lift_delta_n'] = (row['left_n'] + row['right_n'] -
                               fmean(r['left_n'] + r['right_n'] for r in refs))
        row['curl_delta_n'] = row['curl_n'] - fmean(r['curl_n'] for r in refs)


def profile(probe, tare, grid, tolerance):
    """Interpolate only on the first forward crossing of each world-z station."""
    idx = 0
    result = []
    for z in grid:
        while probe[idx]['lip_z'] < z:
            idx += 1
        hi, lo = probe[idx], probe[max(0, idx - 1)]
        fraction = (z - lo['lip_z']) / (hi['lip_z'] - lo['lip_z']) if idx else 0.
        point = {k: lo[k] + fraction * (hi[k] - lo[k]) for k in SENSORS + ('tick',)}
        point['elapsed_s'] = (point['tick'] - probe[0]['tick']) / HZ
        point['wheel_gap_mps'] = point['wheel_speed'] - point['speed']
        point['slip'] = slip(point)
        tare_response(point, tare, tolerance)
        result.append(point)
    return result


def average(values):
    valid = [v for v in values if v is not None]
    return fmean(valid) if valid else None


def compare(a, b, tolerance):
    """Right minus left, using only jointly observable points for each quantity."""
    paired = list(zip(a, b))
    gaps = [pose_gap(x, y) for x, y in paired]
    matched = [(x, y) for (x, y), d in zip(paired, gaps) if d <= tolerance and
               x['lift_delta_n'] is not None and y['lift_delta_n'] is not None]
    delta = {}
    for key in METRICS:
        support = matched if key in FORCES else paired
        delta[key] = average(y[key] - x[key] for x, y in support
                             if x[key] is not None and y[key] is not None)
    return dict(force_stations=len(matched), max_stroke_gap_m=max(gaps),
                max_lip_x_gap_m=max(abs(x['lip_x'] - y['lip_x']) for x, y in paired),
                max_lip_y_gap_m=max(abs(x['lip_y'] - y['lip_y']) for x, y in paired),
                slip_stations=sum(x['slip'] is not None and y['slip'] is not None for x, y in paired),
                mean_delta=delta)


def prefix_gaps(a, b):
    """Same-tick discrepancies before the probe, independent of station alignment."""
    pairs = list(zip(a, b))
    return dict(lip_m=max(math.dist([x[k] for k in ('lip_x', 'lip_y', 'lip_z')],
                                    [y[k] for k in ('lip_x', 'lip_y', 'lip_z')]) for x, y in pairs),
                stroke_m=max(pose_gap(x, y) for x, y in pairs),
                speed_mps=max(abs(x['speed'] - y['speed']) for x, y in pairs),
                lift_n=max(abs(x['left_n'] + x['right_n'] - y['left_n'] - y['right_n'])
                           for x, y in pairs),
                curl_n=max(abs(x['curl_n'] - y['curl_n']) for x, y in pairs))


def analyze(paths, tare_start=None, tare_end=TARE_END, stop_tick=None, start_tick=None,
            pose_tol=.002, stations=STATIONS):
    require(stations >= 2 and math.isfinite(pose_tol) and pose_tol > 0, 'Invalid stations or pose tolerance')
    paths = [Path(path) for path in paths]
    require(len(set(p.resolve() for p in paths)) == len(paths), 'Duplicate trial path')
    require(len(paths) >= 2, 'Need at least two materials')
    trials = [read_trial(p) for p in paths]
    first = trials[0][0]['tick']
    if tare_start is None:
        tare_start = TARE_START if tare_end == TARE_END else first
    if start_tick is None:
        start_tick = PROBE_START if tare_end == TARE_END else tare_end + 1
    if stop_tick is None:
        stop_tick = min(rows[-1]['tick'] for rows in trials)
    require(first <= tare_start <= tare_end - 2 and tare_end < start_tick < stop_tick,
            'Need at least 3 unloaded ticks, followed by a nonempty forward window')
    explicit = 'pair_id' in trials[0][0]
    groups, parameters, pair_ids = {}, {}, []
    for index, (path, rows) in enumerate(zip(paths, trials)):
        head = rows[0]
        mat = head['material']
        require(head['tick'] == first and rows[-1]['tick'] >= stop_tick,
                f'{path}: incomplete common tick range')
        require(('pair_id' in head) == explicit, f'{path}: inconsistent pair_id columns')
        require(head.get('initial_height_m') == trials[0][0].get('initial_height_m'),
                f'{path}: inconsistent initial_height_m')
        params = {k: head[k] for k in PARAMS}
        require(parameters.setdefault(mat, params) == params, f'{path}: inconsistent settings for {mat}')
        group = groups.setdefault(mat, {})
        pair = head.get('pair_id', str(len(group) + 1))
        require(pair not in group, f'{path}: duplicate pair_id for {mat}')
        group[pair] = index
        pair_ids.append(pair)
        for x, y in zip(trials[0][:stop_tick - first + 1], rows):
            for k in COMMANDS:
                require(abs(x[k] - y[k]) <= 1e-6, f"{path}: different {k} at tick {y['tick']}")
    require(len(groups) >= 2, 'Need at least two materials')
    ids = next(iter(groups.values())).keys()
    require(all(g.keys() == ids for g in groups.values()), 'Unpaired trials across materials')

    tares = [r[tare_start - first:tare_end - first + 1] for r in trials]
    probes = [r[start_tick - first:stop_tick - first + 1] for r in trials]
    z0 = max(r[0]['lip_z'] for r in probes)
    z1 = min(max(x['lip_z'] for x in r) for r in probes)
    require(z1 > z0, 'No common forward lip travel in analysis window')
    grid = [z0 + (z1 - z0) * i / (stations - 1) for i in range(stations - 1)] + [z1]
    report = dict(hz=HZ, tare_ticks=[tare_start, tare_end], probe_ticks=[start_tick, stop_tick],
                  commands_checked_ticks=[first, stop_tick], pose_tol_m=pose_tol,
                  initial_height_m=trials[0][0].get('initial_height_m'),
                  pairing='pair_id' if explicit else 'order within material',
                  materials=parameters, common_lip_z_m=[z0, z1], stations=stations,
                  interpretation='First forward lip-z crossings. Signed, pose-tared cylinder loads '
                                 '(lift = left + right) are response proxies, not cutting forces. '
                                 'Slip is unavailable at wheel speed <= 0.1 m/s. '
                                 'Deltas are right minus left. Repeats, not stations, are trials.',
                  trials=[], comparisons=[], warnings=[])
    profiles = []
    for path, rows, pair, tare, probe in zip(paths, trials, pair_ids, tares, probes):
        mat = rows[0]['material']
        data = profile(probe, tare, grid, pose_tol)
        profiles.append(data)
        raw = [slip(r) for r in probe]
        matched = sum(r['lift_delta_n'] is not None for r in data)
        if matched < stations:
            report['warnings'].append(f'{path.name}: valid tare at {matched}/{stations} stations')
        report['trials'].append(dict(
            file=path.name, material=mat, pair_id=pair, last_tick=rows[-1]['tick'],
            net_lip_advance_m=probe[-1]['lip_z'] - probe[0]['lip_z'],
            peak_lip_advance_m=max(r['lip_z'] for r in probe) - probe[0]['lip_z'],
            end_speed_mps=probe[-1]['speed'], high_slip_s=sum(v is not None and v > .25 for v in raw)/HZ,
            low_wheel_speed_s=raw.count(None)/HZ, valid_tare_stations=matched,
            max_tare_gap_m=max(r['tare_gap_m'] for r in data),
            station_mean={k: average(r[k] for r in data) for k in METRICS}))
    for left, right in combinations(groups, 2):
        pairs = []
        for pair in ids:
            a, b = groups[left][pair], groups[right][pair]
            stats = compare(profiles[a], profiles[b], pose_tol)
            stats['tare_max_abs_gap'] = prefix_gaps(tares[a], tares[b])
            # Equal-time advance includes stalls beyond the shared z range.
            stats['net_advance_delta_m'] = (report['trials'][b]['net_lip_advance_m'] -
                                            report['trials'][a]['net_lip_advance_m'])
            if stats['force_stations'] < stations:
                report['warnings'].append(
                    f"{left}/{right} pair {pair}: matched loads at {stats['force_stations']}/{stations} stations")
            pairs.append(dict(pair_id=pair, **stats))
        summary = {key: average(p['mean_delta'][key] for p in pairs) for key in METRICS}
        report['comparisons'].append(dict(
            left=left, right=right, pairs=pairs, mean_delta=summary,
            mean_net_advance_delta_m=fmean(p['net_advance_delta_m'] for p in pairs)))
    return report, profiles


def write_profiles(report, profiles, output):
    with output.open('w', newline='', encoding='utf-8') as handle:
        fields = ['material', 'pair_id', 'advance_m', *profiles[0][0]]
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        for trial, data in zip(report['trials'], profiles):
            for point in data:
                writer.writerow(dict(material=trial['material'], pair_id=trial['pair_id'],
                                     advance_m=point['lip_z'] - report['common_lip_z_m'][0], **point))


def plot(report, profiles, paths, output):
    import matplotlib
    matplotlib.use('Agg')
    from matplotlib import pyplot as plt
    from matplotlib.lines import Line2D

    names = list(report['materials'])
    ncol = max(1, min(4, 125 // (max(map(len, names)) + 8)))
    extra = (math.ceil(len(names)/ncol) - 1) * .25
    height = 8.0 + extra
    fig, axes = plt.subplots(2, 2, figsize=(11.6, height))
    fig.subplots_adjust(left=.09, right=.965, bottom=1.15/height,
                        top=6.05/height, hspace=.5, wspace=.24)
    ink = '#193246'
    fig.text(.09, 1-.52/height, 'Wheel loader   /   Matched approach', weight='bold', color=ink, size=18)
    start, stop = report['probe_ticks']
    tare_start, tare_end = report['tare_ticks']
    z0, z1 = report['common_lip_z_m']
    fig.text(.09, 1-.86/height, f'100 Hz    |    Tare {tare_start}–{tare_end}    |    Probe {start}–{stop}'
             f'    |    First forward pass from z = {z0:.3f} to {z1:.3f} m    |    One line per trial', color=ink)
    palette = ['#00756f', '#be5214', '#5362ae', '#972d70'] + list(plt.get_cmap('tab20').colors)
    colors = {m: palette[i % len(palette)] for i, m in enumerate(names)}
    legend = [Line2D([], [], color=colors[m], lw=2.5, label=m) for m in names]
    fig.legend(handles=legend, loc='upper left', bbox_to_anchor=(.08, 1-.97/height),
               ncol=ncol, frameon=False)
    start_s, stop_s = start/HZ, stop/HZ
    for ax, (key, title, factor) in zip(axes.flat, [
            ('lift_delta_n', 'Lift cylinders, combined (kN)', .001),
            ('curl_delta_n', 'Curl cylinder (kN)', .001),
            ('wheel_gap_mps', 'Wheel speed minus ground speed (m/s)', 1.),
            ('slip', 'Forward slip proxy over time (%)', 100.)]):
        ax.set_title(title, loc='left', weight='bold', color=ink, fontsize=11, pad=9)
        timed = key == 'slip'
        ax.set_xlabel('Simulation time (s)' if timed else 'Lip advance on common interval (m)', color=ink)
        ax.grid(color='#e1e8ec', linewidth=.8)
        ax.spines[:].set_visible(False)
        ax.tick_params(colors=ink, length=0, pad=6)
        ax.set_xlim(*((start_s, stop_s) if timed else (0, z1 - z0)))
        visible = False
        for trial, data, path in zip(report['trials'], profiles, paths):
            if timed:
                data = [dict(tick=r['tick'], slip=slip(r)) for r in read_trial(path)
                        if start <= r['tick'] <= stop]
            x = [p['tick']/HZ if timed else p['lip_z']-z0 for p in data]
            values = [p[key] * factor if p[key] is not None else None for p in data]
            visible |= any(v is not None for v in values)
            ax.plot(x, values, color=colors[trial['material']],
                    marker='.', markersize=2, alpha=.8, linewidth=1.5)
        if not visible:
            ax.text(.5, .5, 'No valid samples', transform=ax.transAxes, ha='center', color=ink)
    fig.text(.09, .044, f"Signed cylinder changes relative to unloaded strokes within "
             f"{report['pose_tol_m']*1000:g} mm. Gaps indicate missing support. "
             "Cylinder loads do not measure cutting force.", color=ink, fontsize=9)
    fig.savefig(output, dpi=150)
    plt.close(fig)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('paths', type=Path, nargs='+')
    parser.add_argument('--tare-start', type=int, help='first unloaded tick (700, or first CSV tick for a custom tare end)')
    parser.add_argument('--tare-end', type=int, default=TARE_END, help='last unloaded tick (default: %(default)d)')
    parser.add_argument('--start-tick', type=int, help='first probe tick (850, or tare-end + 1 for a custom tare end)')
    parser.add_argument('--stop-tick', type=int, help='last probe tick (default: shortest trace end)')
    parser.add_argument('--pose-tol', type=float, default=.002, help='stroke matching tolerance in m')
    parser.add_argument('--stations', type=int, default=STATIONS,
                        help='number of shared depth stations (default: %(default)d)')
    parser.add_argument('--output', type=Path, help='JSON path (default: stdout)')
    parser.add_argument('--profiles', type=Path, help='CSV of station-aligned responses')
    parser.add_argument('--plot', type=Path, help='optional plot, requires matplotlib')
    args = parser.parse_args(argv)
    try:
        outputs = [p.resolve() for p in (args.output, args.plot, args.profiles) if p]
        require(len(outputs) == len(set(outputs)) and not set(outputs).intersection(
            p.resolve() for p in args.paths), 'Output paths must be distinct from each other and the inputs')
        report, profiles = analyze(args.paths, args.tare_start, args.tare_end, args.stop_tick,
                                   args.start_tick, args.pose_tol, args.stations)
    except ValueError as error:
        parser.error(str(error))
    if args.plot:
        plot(report, profiles, args.paths, args.plot)
    if args.profiles:
        write_profiles(report, profiles, args.profiles)
    text = json.dumps(report, ensure_ascii=False, allow_nan=False, indent=2)
    if args.output:
        args.output.write_text(text + '\n', encoding='utf-8')
    else:
        print(text)


if __name__ == '__main__':
    main()
