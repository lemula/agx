"""Compare 100 Hz tyre and cylinder diagnostics. Use check_dispatch.py for acceptance."""
import argparse
from itertools import groupby
import json
from pathlib import Path

from check_dispatch import read_trace
from check_haul import require

HZ = 100
LIMITS = {'left_n': 105000., 'right_n': 105000., 'curl_n': 109000.}
PHASES = ('Probe', 'Cut', 'Fill', 'Breakout')
SLIP = .25
WINDOW = 41
MIN_ADVANCE = .025


def durations(flags):
    """Count samples, never span a gap or merge separate peaks."""
    lengths = [sum(values) for active, values in groupby(flags) if active]
    return dict(total_s=sum(lengths)/HZ, longest_s=max(lengths, default=0)/HZ)


def raw_slip(r):
    # The audit CSV uses four-wheel mean rim speed and AGX rear-axle speed.
    return max(0., min(1., 1.-r['speed']/r['wheel_speed'])) if r['wheel_speed'] > .10 else 0.


def slow_advance(rows):
    """Measure consecutive low-progress windows while the cut is active.

    The stage in a row is the resulting command. Count progress starting one
    tick after Cut, including the transition to Breakout or Fault. Use the
    measured axle speed to avoid crediting curl motion as vehicle progress.
    """
    speeds = [r['speed'] for prev, r in zip(rows, rows[1:]) if prev['stage'] in ('Cut','Fill')]
    intervals = [sum(speeds[i:i+WINDOW])/HZ for i in range(0, len(speeds)-WINDOW+1, WINDOW)]
    low = durations(x < MIN_ADVANCE for x in intervals)
    return dict(windows=len(intervals), min_advance_m=round(min(intervals), 5) if intervals else None,
                total_s=round(low['total_s']*WINDOW, 2), longest_s=round(low['longest_s']*WINDOW, 2))


def metrics(rows):
    # A Fault command clears the controller's estimate. The sensor readings
    # in that row still belong to the bite and may have caused the interlock.
    filtered = [r['slip'] for r in rows if r['stage'] != 'Fault']
    raw = [raw_slip(r) for r in rows]
    require(all(0 <= s <= 1. for s in filtered), 'Invalid filtered slip')
    loads = {}
    for name, limit in LIMITS.items():
        series = [abs(r[name]) for r in rows]
        loads[name] = dict(peak_n=max(series), **durations(v > limit for v in series))
    overload = durations(any(abs(r[k]) > v for k, v in LIMITS.items()) for r in rows)
    return dict(cycle=int(rows[0]['cycle']), source=rows[0]['source'],
                first_tick=int(rows[0]['tick']), last_tick=int(rows[-1]['tick']),
                end_stage=rows[-1]['stage'],
                filtered_slip=dict(peak=max(filtered), **durations(s > SLIP for s in filtered)),
                raw_slip=dict(peak=round(max(raw), 5), **durations(s > SLIP for s in raw)),
                low_progress=slow_advance(rows), cylinders=loads, any_overload=overload)


def analyze(rows):
    """Report observations even on failed or interrupted cycles, without passing them."""
    required = set(LIMITS) | {'wheel_speed','speed','slip','cycle','requested','delivered','source'}
    require(required.issubset(rows[0]), 'Missing 100 Hz traction telemetry')
    bites = {}
    for number, group in groupby(rows, key=lambda r: r['cycle']):
        cycle = list(group)
        first = next((i for i,r in enumerate(cycle) if r['stage'] in PHASES), None)
        if first is None:
            continue
        end = first
        while end < len(cycle) and cycle[end]['stage'] in PHASES:
            end += 1
        phases = [s for s,_ in groupby(r['stage'] for r in cycle[first:end])]
        require(phases == list(PHASES[:len(phases)]) and
                not any(r['stage'] in PHASES for r in cycle[end:]), 'Discontinuous bite')
        if end < len(cycle):
            next_row = cycle[end]
            require(next_row['tick'] == cycle[end-1]['tick'] + 1, 'Missing final traction sample')
            if next_row['stage'] == 'Fault':
                end += 1
            else:
                require(phases[-1] == 'Breakout' and next_row['stage'] == 'Reverse',
                        'Missing phase before exit')
        bite = cycle[first:end]
        require(all(b['tick']-a['tick'] == 1 for a,b in zip(bite,bite[1:])),
                'Missing 100 Hz traction samples')
        require(number not in bites and int(number) == number and number > 0 and
                all(r['source'] == bite[0]['source'] for r in bite), 'Invalid cycle or source')
        bites[int(number)] = bite
    last = rows[-1]
    result = dict(final_stage=last['stage'], requested=int(last['requested']),
                  delivered=int(last['delivered']), cycles=[metrics(b) for b in bites.values()])
    if bites:
        cycles = result['cycles']
        result['maxima'] = dict(
            filtered_slip=max(c['filtered_slip']['peak'] for c in cycles),
            raw_slip=max(c['raw_slip']['peak'] for c in cycles),
            high_slip_s=max(c['filtered_slip']['longest_s'] for c in cycles),
            low_progress_s=max(c['low_progress']['longest_s'] for c in cycles),
            overload_s=max(c['any_overload']['longest_s'] for c in cycles),
            cylinders_n={k:max(c['cylinders'][k]['peak_n'] for c in cycles) for k in LIMITS})
    return result, bites


def plot(runs, output):
    import matplotlib
    matplotlib.use('Agg')
    from matplotlib import pyplot as plt
    from matplotlib.lines import Line2D

    ink, grey = '#142d42', '#496276'
    plt.rcParams.update({'font.family': ['Noto Sans CJK JP', 'DejaVu Sans'],
                         'text.color': ink, 'axes.labelcolor': grey, 'axes.unicode_minus': False})
    cycles = sorted({n for _, _, _, data in runs for n in data})
    require(cycles, 'No digging samples to plot')
    common = set.intersection(*(set(data) for _, _, _, data in runs))
    focus = max(common or cycles)
    nrows = sum(len(r['cycles']) for _,_,r,_ in runs)
    height = 6.1+.32*nrows
    fig = plt.figure(figsize=(13.8, height), facecolor='white')
    def label(x, y, value, color=ink, size=10, weight='normal'):
        fig.text(x, 1.-y/height, value, va='center', color=color, fontsize=size, weight=weight)
    label(.05,.38,'山推装载机    /    入铲滑移与电缸载荷', size=18, weight='bold')
    names = {'Fault':'故障停机','Complete':'计划结束','Full':'满仓返场'}
    for i,(name,color,report,_) in enumerate(runs):
        stage = names.get(report['final_stage'], '记录中断')
        label(.57+.205*i,.40,f"{name}    {stage}    {report['delivered']}/{report['requested']} 斗",
              color,11,'bold')
    columns = [.05,.13,.214,.314,.411,.504,.596,.685,.774,.863]
    headers = ('工况','斗次','滤波峰值','原始峰值','高滑移 (s)','低进尺 (s)','左升 (kN)','右升 (kN)','转斗 (kN)','任一缸超限 (s)')
    for x,title in zip(columns, headers):
        label(x, .96, title, grey, 10, 'bold')
    y = 1.31
    for n in cycles:
        for name,color,report,data in runs:
            if n not in data:
                continue
            c = next(r for r in report['cycles'] if r['cycle']==n)
            row = [name, f"{c['source']}    {n}", f"{c['filtered_slip']['peak']:.2%}", f"{c['raw_slip']['peak']:.2%}",
                   f"{c['filtered_slip']['longest_s']:.2f}", f"{c['low_progress']['longest_s']:.2f}",
                   *(f"{c['cylinders'][k]['peak_n']/1000:.1f}" for k in LIMITS),
                   f"{c['any_overload']['longest_s']:.2f}"]
            for x,value in zip(columns, row):
                label(x, y, value, color, 10)
            y += .32
    label(.05, y+.23,'滑移分别取控制器滤波峰值和四轮均速推算的原始峰值。时长取单斗最长连续区间。低进尺指每 0.41 s 后轴前进不足 2.5 cm。', grey, 10)
    label(.05, y+.77, f'第 {focus} 斗    /    自探料开始计时', size=12, weight='bold')
    axes = [fig.add_axes([.079+i*.316, 1.03/height,.265,2.55/height]) for i in range(3)]
    for ax, title in zip(axes, ['滤波滑移率 (%)', '后轴实测速度 (m/s)', '最大轴向力 / 各缸限值 (%)']):
        ax.set_facecolor('#f1f5f8')
        ax.set_axisbelow(True)
        ax.grid(color='white', linewidth=1.3)
        ax.spines[:].set_visible(False)
        ax.tick_params(colors=grey, length=0, labelsize=9, pad=5)
        ax.set(xlabel='时间 (s)', ylabel=title)
    for name,color,_,data in runs:
        if focus not in data:
            continue
        rows = data[focus]
        time = [(r['tick']-rows[0]['tick'])/HZ for r in rows]
        values = [[100*r['slip'] if r['stage']!='Fault' else None for r in rows],
                  [r['speed'] for r in rows],
                  [100*max(abs(r[k])/limit for k,limit in LIMITS.items()) for r in rows]]
        for ax, series in zip(axes, values):
            ax.plot(time,series, color=color,lw=1.5, alpha=.9, label=name)
    for ax, level in zip(axes, [100*SLIP,0,100]):
        ax.axhline(level, color=grey, linestyle='--', linewidth=1.)
    handles = [Line2D([],[],color=c,lw=2.,label=n) for n,c,_,d in runs if focus in d]
    fig.legend(handles=handles, loc='center right', bbox_to_anchor=(.95, 1.-(y+.77)/height),
               ncol=len(handles), frameon=False)
    label(.05,height-.27,'采样 100 Hz    ·    高滑移按滤波值 > 25%    ·    举升缸 > 105 kN 或转斗缸 > 109 kN 计一次超限采样。短峰值与持续过载分别统计。',grey,10)
    fig.savefig(output, dpi=140)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('trace', type=Path)
    parser.add_argument('--baseline', type=Path)
    parser.add_argument('--output', type=Path)
    parser.add_argument('--plot', type=Path)
    args = parser.parse_args()
    current, data = analyze(read_trace(args.trace))
    result = dict(hz=HZ, thresholds_n=LIMITS, high_slip_ratio=SLIP,
                  progress_interval_s=WINDOW/HZ, min_advance_m=MIN_ADVANCE, run=current)
    runs = []
    if args.baseline:
        old, old_data = analyze(read_trace(args.baseline))
        result['baseline'] = old
        runs.append(('基线', '#b45818', old, old_data))
    runs.append(('当前', '#007a74', current, data))
    if args.plot:
        plot(runs, args.plot)
    output = json.dumps(result, indent=2, allow_nan=False)
    if args.output:
        args.output.write_text(output+'\n', encoding='utf-8')
    else:
        print(output)


if __name__ == '__main__':
    main()
