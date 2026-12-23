"""Compare successful H03 arrivals against the recorded pre-lift slide and abort."""
import argparse
from pathlib import Path

import numpy as np

from check_haul import audit
from plot_haul import (BLUE, GRID, INK, MUTED, OCHRE, TEAL, MaxNLocator,
                       font_manager, frame, load, mpl, plt)


GUARD = Path(__file__).resolve().parents[1]/'Reports'/'avoidance_guard.csv'
RED = '#b73736'
COLORS = (BLUE, TEAL, OCHRE)


def arrival(d, cycle, end='Tip'):
    """Align the traces to the first Raise frame, preserving their own time scales."""
    def first(stage):
        rows = np.flatnonzero((d['cycle'] == cycle) & (d['stage'] == stage))
        if not len(rows):
            raise ValueError(f'Missing {stage} in cycle {cycle}')
        return rows[0]

    lift, approach, last = map(first, ('Raise', 'Dock', end))
    t = d['t']-d['t'][lift]
    p = slice(np.searchsorted(t, -1.), last+1)
    return dict(t=t[p], dock=t[approach], yaw=np.abs(np.degrees(d['yaw'][p])),
                offset=100*np.abs(d['y'][p]+7.8), speed=d['speed'][p],
                estimate=d['est_speed'][p], lift=lift-p.start, cycle=cycle)


def errors(ax, runs, fault, field, title, units):
    frame(ax)
    ax.set_title(title, loc='left', weight='bold', fontsize=12, pad=13)
    dock = np.median([r['dock'] for r in runs])
    ax.axvspan(0, dock, color='#eaf2f6')
    ax.text(dock/2, .92, '举升', transform=ax.get_xaxis_transform(), color=MUTED, ha='center')
    for r in runs:
        color = COLORS[r['cycle']-1]
        ax.plot(r['t'], r[field], lw=1.4, color=color, alpha=.85)
        ax.scatter(r['t'][-1], r[field][-1], color=color, s=28, ec='white', lw=.6, zorder=4)
    ax.plot(fault['t'], fault[field], lw=2., color=RED)
    t, peak = fault['t'][-1], fault[field][-1]
    ax.scatter(t, peak, s=35, color=RED, zorder=5)
    ax.annotate(f'保护停车   {peak:.2f}{units}', (t, peak), xytext=(9, 3),
                textcoords='offset points', fontsize=10, weight='bold', color=RED)
    if field == 'yaw':
        ax.axhline(np.degrees(.09), color=RED, lw=.8, ls='--')
        ax.text(-.75, np.degrees(.09)+.17, '靠斗保护值   0.09 rad', fontsize=9, color=RED)
    ax.set_ylim(bottom=0., top=max(peak, *(max(r[field]) for r in runs))*1.21)
    ax.set_xlim(-1., max(r['t'][-1] for r in runs)+.25)
    ax.yaxis.set_major_locator(MaxNLocator(5))
    ax.set_ylabel(units)


def stop(ax, fault, run):
    frame(ax)
    ax.axvspan(-.25, 0., color='#eaf2f6')
    ax.axvline(0., color=MUTED, lw=.8)
    ax.axhline(0., color=MUTED, lw=.8)
    for r, color, name in [(fault, RED, '历史'), (run, BLUE, '复测')]:
        ax.plot(r['t'], r['speed'], color=color, lw=2., label=name+'实测')
        ax.plot(r['t'], r['estimate'], color=color, lw=1.6, ls=(0, (3,2)), label=name+'估速')
        ax.scatter(0., r['speed'][r['lift']], color=color, s=38, ec='white', zorder=5)
    ax.set_title('切入举升时的后轴纵向速度   /   首次复测第一斗', loc='left',
                 weight='bold', fontsize=12, pad=13)
    ax.set(xlim=(-.4, .4), xlabel='相对举升开始时间  (s)', ylabel='m/s')
    values = np.concatenate([r[k][np.abs(r['t']) <= .41]
                             for r in (fault, run) for k in ('speed', 'estimate')])
    ax.set_ylim(min(values)-.045, max(values)+.03)
    ax.legend(ncol=2, loc='upper right', fontsize=9, frameon=False)
    k = fault['lift']
    ax.annotate(f"实测 {fault['speed'][k]:.3f}  /  估速 {fault['estimate'][k]:.3f}",
                (0., fault['speed'][k]), xytext=(-12, -8), ha='right',
                textcoords='offset points', color=RED, fontsize=9, weight='bold')


def table(ax, runs):
    ax.set_axis_off()
    ax.set_title('逐斗核对   /   复测序号按输入文件顺序排列', loc='left',
                 weight='bold', fontsize=12, pad=13)
    x = (.05, .14, .305, .512, .715, .914)
    rows = [('复测', '斗次', '举升车速', '靠斗峰值', '卸料航向', '卸料横差'),
            ('', '', 'mm/s', '°', '°', 'cm')]
    for i, r in enumerate(runs):
        peak = max(r['yaw'][r['t'] >= r['dock']])
        rows.append((str(i//3+1), str(r['cycle']), f"{1000*r['speed'][r['lift']]:.1f}",
                     f"{peak:.3f}", f"{r['yaw'][-1]:.3f}", f"{r['offset'][-1]:.2f}"))
    step = 1./len(rows)
    for i, row in enumerate(rows):
        y = 1.-step*(i+.5)
        for j, (u, txt) in enumerate(zip(x, row)):
            color = MUTED if i < 2 else COLORS[(i-2)%3] if j == 1 else INK
            ax.text(u, y, txt, transform=ax.transAxes, ha='center', va='center',
                    color=color, fontsize=9 if i == 1 else 10, weight='bold' if not i or j == 1 else 'normal')
        if i % 3 == 1:
            ax.axhline(y-step/2, color=GRID, lw=.8)
    ax.set_ylim(0., 1.)


def report(paths, output):
    fault = arrival(load(GUARD), 1, 'Fault')
    runs = []
    for path in paths:
        audit(path)
        d = load(path)
        runs.extend(arrival(d, n) for n in (1, 2, 3))
    names = {f.name for f in font_manager.fontManager.ttflist}
    face = next((f for f in ('Noto Sans CJK SC', 'Noto Sans CJK JP', 'WenQuanYi Micro Hei',
                              'Microsoft YaHei', 'PingFang SC', 'SimHei') if f in names), None)
    if not face:
        raise RuntimeError('Install a CJK font, e.g. fonts-noto-cjk')
    mpl.rcParams.update({'font.family': face, 'text.color': INK, 'axes.labelcolor': MUTED,
                         'axes.titlecolor': INK, 'axes.unicode_minus': False, 'axes.labelpad': 7})
    height = 10.30+max(0., len(paths)-3)*.84
    fig = plt.figure(figsize=(14., height), facecolor='white')
    fig.text(.047, 1.-.65/height, '山推电缸装载机   /   H03 靠斗稳定性', fontsize=20, weight='bold')
    fig.text(.047, 1.-1.04/height, 'Unity + AGX    ·    ROS 2    ·    LPV-MPC', fontsize=11, color=MUTED)
    for u, label, value in [
        (.52, '完整复测', f'{len(paths)} 次  /  {len(runs)} 斗'),
        (.685, '卸料最大航向误差', f"{max(r['yaw'][-1] for r in runs):.3f}°"),
        (.846, '卸料最大横差', f"{max(r['offset'][-1] for r in runs):.2f} cm")]:
        fig.text(u, 1.-.63/height, label, color=MUTED, fontsize=10)
        fig.text(u, 1.-1.05/height, value, color=TEAL, fontsize=15, weight='bold')
    for y in (.83, height-1.34):
        fig.add_artist(plt.Line2D([.047, .965], [y/height]*2, color=GRID, lw=1.))
    lower = (height-7.38)/height
    heading = fig.add_axes([.089, 1.-4.74/height, .415, 2.65/height])
    side = fig.add_axes([.089, 1.59/height, .415, lower])
    errors(heading, runs, fault, 'yaw', '后轴航向绝对误差', '°')
    errors(side, runs, fault, 'offset', '后轴横向绝对误差', 'cm')
    side.set_xlabel('相对举升开始时间  (s)')
    labels = ('历史故障', '第一斗', '第二斗', '第三斗')
    heading.legend([plt.Line2D([], [], lw=2., color=c) for c in (RED, *COLORS)], labels,
                   bbox_to_anchor=(1.02, 1.025), loc='lower right', ncol=4,
                   frameon=False, columnspacing=.95, handlelength=1.6, fontsize=9)
    stop(fig.add_axes([.598, 1.-4.74/height, .36, 2.65/height]), fault, runs[0])
    table(fig.add_axes([.562, 1.37/height, .4, lower+.22/height]), runs)
    fig.text(.047, .39/height, '左图以举升开始为 0 秒，底色表示典型举升时段，圆点表示保护停车或开始卸料。'
             '右上底色标出举升前 250 ms。表中靠斗峰值取开始靠斗至卸料时的最大航向绝对误差。', color=MUTED, fontsize=9.4)
    output.parent.mkdir(exist_ok=True, parents=True)
    fig.savefig(output, dpi=145)
    plt.close(fig)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('csv', type=Path, nargs='+')
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    report(args.csv, args.output)
