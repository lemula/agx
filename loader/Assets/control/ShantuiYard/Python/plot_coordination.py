"""Compare the first loaded pass of two YardDriver logs, using measured motion."""
import argparse
from pathlib import Path

from check_coordination import REPORTS, WINDOWS, segment as measured_segment
from plot_haul import (BLUE, GRID, INK, MUTED, OCHRE, TEAL, MaxNLocator,
                       font_manager, frame, groups, load, mpl, patches, plt)


BASELINE = REPORTS/'docking_run1.csv'
LABELS = {'extract': ('离开砂堆', '倒车举升'), 'approach': ('靠近料斗', '前进举升'),
          'withdraw': ('卸料后退离', '倒车下降')}
BASE_COLOR, SHADE = '#748696', '#d7f2e9'


def segment(data, *args):
    metrics, mask, t, speed, lift = measured_segment(data, 1, *args)
    spans = [(t[g.start], t[g.stop]) for g in groups(mask)]
    return dict(t=t, speed=speed, stroke=lift*1000, duration=t[-1],
                spans=spans, overlap=metrics['simultaneous_s'])


def panel(ax, old, new, key, color, label):
    frame(ax)
    for a, b in new['spans']:
        ax.axvspan(a, b, color=SHADE, lw=0, zorder=0)
        ax.axvspan(a, b, ymin=.976, color=TEAL, lw=0, zorder=3)
    if key == 'speed':
        ax.axhline(0., color='#aabac3', lw=.8)
    ax.plot(old['t'], old[key], color=BASE_COLOR, lw=1.9, ls=(0, (4, 2)))
    ax.plot(new['t'], new[key], color=color, lw=2.1)
    ax.scatter(new['duration'], new[key][-1], s=34, color=color, zorder=4,
               edgecolor='white', linewidth=.8)
    ax.set_xlim(0., 1.025*max(old['duration'], new['duration']))
    ax.margins(y=.13)
    ax.yaxis.set_major_locator(MaxNLocator(5))
    ax.xaxis.set_major_locator(MaxNLocator(9, integer=True))
    ax.set_ylabel(label, color=color, fontsize=10, weight='bold')


def plot(source, output, baseline=BASELINE):
    old, new = load(baseline), load(source)
    rows = [(*LABELS[key], segment(old, *args), segment(new, *args))
            for key, *args, _ in WINDOWS]
    names = {f.name for f in font_manager.fontManager.ttflist}
    face = next((f for f in ('Noto Sans CJK SC', 'Noto Sans CJK JP', 'WenQuanYi Micro Hei',
                              'Microsoft YaHei', 'PingFang SC', 'SimHei') if f in names), None)
    if not face:
        raise RuntimeError('Install a CJK font, e.g. fonts-noto-cjk')
    mpl.rcParams.update({'font.family': face, 'text.color': INK, 'axes.labelcolor': MUTED,
                         'axes.unicode_minus': False, 'axes.labelpad': 7})
    fig = plt.figure(figsize=(14, 11), facecolor='white')
    fig.text(.048, .945, '山推电缸装载机   /   行驶与举升协同', fontsize=21, weight='bold')
    fig.text(.048, .908, '第一斗实测    ·    S02 干砂舱至 H03 固定料斗    ·    Unity + AGX', color=MUTED, fontsize=11)
    for x, title, duration, color in (
            (.571, '原版三段用时', sum(a['duration'] for _, _, a, _ in rows), BASE_COLOR),
            (.706, '新版三段用时', sum(b['duration'] for _, _, _, b in rows), INK),
            (.838, '新版同动时间', sum(b['overlap'] for _, _, _, b in rows), TEAL)):
        fig.text(x, .952, title, color=MUTED, fontsize=10)
        fig.text(x, .911, f'{duration:.2f} s', color=color, weight='bold', fontsize=17)
    fig.legend(handles=[
        plt.Line2D([], [], color=BASE_COLOR, lw=2., ls='--', label='原版实测'),
        plt.Line2D([], [], color=BLUE, lw=2., label='新版后轴车速'),
        plt.Line2D([], [], color=OCHRE, lw=2., label='新版举升缸行程'),
        patches.Patch(fc=SHADE, ec=TEAL, lw=.7, label='新版同动区间')],
        ncol=4, loc='center left', bbox_to_anchor=(.04, .872), frameon=False, fontsize=10)
    fig.text(.948, .865, '正车速为前进，负车速为后退', ha='right', fontsize=10, color=MUTED)
    for i, (name, action, before, after) in enumerate(rows):
        top = .845-i*.25
        fig.add_artist(plt.Line2D([.047, .95], [top, top], color=GRID, lw=1.))
        fig.text(.048, top-.036, f'0{i+1}', fontsize=13, weight='bold', color=TEAL)
        fig.text(.083, top-.036, f'{name}   /   {action}', fontsize=13, weight='bold')
        fig.text(.74, top-.036, f"原版  {before['duration']:.2f} s       新版  {after['duration']:.2f} s",
                 color=MUTED, fontsize=11, ha='right')
        fig.text(.947, top-.036, f"新版同动   {after['overlap']:.2f} s", ha='right',
                 fontsize=12, weight='bold', color=TEAL)
        for x, key, color, label in ((.094, 'speed', BLUE, '后轴车速  (m/s)'),
                                     (.563, 'stroke', OCHRE, '举升缸行程  (mm)')):
            ax = fig.add_axes([x, top-.204, .383, .146])
            panel(ax, before, after, key, color, label)
            if i == len(rows)-1:
                ax.set_xlabel('相对本段开始时间  (s)', fontsize=10)
    fig.add_artist(plt.Line2D([.047, .95], [.073, .073], color=GRID, lw=1.))
    fig.text(.048, .044, '各段独立对齐至开始时刻。统计区间分别为脱离砂堆至称重、举升至翻斗、回卷至卸后复核。三段用时合计不含运输等其他阶段。',
             color=MUTED, fontsize=9.5)
    fig.text(.048, .02, '同动区间要求行驶与升降方向均符合该段动作，相邻帧平均车速绝对值大于 0.08 m/s，举升缸行程变化速率绝对值大于 0.01 m/s。',
             color=MUTED, fontsize=9.5)
    output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output, dpi=145)
    plt.close(fig)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('csv', type=Path)
    parser.add_argument('--baseline', type=Path, default=BASELINE)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    plot(args.csv, args.output, args.baseline)
