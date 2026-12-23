"""Generate a sensor validation sheet for an audited Unity indoor mission."""
import argparse
from pathlib import Path

import numpy as np

from check_indoor import audit
from plot_haul import (BLUE, GRID, INK, MUTED, OCHRE, TEAL, MaxNLocator, font_manager,
                       frame, groups, load, mpl, patches, plt)


def track(ax, d):
    frame(ax)
    ax.set(xlim=(-7.2, 17.2), ylim=(-15.4, 7.), ylabel='Z  (m)', xlabel='X  (m)')
    ax.set_aspect('equal')
    ax.set_xticks([-5, 0, 5, 10, 15])
    ax.set_yticks([-15, -10, -5, 0, 5])
    for x in (-6, 6):
        ax.plot([x, x], [0, 7], lw=3.2, color='#8198a5')
    ax.add_patch(patches.Rectangle((-4.6, 2.2), 9.2, 4.8, fc='#fbedd3', ec='#d8b174'))
    ax.text(0, 5.4, 'S02   干砂舱', color='#885626', ha='center', weight='bold')
    ax.add_patch(patches.Rectangle((12.8, -10.), 3.4, 4.4, fc='#d4eeea', ec=TEAL, lw=1.5))
    ax.text(14.5, -7.8, 'H03', ha='center', va='center', color=TEAL, weight='bold')
    ax.plot(d['x'], d['y'], lw=3.6, color=BLUE, label='后轴真值')
    ax.plot(d['est_x'], d['est_y'], lw=1.4, ls=(0, (3, 2)), color='#a5e3ff', label='融合定位')
    for phase, label, color in [('Approach', '识别 S02', OCHRE), ('Raise', '识别 H03', TEAL)]:
        first = [sl.start for sl in groups(d['stage'] == phase)]
        ax.scatter(d['est_x'][first], d['est_y'][first], marker='o', ec='white', lw=1.,
                   fc=color, s=60, zorder=5, label=label)
    ax.legend(loc='upper right', fontsize=9, frameon=True, facecolor='white',
              edgecolor='white', framealpha=1., borderpad=.7, labelspacing=.8)


def timeseries(axes, d, result):
    t = d['t']
    mass, pose, control = axes
    for ax in axes:
        frame(ax)
        ax.set_xlim(0., t[-1])
        ax.xaxis.set_major_locator(MaxNLocator(8))
        ax.yaxis.set_major_locator(MaxNLocator(4))
        ax.tick_params(labelbottom=ax is control)
        for sl in groups(d['stage'] == 'Tip'):
            ax.axvspan(t[sl.start], t[sl.stop-1], color='#f8e8cc', alpha=.72)
    mass.plot(t, d['scale_kg'], color=TEAL, lw=1.8, label='H03 净载荷')
    mass.fill_between(t, 0., d['scale_kg'], color=TEAL, alpha=.08)
    mass.plot(t, d['bucket_kg'], color=OCHRE, lw=1.5, label='AGX 斗腔')
    mass.set_ylim(-.04*d['scale_kg'].max(), 1.27*d['scale_kg'].max())
    mass.set_ylabel('质量  (kg)')
    for cycle in result['cycles']:
        i = np.flatnonzero(d['delivered'] == cycle['cycle'])[0]
        mass.scatter(t[i], d['scale_kg'][i], s=28, color=TEAL, clip_on=False, zorder=5)
        mass.annotate(f"+{cycle['scale_gain_kg']:.0f}", (t[i], d['scale_kg'][i]),
                      xytext=(-4, 17), textcoords='offset points', ha='right',
                      fontsize=10, color=TEAL, weight='bold')
    pose.plot(t, 100*np.hypot(d['est_x']-d['x'], d['est_y']-d['y']),
              lw=1., color=BLUE, label='后轴平面误差')
    pose.plot(t, 100*d['match_m'], color=OCHRE, lw=1., label='墙面配准残差')
    pose.set_ylim(bottom=0)
    pose.set_ylabel('距离  (cm)')
    lateral = (d['y']-d['ref_y'])*np.cos(d['yaw']) - (d['x']-d['ref_x'])*np.sin(d['yaw'])
    control.axhline(0., lw=1., color='#a6bac3')
    for j, sl in enumerate(groups(d['travel'])):
        control.plot(t[sl], 100*lateral[sl], color=BLUE, lw=1.8, label='真值复核' if not j else None)
        control.plot(t[sl], 100*d['error_m'][sl], color=TEAL, lw=1.1, ls='--',
                     label='控制器估计' if not j else None)
    control.set(xlabel='仿真时间  (s)', ylabel='横向误差  (cm)')
    for ax, label in zip(axes, ('入料称重', '激光定位', 'LPV-MPC 运输段跟踪')):
        ax.set_title(label, loc='left', pad=10, fontsize=12, weight='bold')
        ax.legend(loc='lower right', bbox_to_anchor=(1.015, 1.015), frameon=False,
                  fontsize=9, ncol=2, columnspacing=1.4)


def report(source, output):
    result = audit(source)
    d = load(source)
    fonts = {f.name for f in font_manager.fontManager.ttflist}
    face = next((f for f in ('Noto Sans CJK SC', 'Noto Sans CJK JP', 'WenQuanYi Micro Hei',
                             'Microsoft YaHei', 'PingFang SC', 'SimHei') if f in fonts), None)
    if not face:
        raise RuntimeError('Install a CJK font, e.g. fonts-noto-cjk')
    mpl.rcParams.update({'font.family': face, 'text.color': INK, 'axes.labelcolor': MUTED,
                         'axes.titlecolor': INK, 'axes.unicode_minus': False, 'axes.labelpad': 7})
    fig = plt.figure(figsize=(15, 9.7), facecolor='white')
    fig.text(.046, .929, '室内三斗铲运  /  传感器闭环', fontsize=21, weight='bold')
    fig.text(.046, .888, '山推电缸装载机      S02 干砂舱  →  H03 料斗      Unity + AGX   ·   ROS 2',
             fontsize=10, color=MUTED)
    for x, key, value in [
        (.487, '三斗称重净增', f"{sum(c['scale_gain_kg'] for c in result['cycles']):,.1f} kg"),
        (.629, '定位 RMSE', f"{100*result['localization']['position_rmse_m']:.2f} cm"),
        (.75, '跟踪 RMSE', f"{100*result['truth_lateral_rmse_m']:.2f} cm"),
        (.872, '仿真时间', f"{result['duration_s']:.1f} s")]:
        fig.text(x, .937, key, color=MUTED, fontsize=10)
        fig.text(x, .892, value, color=TEAL, fontsize=16, weight='bold')
    for y in (.853, .073):
        fig.add_artist(plt.Line2D([.046, .97], [y, y], color=GRID, lw=1.))
    fig.text(.046, .806, '工位与后轴轨迹', fontsize=12, weight='bold')
    track(fig.add_axes([.082, .343, .322, .442]), d)
    axes = [fig.add_axes([.492, y, .474, .167]) for y in (.616, .383, .15)]
    timeseries(axes, d, result)
    for i, row in enumerate([None]+result['cycles']):
        cells = ('斗次', '坡脚距离', '料斗前沿', '剩余净高', '入料率') if row is None else (
            f"{row['cycle']}", f"{row['toe_m']:.2f} m", f"{row['face_m']:.2f} m",
            f"{row['free_height_m']:.2f} m", f"{row['receipt_percent']:.2f}%")
        y = .229 - .036*i
        for x, cell in zip((.073, .145, .223, .302, .38), cells):
            fig.text(x, y, cell, ha='center', color=MUTED if not i else INK,
                     fontsize=9 if not i else 10, weight='bold' if not i else 'normal')
        fig.add_artist(plt.Line2D([.046, .414], [y-.011]*2, color=GRID, lw=.65))
    fig.text(.046, .031, '浅黄色区间为卸料阶段。坡脚距离以斗刃为起点，料斗前沿距离以后轴为起点。'
             '跟踪复核使用仿真真值沿车身横向投影。', fontsize=9.5, color=MUTED)
    margin = result['min_clearance_m']
    note = '通道内未检测到障碍' if margin is None else f'最小制动余量   {margin:.2f} m'
    fig.text(.97, .031, note, ha='right', fontsize=9.5, weight='bold', color=TEAL)
    output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output, dpi=160, format='png')
    plt.close(fig)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('csv', type=Path)
    parser.add_argument('png', type=Path)
    args = parser.parse_args()
    report(args.csv, args.png)
