"""Plot a loaded pass and the audited three-load totals."""
import argparse
from pathlib import Path

import numpy as np

from check_avoidance import PALLET, REJOIN, bodies, corners, evaluate
from plot_haul import (BLUE, GRID, INK, MUTED, OCHRE, TEAL, MaxNLocator,
                       font_manager, frame, mpl, patches, plt)


def marker(ax, positions, k, label, color, dy=13):
    p = positions[k]
    ax.scatter(*p, s=45, color=color, edgecolor='white', zorder=6)
    ax.annotate(label, p, xytext=(0, dy), textcoords='offset points', ha='center',
                fontsize=9, weight='bold', color=color,
                bbox=dict(facecolor='white', edgecolor='none', pad=1., alpha=.9))


def route(ax, data):
    frame(ax)
    ax.set_aspect('equal')
    p = data['poses'][:, :2]
    i = data['closest']
    pallet = data['pallet'][data['visible']]
    ax.set(xlim=(min(-7., pallet[:, 0].min()-1.), 9.), ylim=(-17.8, -3.),
           xlabel='X  (m)', ylabel='Z  (m)')
    for center, axes, half in bodies(data['poses'][i:i+1]):
        ax.add_patch(patches.Polygon(corners(center, axes, half)[0],
                                     fc='#d9e8f3', ec='#81a5c0', lw=1., zorder=1))
    ax.plot(*data['path'].T, color=MUTED, lw=1.8, ls='--', label='原路径')
    ax.plot(*p.T, color=BLUE, lw=2.8, label='绕行实测')
    ax.plot(*pallet.T, color=OCHRE, lw=2., label='托盘真值')
    ax.annotate('', xy=pallet[-1], xytext=pallet[-30], arrowprops=dict(
        arrowstyle='-|>', color=OCHRE, lw=2., mutation_scale=15, shrinkA=0, shrinkB=0))
    measured = data['observed'][data['detected']][::10]
    ax.scatter(*measured.T, s=12, color='#d89837', edgecolor='white', lw=.4,
               label='激光估计', zorder=3)
    ax.add_patch(patches.Rectangle(data['pallet'][i]-PALLET, 2*PALLET, 2*PALLET,
                                   fc='#fbdfaf', ec=OCHRE, lw=1.5, zorder=4))
    marker(ax, p, 0, '离开 S02', BLUE, 9)
    marker(ax, p, -1, '对接 H03', BLUE, 10)
    marker(ax, p, data['rejoin'], '回归', TEAL, -19)
    marker(ax, p, int(p[:, 1].argmin()), '换向', BLUE, -17)
    marker(ax, data['pallet'], i, '最近时刻', OCHRE, -22)
    ax.legend(loc='upper left', ncol=1, frameon=True, facecolor='white',
              edgecolor='white', framealpha=.96, handlelength=2., fontsize=9)


def traces(axes, data, cycle):
    gap, deviation, lateral = axes
    t = data['t']
    for ax in axes:
        frame(ax)
        ax.set_xlim(t[0], t[-1])
        ax.xaxis.set_major_locator(MaxNLocator(7))
        ax.yaxis.set_major_locator(MaxNLocator(4))
        ax.tick_params(labelbottom=ax is lateral)
        ax.axvspan(t[data['rejoin']], t[-1], color='#e3f4ef', alpha=.9)
        ax.axvline(t[data['closest']], c=OCHRE, lw=.8, ls=':')
    gap.plot(t, data['replay'], color=MUTED, lw=1.5, ls='--', label='原轨迹回放')
    gap.plot(t, data['gap'], color=BLUE, lw=1.8, label='绕行实测')
    gap.set_ylim(bottom=-.3)
    k = data['closest']
    marker(gap, np.column_stack((t, data['gap'])), k, f"{data['gap'][k]:.2f} m", BLUE, 14)
    gap.set_ylabel('间距  (m)')
    gap.legend(loc='lower right', bbox_to_anchor=(1.015, 1.02), frameon=False,
               ncol=2, columnspacing=1.4, fontsize=9)
    deviation.plot(t, data['dist'], color=BLUE, lw=1.8)
    deviation.axhline(REJOIN, color=TEAL, lw=1., ls='--')
    deviation.set(ylim=(0., data['dist'].max()*1.35), ylabel='偏移  (m)')
    marker(deviation, np.column_stack((t, data['dist'])), data['peak'],
           f"{data['dist'].max():.2f} m", BLUE, 9)
    deviation.text(.99, 1.08, f"回归时间   {t[data['rejoin']]:.2f} s",
                   transform=deviation.transAxes, ha='right', color=TEAL, fontsize=10)
    error = data['lateral']
    lateral.axhline(0., color=MUTED, lw=.8)
    lateral.plot(t, error*100, color=TEAL, lw=1.6)
    lateral.set(xlabel='仿真时间  (s)', ylabel='横向误差  (cm)')
    lateral.text(.99, 1.08, f"第 {cycle} 斗运出 RMSE   {100*np.sqrt(np.mean(error**2)):.2f} cm",
                 transform=lateral.transAxes, ha='right', color=TEAL, fontsize=10)
    for ax, title in zip(axes, ('车身与移动托盘的间距', '后轴至原路径的最短距离', 'LPV-MPC 局部参考跟踪')):
        ax.set_title(title, loc='left', pad=10, fontsize=12, weight='bold')


def report(source, output, cycle=1):
    result, data = evaluate(source, cycle)
    fonts = {f.name for f in font_manager.fontManager.ttflist}
    face = next((f for f in ('Noto Sans CJK SC', 'Noto Sans CJK JP', 'WenQuanYi Micro Hei',
                             'Microsoft YaHei', 'PingFang SC', 'SimHei') if f in fonts), None)
    if not face:
        raise RuntimeError('Install a CJK font, e.g. fonts-noto-cjk')
    mpl.rcParams.update({'font.family': face, 'text.color': INK, 'axes.labelcolor': MUTED,
                         'axes.titlecolor': INK, 'axes.unicode_minus': False, 'axes.labelpad': 7})
    fig = plt.figure(figsize=(15, 9.7), facecolor='white')
    fig.text(.046, .929, '室内铲运  /  移动托盘绕行', fontsize=21, weight='bold')
    fig.text(.046, .888, '山推电缸装载机      S02 干砂舱  →  H03 料斗      Unity + AGX   ·   ROS 2',
             fontsize=10, color=MUTED)
    for x, key, value in [
        (.48, '三斗称重净增', f"{sum(c['scale_gain_kg'] for c in result['cycles']):,.1f} kg"),
        (.623, '最小间距', f"{result['avoidance']['min_sampled_gap_m']:.2f} m"),
        (.73, '运输跟踪 RMSE', f"{100*result['truth_lateral_rmse_m']:.2f} cm"),
        (.87, '仿真时间', f"{result['duration_s']:.1f} s")]:
        fig.text(x, .937, key, color=MUTED, fontsize=10)
        fig.text(x, .892, value, color=TEAL, fontsize=16, weight='bold')
    for y in (.853, .073):
        fig.add_artist(plt.Line2D([.046, .97], [y, y], color=GRID, lw=1.))
    fig.text(.046, .806, f'第 {cycle} 斗运出轨迹', fontsize=12, weight='bold')
    route(fig.add_axes([.082, .343, .322, .442]), data)
    traces([fig.add_axes([.492, y, .474, .167]) for y in (.616, .383, .15)], data, cycle)
    for i, row in enumerate([None]+result['cycles']):
        cells = ('斗次', '运出路线', '称重净增', '入料率') if row is None else (
            str(row['cycle']), '绕行' if row['outbound']['detour'] else '原路径',
            f"{row['scale_gain_kg']:.2f} kg", f"{row['receipt_percent']:.2f}%")
        y = .229 - .036*i
        for x, cell in zip((.08, .17, .27, .37), cells):
            fig.text(x, y, cell, ha='center', color=MUTED if not i else INK,
                     fontsize=9 if not i else 10, weight='bold' if not i else 'normal')
        fig.add_artist(plt.Line2D([.046, .414], [y-.011]*2, color=GRID, lw=.65))
    fig.text(.046, .031, '浅蓝色为最近时刻的车身包络。灰色虚线用无障碍记录按离舱时间对齐回放。'
             '橙色竖线标注最小间距时刻，浅绿色表示后轴已回到原路径 10 cm 范围并保持至停车。',
             fontsize=9.5, color=MUTED)
    output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output, dpi=145, format='png')
    plt.close(fig)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('csv', type=Path)
    parser.add_argument('png', type=Path)
    parser.add_argument('--cycle', type=int, choices=(1,2), default=1)
    args = parser.parse_args()
    report(args.csv, args.png, args.cycle)
