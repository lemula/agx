"""Map, obstacle clearance and receipts for one accepted mixed-material run."""
import argparse
from itertools import groupby
from math import degrees
from pathlib import Path

import numpy as np

from check_avoidance import MARGIN, PALLET, REJOIN, bodies, corners, path_distance, xy
from check_dispatch import RESERVE_LIMIT_KG, read_trace
from check_mixed import audit
from plot_dispatch import pose2d, segment
from plot_haul import (BLUE, GRID, INK, MUTED, OCHRE, TEAL, MaxNLocator,
                       frame, mpl, patches, plt)

HOME, RED = '#884795', '#b83c3c'
COLORS = {'S01': BLUE, 'S02': OCHRE}


def yard(ax, rows, result):
    frame(ax)
    ax.set_aspect('equal')
    ax.set(xlim=(-21., 18.), ylim=(-26., 6.), xlabel='X  (m)', ylabel='Z  (m)')
    for source, x, name, hopper, z in [('S01', -12.3, '碎石', 'H04', -12.8),
                                       ('S02', 0., '干砂', 'H03', -7.8)]:
        color = COLORS[source]
        for pos, width, height in [((x-5.9, 0.), 11.8, 6.), ((12.8, z-2.2), 3.4, 4.4)]:
            ax.add_patch(patches.Rectangle(pos, width, height, fc=color, alpha=.12))
        ax.text(x, 4.35, source+'  '+name, ha='center', color=color, weight='bold')
        ax.text(14.5, z, hopper, ha='center', va='center', color=color, weight='bold', size=9)
        ax.plot([8.7,12.8], [z,z], ls=':', color=color)
    for n, group in groupby(rows, key=lambda r: int(r['cycle'])):
        # Use the audited destination because the previous scale persists on Start.
        use = list(group)
        color = COLORS[result['cycles'][n-1]['source']] if n <= result['delivered'] else HOME
        styles = {'enter': (TEAL, '-.', 2., 5), 'back': (MUTED, '--', 1.3, 2),
                  'home': (HOME, (0, (4, 2)), 2.5, 6), 'load': (color, '-', 2., 3)}
        for kind, part in groupby(use, segment):
            line, dash, width, layer = styles[kind]
            ax.plot(*zip(*map(pose2d, part)), color=line, lw=width, ls=dash,
                    zorder=layer, alpha=.88)
        if n <= result['delivered']:
            x, z = result['cycles'][n-1]['entry']['target_xz']
            lip = next(r for r in use if r['stage'] == 'Approach')
            ax.plot([lip['x'], x], [lip['y'], z], ':', color=color, lw=1.)
            ax.scatter(x, z, s=35, color=color, edgecolor='white', zorder=7)
    for row, marker, color in [(rows[0], 'o', TEAL), (rows[-1], 'P', HOME)]:
        ax.scatter(row['x'], row['y'], marker=marker, s=90, fc='white', ec=color, lw=2., zorder=9)
    handles = [plt.Line2D([], [], color=c, ls=d, label=label, marker=shape, mfc='white')
               for c, d, shape, label in [(TEAL, '-.', 'o', '起点与进场'), (MUTED, '--', '', '空斗转场'),
                                          (HOME, '--', 'P', '返场与停车')]]
    ax.legend(handles=handles, ncol=3, fontsize=9, loc='upper center',
              bbox_to_anchor=(.50,1.16), frameon=False, columnspacing=1.4, handletextpad=.5)


def crossing(ax, gap, offset, leg, path, event):
    """Show the articulated bodies at the same instant as the nearest pallet."""
    t = leg['tick']*.01
    p = xy(leg, 'x','y','yaw','gamma')
    pallet = xy(leg, 'agx_x','agx_y')
    closest = int(np.argmin(leg['gap']))
    rejoin = int(np.argmin(abs(t-event['rejoin_s'])))
    frame(ax)
    ax.set_aspect('equal')
    ax.xaxis.set_major_locator(MaxNLocator(6, integer=True))
    ax.yaxis.set_major_locator(MaxNLocator(6, integer=True))
    ax.set(xlabel='X  (m)', ylabel='Z  (m)')
    for center, axes, half in bodies(p[closest:closest+1]):
        ax.add_patch(patches.Polygon(corners(center, axes, half)[0], fc='#d8e6f0', ec='#92afc6'))
    ax.plot(*path.T, color=MUTED, lw=1.5, ls='--', label='全局路径')
    ax.plot(*p[:, :2].T, color=TEAL, lw=2.6, label='实测后轴')
    ax.plot(*pallet.T, color=RED, lw=1.5, label='托盘')
    observed = xy(leg, 'obs_x', 'obs_y')[leg['obs_r'] > 0][::10]
    ax.scatter(*observed.T, s=12, color='#bd5362', ec='white', lw=.6, label='雷达估计', zorder=4)
    ax.add_patch(patches.Rectangle(pallet[closest]-PALLET, 2*PALLET, 2*PALLET,
                                   fc='#ffddd9', ec=RED, lw=1.5, zorder=5))
    ax.scatter(*p[rejoin,:2], marker='D', s=47, color=TEAL, edgecolor='white', zorder=6)
    ax.annotate('归线', p[rejoin,:2], xytext=(0,9), textcoords='offset points',
                color=TEAL, fontsize=9, ha='center')
    length = np.r_[0., np.cumsum(np.linalg.norm(np.diff(pallet, axis=0), axis=1))]
    a, b = np.searchsorted(length, length[-1]*np.array([.70, .86]))
    ax.annotate('', xy=pallet[b], xytext=pallet[a], zorder=6,
                arrowprops=dict(color=RED, arrowstyle='-|>', mutation_scale=14, lw=1.5))
    ax.legend(loc='upper center', bbox_to_anchor=(.5,-.24), frameon=False, fontsize=8.5,
              ncol=4, columnspacing=.9, handletextpad=.35, handlelength=1.5)
    for a, y, name, i, color, threshold in [
            (gap, leg['gap'], '车体与托盘间距', closest, RED, MARGIN),
            (offset, path_distance(p[:, :2], path), '后轴偏离原路径', None, TEAL, REJOIN)]:
        frame(a)
        a.set(xlim=(t[0],t[-1]), ylim=(0,1.12*y.max()), ylabel='m')
        a.xaxis.set_major_locator(MaxNLocator(5))
        a.yaxis.set_major_locator(MaxNLocator(4))
        a.axvspan(event['first_detour_s'], t[rejoin], color=TEAL, alpha=.08)
        a.axhline(threshold, color=MUTED, lw=1., ls='--')
        a.plot(t, y, color=color, lw=1.8)
        if i is None:
            i = int(np.argmax(y))
        a.scatter(t[i], y[i], color=color, ec='white', zorder=6)
        a.set_title(name, loc='left', fontsize=10.5, weight='bold', pad=9)
        a.set_title(f'{t[i]:.2f} s    {y[i]:.2f} m', loc='right', color=color, fontsize=10.5, pad=9)
    offset.set_xlabel('仿真时间  (s)')


def receipts(fig, ax, rows, result):
    frame(ax)
    stop = result['capacity_stop']
    t = [r['tick']*.01 for r in rows]
    for h, name, color in [('H03', '干砂', OCHRE), ('H04', '碎石', BLUE)]:
        samples = [r[h.lower()+'_kg'] for r in rows]
        net = result['hoppers'][h]['stable_gain_kg']
        ax.plot(t, samples, color=color, lw=1.7, label=f'{h}  {name}  {net:,.1f} kg')
    ax.axvspan(stop['trigger_s'], t[-1], color=HOME, alpha=.12)
    ax.axvline(stop['trigger_s'], color=HOME, lw=1.2, ls=':')
    ax.axhline(RESERVE_LIMIT_KG, color=MUTED, lw=1.1, ls='--')
    ax.set(xlim=(0,t[-1]), ylabel='实时秤重  (kg)', xlabel='仿真时间  (s)')
    ax.legend(loc='upper left', bbox_to_anchor=(-.02,1.25), frameon=False, ncol=2, fontsize=9.5)
    cols = (.48,.555,.665,.744,.820,.900,.966)
    table = [('斗次','取料 → 卸料','入铲 X / Z (m)','入铲航向','料面坡角','转斗行程 (mm)','净增 (kg)')]
    for c in result['cycles']:
        e = c['entry']
        x,z = e['target_xz']
        table.append((str(c['cycle']), c['source']+' → '+c['hopper'], f'{x:.2f} / {z:.2f}',
                      f"{e['target_yaw_deg']:.2f}°", f"{e['slope_deg']:.2f}°",
                      f"{1000*e['target_curl_m']:.2f}", f"{c['scale_gain_kg']:.2f}"))
    for i, row in enumerate(table):
        y = .314-i*min(.031,.222/(len(table)-1))
        fig.add_artist(plt.Line2D([.465,.97], [y-.009]*2, lw=.6, color=GRID))
        for j, (x, value) in enumerate(zip(cols, row)):
            fig.text(x,y,value,fontsize=9.5,ha='center' if j == 0 else 'right',
                     color=MUTED if not i else COLORS[result['cycles'][i-1]['source']])


def render(rows, result, series, output):
    mpl.rcParams.update({'font.family': ['Noto Sans CJK JP','DejaVu Sans'], 'text.color': INK,
                         'axes.unicode_minus': False, 'axes.labelcolor': MUTED, 'axes.titlecolor': INK})
    fig = plt.figure(figsize=(16.8,10.2), facecolor='white')
    move, stop, traffic = result['transit'], result['capacity_stop'], result['avoidance']
    leg, path, event = min(series, key=lambda item: item[2]['min_gap_m'])
    x,z,yaw = move['actual_start_xzyaw']
    fig.text(.041,.938,'山推电缸装载机    /    双料交替与动态避障', fontsize=20, weight='bold')
    fig.text(.041,.894,f"Unity + AGX     ·     ROS 2     ·     LPV-MPC     ·     仿真 {result['duration_s']:.2f} s",
             color=MUTED, fontsize=11)
    for left, name, value in [
            (.47,'满仓返场',f"{result['delivered']} / {result['requested']} 斗"),
            (.60,'全程最小采样间距',f"{traffic['min_sampled_gap_m']:.2f} m"),
            (.734,'横向跟踪 RMSE',f"{100*result['truth_lateral_rmse_m']:.2f} cm"),
            (.87,'停车位置误差',f"{100*move['park_error_m']:.2f} cm")]:
        fig.text(left,.948,name,fontsize=10,color=MUTED)
        fig.text(left,.899,value,fontsize=16,color=TEAL,weight='bold')
    for y in (.869,.403,.060):
        fig.add_artist(plt.Line2D([.04,.97],[y,y],lw=1.,color=GRID))
    phase = '运出' if event['stage']=='ExitBay' else '转场'
    for left,bottom,title in [
            (.041,.826,'全程后轴轨迹与入铲点'), (.465,.826,f"第 {event['cycle']} 斗{phase}绕行"),
            (.041,.363,'两仓实收变化'), (.465,.363,'逐斗入铲目标与称重验收')]:
        fig.text(left,bottom,title,fontsize=12.5,weight='bold')
    fig.text(.220,.827,f'起点 ({x:.2f}, {z:.2f}) m    朝向 {degrees(yaw):.1f}°',fontsize=10,color=MUTED)
    fig.text(.643,.827,f"绕行 {event['first_detour_s']:.2f} s     归线 {event['rejoin_s']:.2f} s"
             f"     归线后行驶 {event['rejoined_travel_m']:.2f} m", fontsize=10,color=TEAL)
    yard(fig.add_axes([.062,.480,.336,.289]), rows, result)
    crossing(fig.add_axes([.476,.530,.207,.240]), fig.add_axes([.752,.652,.214,.109]),
             fig.add_axes([.752,.488,.214,.109]), leg, path, event)
    receipts(fig, fig.add_axes([.072,.126,.342,.181]), rows, result)
    fig.text(.414,.364,f"空车进场 {move['entry_distance_m']:.1f} m    返场 {move['return_distance_m']:.1f} m",
             ha='right', color=MUTED, fontsize=9.5)
    fig.text(.967,.364,f"{stop['receiver']} 触发停装    {stop['scale_kg']:.1f} kg    余高 {stop['free_m']:.2f} m",
             ha='right',color=HOME,fontsize=10.5)
    fig.text(.041,.021,f"灰色虚线为 {RESERVE_LIMIT_KG:.0f} kg 停装线。紫色区间为返场，剩余 {result['remaining']} 斗未执行。",
             color=MUTED, fontsize=9.5)
    fig.text(.465,.021, f"车身与托盘轮廓取该段最近帧。全局路径按标称速度回放时的最小间距为 {event['nominal_replay_gap_m']:.2f} m。"
             "航向以地图 +X 为基准。",
             color=MUTED, fontsize=9.5)
    fig.savefig(output, dpi=150)
    plt.close(fig)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ('trace','plan','output'):
        parser.add_argument(key,type=Path)
    args = parser.parse_args()
    series = []
    result = audit(args.trace, args.plan, series=series)
    if not result['passed']:
        parser.error('; '.join(result['errors']))
    render(read_trace(args.trace), result, series, args.output)
