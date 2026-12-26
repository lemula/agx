"""Plot one independently accepted dispatch, with actual entry and parking tracks."""
import argparse
from itertools import groupby
from math import degrees
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
from matplotlib import pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Rectangle
import numpy as np

from check_dispatch import HOME, RESERVE_LIMIT_KG, audit, read_trace


def segment(row):
    if row.get('capacity_stop'):
        return 'home'
    if row['stage'] in ('Prepare', 'ToBay'):
        return 'enter'
    if row['stage'] in HOME:
        return 'home'
    if row['stage'] in ('ExitDock', 'EnterBay'):
        return 'back'
    return 'load'


def plot(trace, plan, output, *, legacy=False):
    report = audit(trace, plan, legacy=legacy)
    if not report['passed']:
        raise ValueError(report['errors'])
    data = read_trace(trace)
    cycles = report['cycles']
    stop = report['capacity_stop']
    adaptive = 'face_tick' in data[0]
    transit = report.get('transit')
    colors = {'S01': '#155e89', 'S02': '#bc6109'}
    grey, teal, purple = '#425361', '#00846d', '#8b47a9'
    plt.rcParams.update({'font.family': ['Noto Sans CJK JP', 'DejaVu Sans'],
                         'axes.unicode_minus': False, 'text.color': '#142c40',
                         'axes.labelcolor': grey, 'xtick.color': grey, 'ytick.color': grey})
    fig = plt.figure(figsize=(13.8, max(8., .91*len(cycles))), facecolor='white')
    outcome = '满仓返场' if stop else '任务完成'
    fig.text(.042,.922, f"山推电缸装载机    /    {outcome}    {len(cycles)} / {report['requested']} 斗",
             fontsize=20, weight='bold')
    instruction = report['instruction']
    fig.text(.042,.867,instruction if len(instruction) <= 42 else instruction[:41]+'…',
             color=grey, fontsize=12)
    fig.text(.612,.928,'Unity + AGX    ·    ROS 2    ·    LPV-MPC', color=grey, fontsize=12)
    fig.text(.612,.87,f"用时  {report['duration_s']:.2f} s      横向 RMSE  {report['truth_lateral_rmse_m']*100:.2f} cm",
             fontsize=13,weight='bold')
    ax = fig.add_axes([.067,.204,.477,.605])
    mass = fig.add_axes([.632,.122,.334,.287])
    for a in (ax, mass):
        a.spines[['top','right','left','bottom']].set_visible(False)
        a.set_facecolor('#f4f7fa')
        a.grid(color='white', lw=1.2)
        a.set_axisbelow(True)
        a.tick_params(length=0, pad=6, labelsize=9)
    ax.set_aspect('equal')
    ax.set(xlim=(-21,18), ylim=(-25,6), xlabel='X  (m)', ylabel='Z  (m)')
    ax.set_xticks(range(-20,19,5))
    ax.set_yticks(range(-25,6,5))
    for source,x,material,h,y in [('S01',-12.3,'碎石','H04',-12.8),('S02',0.,'干砂','H03',-7.8)]:
        color = colors[source]
        for bounds in [(x-5.9,0,11.8,6.), (12.8,y-2.2,3.4,4.4)]:
            ax.add_patch(Rectangle(bounds[:2], *bounds[2:], facecolor=color, alpha=.12))
        ax.text(x,4.1,source+'  '+material,ha='center',size=11,color=color,weight='bold')
        ax.text(14.5,y,h,ha='center',va='center',size=10,color=color,weight='bold')
        ax.plot([8.7,12.8],[y,y],color=color,lw=1.3,ls=':')
        mass.plot([d['tick']/100 for d in data],[d[h.lower()+'_kg'] for d in data],
                  color=color,lw=1.65,label=h+'  '+material)
    # Keep the sequence labels separate even when two passes revisit a cut.
    labels_at = []
    for n, rows in groupby(data, key=lambda r: int(r['cycle'])):
        use = list(rows)
        color = colors[use[-1]['source']]
        styles = {'load': (color, '-', 2., 3), 'back': (grey, '--', 1.3, 4),
                  'enter': (teal, '-.', 2., 5), 'home': (purple, (0, (4, 2)), 2., 6)}
        for kind, group in groupby(use, segment):
            pts = np.array([(r['x'],r['y']) for r in group])
            line, ls, lw, zorder = styles[kind]
            ax.plot(*pts.T,lw=lw,color=line,alpha=.86,ls=ls,zorder=zorder)
        if n > len(cycles):
            continue  # Capacity detected before this cycle's entry.
        c = cycles[n-1]
        x,y = c['entry']['target_xz'] if adaptive else c['measured_toe_xz']
        scan = next(r for r in use if r['stage']=='Approach')
        ax.plot([x,scan['x']],[y,scan['y']],lw=1,ls=':',color=color)
        # Cluster by proximity, including targets on opposite sides of a rounding boundary.
        level = sum(abs(x-prior) < 1.4 for prior in labels_at)
        labels_at.append(x)
        ax.plot(x,y,'o',c=color,ms=5)
        ax.annotate(str(n),(x,y),xytext=(0,-21*level),textcoords='offset points',zorder=9,
                    arrowprops=dict(arrowstyle='-',color=color), size=8,ha='center',va='center',
                    color='white',weight='bold',bbox=dict(boxstyle='circle,pad=.25',fc=color,ec='none'))
        delivery = next(r for r in use if r['stage']=='Tip')
        ax.plot(delivery['x'],delivery['y'],marker='s',color=color,ms=5,zorder=7)
        row = .777 - min(.043,.270/len(cycles))*n
        if adaptive:
            e = c['entry']
            labels = [(.591,str(n)), (.620,c['source']), (.666,f"{x:.2f} / {y:.2f}"),
                      (.769,f"{e['target_yaw_deg']:.2f}° / {e['actual_yaw_deg']:.2f}°"),
                      (.883,f"{e['target_curl_m']*1000:.1f}"), (.937,f"{c['scale_gain_kg']:.1f}")]
        else:
            labels = [(.614,str(n)),(.649,c['source']+' → '+c['hopper']),
                      (.775,f"{c['tip_s']:.2f} s"),(.878,f"{c['scale_gain_kg']:.2f} kg")]
        for loc, label in labels:
            fig.text(loc,row,label,fontsize=10,color=color)
    headings = ([(.591,'斗'),(.620,'舱'),(.666,'入铲 X / Z (m)'),(.769,'目标 / 实际航向'),
                 (.883,'缸 (mm)'),(.937,'净增 (kg)')] if adaptive else
                [(.614,'斗'),(.649,'工位'),(.775,'开始倾倒'),(.878,'卸料净增')])
    for x,h in headings:
        fig.text(x,.777,h,fontsize=10,color=grey)
    handles = [Line2D([],[],color=grey,marker='o',ls='',label='入铲目标' if adaptive else '实测坡脚'),
               Line2D([],[],color=grey,marker='s',ls='',label='卸料后轴位')]
    if data[-1]['cycle'] > 1:
        handles.insert(0,Line2D([],[],color=grey,ls='--',label='转场至下一斗'))
    if transit:
        ax.plot(*pose2d(data[0]),marker='o',markeredgecolor=teal,markerfacecolor='white',
                markeredgewidth=2.,ms=12,zorder=7)
        ax.plot(*pose2d(data[-1]),marker='P',color=purple,ms=9,zorder=8)
        handles = [Line2D([],[],color=teal,ls='-.',marker='o',markerfacecolor='white',label='起点与进场'),
                   Line2D([],[],color=purple,ls='--',marker='P',label='返场与停车')] + handles
        fig.text(.068,.12,f"进场  {transit['entry_distance_m']:.2f} m     返场  {transit['return_distance_m']:.2f} m"
                 f"     停车偏差  {transit['park_error_m']*100:.2f} cm  /  {transit['park_error_deg']:.2f}°",
                 fontsize=10.5,weight='bold')
        if stop and len(cycles) <= 5:
            fig.text(.591,.502,f"{stop['receiver']} 停装时秤重 {stop['scale_kg']:.1f} kg"
                     f"     余高 {stop['free_m']:.2f} m     未执行 {report['remaining']} 斗",
                     color=purple, fontsize=11,weight='bold')
        elif len(cycles) <= 4:
            for i, (tag, key, color) in enumerate([('起点','actual_start_xzyaw',teal),
                                                   ('停车','parked_xzyaw',purple)]):
                x,y,yaw = transit[key]
                fig.text(.614,.563-.044*i,f'{tag}    ({x:.2f}, {y:.2f}) m     朝向 {degrees(yaw):.2f}°',
                         fontsize=10.5,color=color)
    fig.legend(handles=handles,loc='center left',bbox_to_anchor=(.057,.077),ncol=len(handles),
               frameon=False,fontsize=8.5,handlelength=1.35,columnspacing=1.25,handletextpad=.4)
    peak = max(max(r['h03_kg'], r['h04_kg']) for r in data)
    if stop:
        mass.axvspan(stop['trigger_s'], report['duration_s'], color=purple, alpha=.09)
        mass.axvline(stop['trigger_s'],color=purple,ls=':',lw=1.2)
        if stop['scale_kg'] > RESERVE_LIMIT_KG:
            mass.axhline(RESERVE_LIMIT_KG, color=grey,lw=1.1,ls='--',label=f'停装线 {RESERVE_LIMIT_KG:.0f} kg')
    mass.legend(loc='upper left',frameon=False,ncol=3,fontsize=9)
    mass.set(xlim=(0,report['duration_s']),ylim=(-100,np.ceil(peak*1.23/250)*250),
             xlabel='仿真时间  (s)',ylabel='实时秤读数  (kg)')
    fig.text(.632,.443,'两仓实收变化',fontsize=12,weight='bold')
    note = ('航向以地图 +X 为基准，实际值取斗刃通过坡脚时的前车架朝向。缸为目标转斗电缸行程。'
            if adaptive else '实线为取料及装载运输轨迹。点线连接后轴与作业点。净增按倾倒前后秤差计算。')
    fig.text(.068,.026,note,fontsize=9,color=grey)
    fig.savefig(output, dpi=130)
    plt.close(fig)


def pose2d(row):
    return row['x'], row['y']


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    for arg in ('trace','plan','output'):
        parser.add_argument(arg, type=Path)
    parser.add_argument('--legacy', action='store_true', help='Plot a pre-parking four-load archive')
    args = parser.parse_args()
    plot(args.trace, args.plan, args.output, legacy=args.legacy)
