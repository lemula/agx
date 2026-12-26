"""Plot only an independently accepted four-load run. No ROS environment needed."""
import argparse
from itertools import groupby
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
from matplotlib import pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Rectangle
import numpy as np

from check_dispatch import audit, read_trace


def plot(trace, plan, output):
    report = audit(trace, plan)
    if not report['passed']:
        raise ValueError(report['errors'])
    data = read_trace(trace)
    colors = {'S01': '#155e89', 'S02': '#bc6109'}
    grey = '#425361'
    plt.rcParams.update({'font.family': ['Noto Sans CJK JP', 'DejaVu Sans'],
                         'axes.unicode_minus': False, 'text.color': '#142c40',
                         'axes.labelcolor': grey, 'xtick.color': grey, 'ytick.color': grey})
    fig = plt.figure(figsize=(13.4, 7.2), facecolor='white')
    fig.text(.042,.928,'山推电缸装载机    /    双料四斗连续铲运', fontsize=20, weight='bold')
    fig.text(.042,.876,'Unity + AGX    ·    实测后轴轨迹与双仓称重    ·    传感器闭环 / LPV-MPC', color=grey, fontsize=11)
    ax = fig.add_axes([.067,.123,.476,.66])
    mass = fig.add_axes([.629,.145,.335,.298])
    for a in (ax,mass):
        a.spines[['top','right','left','bottom']].set_visible(False)
        a.set_facecolor('#f4f7fa')
        a.grid(color='white', lw=1.2)
        a.set_axisbelow(True)
        a.tick_params(length=0, pad=6, labelsize=9)
    ax.set_aspect('equal')
    ax.set(xlim=(-20,18), ylim=(-22,6), xlabel='X  (m)', ylabel='Z  (m)')
    ax.set_xticks(range(-20,19,5))
    ax.set_yticks(range(-20,6,5))
    for source,x,material,h,y in [('S01',-12.3,'碎石','H04',-12.8),('S02',0.,'干砂','H03',-7.8)]:
        color = colors[source]
        for bounds in [(x-5.9,0,11.8,6.),(12.8,y-2.2,3.4,4.4)]:
            ax.add_patch(Rectangle(bounds[:2], *bounds[2:], facecolor=color, alpha=.12))
        ax.text(x,4.1,source+'  '+material,ha='center',size=11,color=color,weight='bold')
        ax.text(14.5,y,h,ha='center',va='center',size=10,color=color,weight='bold')
        ax.plot([8.7,12.8],[y,y],color=color,lw=1.3,ls=':')
        mass.plot([d['tick']/100 for d in data],[d[h.lower()+'_kg'] for d in data],
                  color=color,lw=1.55,label=h+'  '+material)
    for c in report['cycles']:
        n = c['cycle']
        use = [r for r in data if r['cycle']==n]
        color = colors[c['source']]
        x,y = c['measured_toe_xz']
        ax.plot(x,y,'o',c=color,ms=12)
        ax.text(x,y,str(n),size=8,ha='center',va='center',color='white',weight='bold')
        ax.plot([x,c['lane_x']],[y,-1.5],lw=1,ls=':',color=color)
        for back, group in groupby(use, lambda r: r['stage'] in ('ExitDock','EnterBay')):
            pts = np.array([(r['x'],r['y']) for r in group])
            ax.plot(*pts.T, lw=1.3 if back else 2.,color=grey if back else color,
                    alpha=.78,ls='--' if back else '-', zorder=4 if back else 3)
        delivery = [r for r in use if r['stage']=='Tip'][0]
        ax.plot(delivery['x'],delivery['y'],marker='s',color=color,ms=5)
        row = .682 - .046*(n-1)
        for loc, label in [(.627,f"{n}"),(.664,c['source']+' → '+c['hopper']),
                           (.785,f"{c['tip_s']:.2f} s"),(.886,f"{c['scale_gain_kg']:.2f} kg")]:
            fig.text(loc,row,label,fontsize=11,color=color)
    for x,h in [(.627,'斗'),(.664,'工位'),(.785,'开始倾倒'),(.886,'卸料净增')]:
        fig.text(x,.735,h,fontsize=10,color=grey)
    ax.legend(handles=[Line2D([],[],color=grey,ls='--',label='空车返程'),
                       Line2D([],[],color=grey,marker='o',ls='',label='实测坡脚'),
                       Line2D([],[],color=grey,marker='s',ls='',label='卸料后轴位')],
              loc='lower left',ncol=3,frameon=False,fontsize=9,handlelength=1.4)
    fig.text(.628,.81,f"停车  {report['duration_s']:.2f} s      横向 RMSE  {report['truth_lateral_rmse_m']*100:.2f} cm",
             fontsize=12,weight='bold')
    mass.legend(loc='upper left',frameon=False,ncol=2,fontsize=9)
    mass.set(xlim=(0, report['duration_s']), ylim=(-100,2800), xlabel='仿真时间  (s)',ylabel='实时秤读数  (kg)')
    fig.text(.628,.486,'两仓实收变化',fontsize=12,weight='bold')
    fig.text(.043,.028,'实线含取料和装载运输。点线连接后轴与作业点，未计作行驶轨迹。每斗净增按倾倒前后秤差计算。',fontsize=9,color=grey)
    fig.savefig(output, dpi=130)
    plt.close(fig)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    for arg in ('trace','plan','output'):
        parser.add_argument(arg, type=Path)
    args = parser.parse_args()
    plot(args.trace,args.plan,args.output)
