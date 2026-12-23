"""Plot the saved telemetry with matplotlib (optional, independent of the solver)."""
import csv
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

reports = Path(__file__).resolve().parents[1]/'Reports'


def rows(name):
    with (reports/f'{name}.csv').open() as handle:
        return list(csv.DictReader(handle))


def column(data, name):
    return [float(row[name]) for row in data]


plt.rcParams.update({'font.family':['Noto Sans CJK JP','DejaVu Sans'], 'font.size':11,
                     'axes.spines.top':False, 'axes.spines.right':False,
                     'axes.edgecolor':'#92a4b3','axes.labelcolor':'#425567',
                     'axes.titleweight':'bold','axes.titlecolor':'#162c40',
                     'axes.titlepad':13, 'axes.titlesize':14, 'legend.frameon':False})
fig, panels = plt.subplots(2,2,figsize=(12,8.5), layout='constrained')
fig.set_constrained_layout_pads(w_pad=.22,h_pad=.16,wspace=.04,hspace=.06)
for ax in panels.flat:
    ax.grid(True,color='#e5ecf0',lw=.75)
    ax.set_axisbelow(True)
for ax, name, title in zip(panels[0], ('recovered','yard'),
                           ('协同场景 · 空载往返','铲运场景 · 带料去程与空载回程')):
    data = rows(name)
    for i in range(4):
        segment = [r for r in data if r['phase']=='Track' and int(r['segment'])==i]
        ax.plot(column(segment,'x_ref'),column(segment,'y_ref'),lw=4,color='#b7c3ce',zorder=1,
                label='参考轨迹' if i==0 else None)
        ax.plot(column(segment,'x'),column(segment,'y'),lw=1.8,ls='-' if i<2 else '--',
                color='#006a83' if i<2 else '#d96721',label={0:'去程',2:'回程'}.get(i))
        ax.scatter(float(segment[-1]['x']),float(segment[-1]['y']),s=27,color='#162c40',zorder=5)
    ax.set(title=title,xlabel='X (m)',ylabel='Y (m)')
    ax.axis('equal')
    ax.margins(.13,.22)
    ax.legend(loc='upper left',ncol=3,fontsize=9)
ax = panels[1,0]
data = rows('planar')
for name,color in [('LTI','#b8601c'),('NL','#8465a9'),('LPV','#00748b')]:
    sub = [r for r in data if r['controller']==name]
    ax.plot(column(sub,'time'),column(sub,'distance'),label=name+'-MPC',color=color,
            lw=1.7,ls='--' if name=='NL' else '-')
ax.set(title='二维对照 · 初始横向偏差 0.5 m',xlabel='时间 (s)',ylabel='最近参考点距离 (m)')
ax.legend()
ax = panels[1,1]
data = rows('yard')
for key,text,color in [('bucket_kg','斗内','#ca6b24'),('bin_kg','箱内稳定物料','#00748b')]:
    ax.plot(column(data,'time'),column(data,key),lw=2,color=color,label=text)
ax.set(title='Unity / AGX · 实际物料转移',xlabel='仿真时间 (s)',ylabel='质量 (kg)',ylim=(-.65,19))
ax.legend(loc='upper center',ncol=2)
fig.savefig(reports/'tracking.png',dpi=150)
