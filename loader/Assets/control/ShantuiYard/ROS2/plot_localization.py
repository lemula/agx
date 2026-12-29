"""Create the ShantuiIndoor validation chart from three completed, matched runs."""
import argparse
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
import numpy as np

from compare_localization import read, summarize


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('walls','amcl','lio','output'):
        parser.add_argument(name, type=Path)
    args = parser.parse_args()
    paths = [args.walls,args.amcl,args.lio]
    scored = [summarize(p) for p in paths]
    if any(s[2] for s in scored) or len({s[3] for s in scored})!=1:
        raise ValueError('Requires three passing runs with matched seed and traffic')
    logs = [read(p) for p in paths]
    plt.rcParams.update({'font.family':['Noto Sans CJK SC','DejaVu Sans'],
                         'axes.unicode_minus':False,'font.size':10})
    ink, muted = '#132940','#53677f'
    colors = ['#546a84','#187e85','#bf531b']
    fig = plt.figure(figsize=(13,7.1),dpi=140,facecolor='#f3f6fa')
    def label(x,y,s,sz=11,col=ink,weight='normal'):
        fig.text(x,y,s,fontsize=sz,color=col,weight=weight,va='center')
    label(.055,.932,'山推室内料场   /   连续三斗定位对照',20,weight='bold')
    label(.055,.866,'同一料场、干砂、单向移动托盘与力反馈铲装策略   ·   后桥估计位姿对照 Unity 真值',11,muted)
    def panel(rect):
        ax = fig.add_axes(rect)
        ax.tick_params(length=0, pad=6,colors=muted)
        ax.grid(color='#e6ecf3',lw=.8)
        ax.set_axisbelow(True)
        for spine in ax.spines.values():
            spine.set_visible(False)
        return ax
    label(.055,.775,'FAST-LIO2 + NDT 实际行驶路线',14,weight='bold')
    ax=panel([.065,.154,.348,.565])
    d=logs[-1]
    ax.set_aspect('equal',adjustable='box')
    ax.set_xlim(-6,12)
    ax.set_ylim(-16.2,0)
    ax.add_patch(Rectangle((-4.,-1.65),8,1.65,color='#f9e6c4'))
    ax.text(0,-.85,'S02  砂堆',ha='center',va='center',color='#805522')
    ax.add_patch(Rectangle((10,-9.7),2,3.8,color='#c9e6e5'))
    ax.text(11,-7.8,'H03\n料斗',ha='center',va='center',color='#17585a')
    for i,color in enumerate(['#0a6b78','#bb4b24','#8355a6'],1):
        m=d['cycle']==i
        ax.plot(d['x'][m],d['y'][m],lw=1.65,color=color,label=f'第 {i} 斗')
    ax.scatter(d['x'][0],d['y'][0],s=50,color=ink,zorder=5)
    ax.text(d['x'][0]+.45,d['y'][0],'起点',color=ink)
    ax.set(xlabel='地图 x (m)',ylabel='地图 y (m)')
    ax.legend(loc='lower right',ncol=1,frameon=False,fontsize=9)
    label(.492,.775,'平面定位误差随时间的变化',14,weight='bold')
    limit=max(s['tick'][-1]/100 for s in logs)
    high=max(float(r[0][6]) for r in scored)
    for i,(log,(metrics,job,_,_),color,name) in enumerate(zip(
            logs,scored,colors,['原四墙定位','EKF + AMCL','FAST-LIO2 + NDT'])):
        top = .67-i*.198
        label(.493,top+.041,name,11,color,'bold')
        label(.662,top+.041,f'RMSE  {metrics[4]} mm     P95  {metrics[5]} mm     {job[4]} kg',10,ink)
        ax=panel([.492,top-.122,.465,.132])
        t=log['tick']/100
        err=np.hypot(log['x']-log['est_x'],log['y']-log['est_y'])*1000
        ax.plot(t,err,color=color,lw=.85)
        tips=log['stage']=='Tip'
        for j in np.flatnonzero(tips & ~np.r_[False,tips[:-1]]):
            ax.axvline(t[j],color='#93a3b6',lw=.9,ls='--')
        ax.set(xlim=(0,limit+1),ylim=(0,high*1.08),ylabel='mm')
        if i<2:
            ax.tick_params(labelbottom=False)
        else:
            ax.set_xlabel('仿真时间 (s)')
    label(.055,.038,'左图显示后桥轨迹，铲斗向车前方伸出。右图虚线表示开始翻斗，质量为三斗称重净增量。误差只适用于本次仿真。',10,muted)
    fig.savefig(args.output,facecolor=fig.get_facecolor())


if __name__=='__main__':
    main()
