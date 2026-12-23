"""Overlay the two Unity LPV rear-axle traces. Run with system NumPy + Matplotlib."""
import json
import numpy as np
import matplotlib
matplotlib.use('Agg')
from matplotlib import pyplot as plt
from matplotlib.lines import Line2D
from official_report import ROOT, check

out = ROOT / 'Reports'
names = ('DL300', '山推电缸装载机')
colors = ('#1265A8', '#CE551C')
ink = '#19334A'
muted = '#526A7B'
plt.rcParams.update({'font.family': 'Noto Sans CJK JP', 'text.color':ink,
                     'axes.labelcolor':muted,'xtick.color':muted, 'ytick.color':muted,
                     'font.size':10, 'axes.spines.top':False, 'axes.spines.right':False,
                     'axes.edgecolor':'#C6D4DE', 'xtick.major.size':0, 'ytick.major.size':0})


def load(tag):
    d = np.genfromtxt(out / f'{tag}_LPV.csv', delimiter=',', names=True)
    route = json.loads((ROOT/'Routes'/f'{tag}.json').read_text())
    result = check(d, route)
    # The two 20 s legs share their boundary sample, not a duplicate travel step.
    p = np.column_stack((d['x'], d['y']))
    ref = np.column_stack((d['x_ref'], d['y_ref']))
    def lengths(q):
        return np.linalg.norm(np.diff(q,axis=0),axis=1).reshape(4,50).sum(axis=1)
    result.update(wheelbase_m=route['car']['lf']+route['car']['lr'],
                  actual_segment_m=lengths(p).tolist(), planned_segment_m=lengths(ref).tolist(),
                  actual_total_m=lengths(p).sum(), planned_total_m=lengths(ref).sum(),
                  actual_xz_m=p[::50].tolist(), planned_xz_m=ref[::50].tolist(),
                  mean_by_segment_m=d['distance'][1:].reshape(4,50).mean(axis=1).tolist())
    return d,p,ref,result


def setup(ax):
    ax.set_axisbelow(True)
    ax.grid(color='#DFE8EE', lw=.65)
    ax.tick_params(pad=6)


def map_panel(ax,leg,rows):
    setup(ax)
    ax.set_aspect('equal')
    ax.set(xlim=(-6.5,7.25),ylim=(-2.45,7.5),xticks=range(-6,7,2),yticks=range(-2,7,2),
           xlabel='X  (m)', ylabel='Z  (m)')
    ax.set_title(('去程    料堆 → 换向 → 卡车','返程    卡车 → 换向 → 料堆')[leg],
                 loc='left',pad=13,fontsize=13,weight='bold')
    ax.set_title(('0 – 20 s','20 – 40 s')[leg],loc='right',pad=13,color=muted)
    start = 100*leg
    mid = start+50
    sl = slice(start,start+101)
    for j,(_,p,ref,stats) in enumerate(rows):
        c = colors[j]
        ax.plot(*p[sl].T,color=c,lw=3.1,solid_capstyle='round')
        ax.plot(*ref[sl].T,color=ink,lw=1.05,ls=(0,(4,4)),alpha=.9,zorder=3)
        for k in [start+22,start+77]:
            ax.annotate('',xy=p[k+1],xytext=p[k-1],
                        arrowprops=dict(arrowstyle='-|>',color=c,mutation_scale=17,lw=1.4),zorder=5)
        ax.scatter(*p[mid],s=56,c=c,edgecolors='white',linewidths=1,zorder=6)
        pos=(-3.50,(-1.84,-.87)[j])
        ax.annotate(f'{names[j].split("电缸")[0]}   ({p[mid,0]:.2f}, {p[mid,1]:.2f})',
                    xy=p[mid], xytext=pos, color=c, va='center',fontsize=9.2,
                    arrowprops=dict(arrowstyle='-',color=c,lw=.95,shrinkA=4,shrinkB=5),
                    bbox=dict(fc='white',ec='none',pad=.8))
    ax.scatter([-1,6.4],[6.4,0],marker='s',s=50,edgecolors=ink,facecolors='white',linewidth=1.5,zorder=7)
    ax.text(-.52,6.4,'卡车工位',va='center',fontsize=10)
    ax.text(6.45,-.68,'料堆工位',ha='right',fontsize=10)
    for j,(_,_,_,stats) in enumerate(rows):
        length=sum(stats['actual_segment_m'][2*leg:2*leg+2])
        ax.text(6.55,5.33-.78*j,f'{length:.2f} m',ha='right',color=colors[j],weight='bold',fontsize=12)


def main():
    rows=[load(tag) for tag in ('official','shantui')]
    np.testing.assert_allclose(rows[0][2][::100],rows[1][2][::100],atol=1e-5)
    report={name:r[-1] for name,r in zip(names,rows)}
    (out/'lpv_routes.json').write_text(json.dumps(report,ensure_ascii=False,indent=2)+'\n')
    fig=plt.figure(figsize=(12.8,8.8),facecolor='white')
    fig.text(.065,.947,'两辆装载机的 LPV-MPC 后轴轨迹',fontsize=19,weight='bold')
    keys=[Line2D([],[],color=c,lw=3,label=n) for n,c in zip(names,colors)]
    keys += [Line2D([],[],color=ink,lw=1.2,ls=(0,(4,4)),label='各车规划路线'),
             Line2D([],[],color=ink,marker='o',ls='',label='换向采样点')]
    fig.legend(handles=keys,loc='upper right',bbox_to_anchor=(.978,.99),ncol=4,
               handlelength=1.8,columnspacing=1.5,frameon=False)
    fig.text(.065,.902,'实线为 AGX 实测轨迹，箭头表示行驶方向。两车工位相同，分别规划路线，坐标单位为米。',color=muted,fontsize=10.5)
    for leg in range(2):
        map_panel(fig.add_axes([.064+.48*leg,.415,.425,.44]),leg,rows)
    ax=fig.add_axes([.064,.104,.905,.195])
    setup(ax)
    ax.set(xlim=(0,40),ylim=(0,54),xticks=range(0,41,5),ylabel='误差 (cm)', xlabel='仿真时间 (s)')
    ax.set_title('后轴到各自当前行驶段最近规划点的距离',pad=11,loc='left',fontsize=12,weight='bold')
    for j,(data,_,_,result) in enumerate(rows):
        ax.plot(data['time'],100*data['distance'],color=colors[j],lw=1.8,
                label=f'{names[j]}   均值 {100*result["mean_m"]:.2f} cm')
    for k,title in enumerate(['倒车离开料堆','前进至卡车','倒车离开卡车','前进至料堆']):
        if k%2==0: ax.axvspan(10*k,10*(k+1),fc='#F2F7FA',zorder=-1)
        ax.text(10*k+5,43,title,ha='center',color=muted)
    ax.legend(loc='lower right',bbox_to_anchor=(1,1.004),ncol=2,frameon=False)
    fig.savefig(out/'lpv_routes.png',dpi=165)
    plt.close(fig)
    a,b=[r[-1]['actual_total_m'] for r in rows]
    print(a,b,a-b,100*(1-b/a),np.linalg.norm(rows[0][1][[50,150]]-rows[1][1][[50,150]],axis=1))


if __name__=='__main__':
    main()
