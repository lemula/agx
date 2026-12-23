"""Render the lidar and depth observations from the indoor capture bundle."""
import argparse
from pathlib import Path
import numpy as np
from plot_haul import plt, mpl, INK, MUTED, TEAL, OCHRE, frame, font_manager


def plot(folder):
    d = np.load(folder/'indoor_sensors.npz', allow_pickle=False)
    fonts = {f.name for f in font_manager.fontManager.ttflist}
    face = next(f for f in ('Noto Sans CJK SC','Noto Sans CJK JP','Microsoft YaHei','SimHei') if f in fonts)
    mpl.rcParams.update({'font.family':face,'text.color':INK,'axes.titlecolor':INK,
                         'axes.labelcolor':MUTED,'axes.unicode_minus':False})
    fig = plt.figure(figsize=(14, 9), facecolor='white')
    fig.text(.056, .928,'传感器观测  /  S02 → H03',fontsize=22,weight='bold')
    fig.text(.056,.884,'首斗作业前的激光回波和每次卸料后的顶视深度。距离单位为米。',color=MUTED,fontsize=11)
    for i, name in enumerate(('sand','hopper')):
        ax = fig.add_axes([.075+.495*i,.562,.365,.229])
        frame(ax)
        x,y,z = d[name+'1'].T
        if i == 0:
            select = (abs(y)<1.) & (x<12.) & (x>4.) & (z<2.6)
            ax.scatter(x[select], z[select],s=5,color=OCHRE,linewidths=0)
            ax.set(xlabel='后轴前方距离',ylabel='离地高度',ylim=(-.08,2.55),xlim=(4.,12.))
            ax.set_title('S02    料堆横向 ±1 m 内的侧视投影',loc='left',pad=13,weight='bold')
        else:
            select = (x>5.6)&(x<6.0)&(abs(y)<2.75)&(z>0)&(z<1.65)
            ax.scatter(-y[select],z[select],s=3,color=TEAL,linewidths=0)
            ax.set(xlabel='向右为正的横向距离',ylabel='离地高度',xlim=(-2.75,2.75),ylim=(0,1.7))
            ax.set_title('H03    靠车一侧的料斗立面',loc='left',pad=13,weight='bold')
    fig.text(.056,.431,'H03    料斗内的表面高度',fontsize=14,weight='bold')
    for i in range(3):
        h = 7.5-d['depth'+str(i+1)]-.24
        ax = fig.add_axes([.07+.279*i, .109, .224, .25])
        image=ax.imshow(np.clip(h,0,1.21),extent=[-1.55,1.55,-2.05,2.05],origin='upper',
                        cmap='viridis',vmin=0,vmax=.65,interpolation='nearest')
        ax.set_title(f'第 {i+1} 斗后    估计净空 {1.21-np.percentile(h,99.5):.2f} m',fontsize=11,pad=10)
        ax.tick_params(labelsize=9,colors=MUTED)
        ax.set_xticks([-1,0,1])
    fig.colorbar(image,cax=fig.add_axes([.867,.115,.014,.232]),label='距料斗底板的高度')
    fig.text(.056,.032,'上排为同一车载雷达在两个工位的点云切片。下排每格取自 62 × 82 的正交深度帧，车辆从左侧上料。',color=MUTED,fontsize=10)
    fig.savefig(folder/'indoor_scans.png',dpi=145)
    plt.close(fig)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('folder',type=Path,nargs='?',default=Path(__file__).resolve().parents[1]/'Reports')
    plot(parser.parse_args().folder)
