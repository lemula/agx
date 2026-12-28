"""Render accepted skills and verified receipts from a check_agent report."""
import argparse
import json
from pathlib import Path

import matplotlib as mpl
mpl.use('Agg')
from matplotlib import font_manager, pyplot as plt
from matplotlib.ticker import MaxNLocator

INK, MUTED, GRID = '#193246', '#50687a', '#dce5ea'
MATERIAL = {'S01': ('碎石', 'H04', '#116e75'), 'S02': ('干砂', 'H03', '#b45a08')}
PROVIDER = {'codex': 'Codex', 'rules': '规则', 'forced': '唯一选项', 'fallback': '降级'}


def render(report, output):
    if not report['passed']:
        raise ValueError('Use a verified check_agent report')
    agent = report['agent']
    receipts = agent['receipts']
    duration = report['duration_s']
    installed = {f.name for f in font_manager.fontManager.ttflist}
    font = next((name for name in ('Noto Sans CJK SC', 'Noto Sans CJK JP', 'Microsoft YaHei',
                                   'PingFang SC', 'SimHei') if name in installed), None)
    if not font:
        raise RuntimeError('Install a CJK font such as fonts-noto-cjk')
    mpl.rcParams.update({'font.family': font,
                         'text.color': INK, 'axes.labelcolor': MUTED,
                         'xtick.color': MUTED, 'ytick.color': MUTED})
    # Each column covers one credited delivery. The queue may include unserved work.
    count = len(receipts)
    width = max(11., 3.1+2.25*count)
    fig = plt.figure(figsize=(width, 6.3), facecolor='white')
    fig.text(.05,.925,'山推装载机   /   逐斗决策与实收',weight='bold',fontsize=19)
    fig.text(.95,.93, f"Unity  ·  ROS 2       {report['final_stage']}     {count} / {report['requested']} 斗",
             ha='right', color=MUTED, fontsize=11)
    table = fig.add_axes([.05,.56,.9,.315])
    table.axis('off')
    fields = ['验收斗次', '原始预览', '实际执行', '决策来源', '本斗净增']
    table.set(xlim=(-1,max(1,count)), ylim=(0,5))
    for j, label in enumerate(fields):
        table.text(-1.,4.5-j,label,ha='left',va='center',color=MUTED,fontsize=10)
    for j in (0,4):
        table.axhline(j, color=GRID, lw=1.2)
    for i, (rec, choice) in enumerate(zip(receipts, agent['decisions'])):
        source = rec['source']
        material, hopper, color = MATERIAL[source]
        preview = MATERIAL[agent['preview_order'][i]][0]
        provider = PROVIDER[choice['provider']] + ('  ·  调序' if choice['changed'] else '')
        labels = [f"第 {i+1} 斗", preview, f'{material} → {hopper}', provider, f"{rec['gain_kg']:.2f} kg"]
        for j, label in enumerate(labels):
            table.text(i+.5,4.5-j,label, ha='center',va='center',
                       color=color if j==2 else MUTED if j==1 else INK,
                       weight='bold' if j in (0,2) else 'normal', fontsize=11)
    fig.text(.05,.49,'按回执累计入仓质量（kg）', fontsize=12, weight='bold')
    ax = fig.add_axes([.094,.17,.855,.26])
    for src, (material, hopper, color) in MATERIAL.items():
        times, kg = [0.], [0.]
        for rec in receipts:
            if rec['source'] == src:
                times.append(rec['tick']*.01)
                kg.append(kg[-1]+rec['gain_kg'])
        if len(kg) == 1:
            continue
        ax.step(times+[duration],kg+[kg[-1]],where='post',lw=2.6, color=color,
                label=f'{hopper} {material}   {kg[-1]:.2f} kg')
        ax.scatter(times[1:],kg[1:],s=54,color=color,edgecolors='white',zorder=3)
    ax.set_axisbelow(True)
    ax.grid(axis='y',color=GRID,linewidth=.8)
    ax.yaxis.set_major_locator(MaxNLocator(4,integer=True))
    ax.set_xlim(0,duration)
    ax.set_ylim(bottom=0,top=max(100., ax.get_ylim()[1]*1.05))
    ax.set_xlabel('仿真时间（s）',labelpad=3)
    ax.tick_params(length=0,pad=6)
    for side in ('top','left','right'):
        ax.spines[side].set_visible(False)
    ax.spines['bottom'].set_color(GRID)
    if count:
        ax.legend(loc='lower right', bbox_to_anchor=(1.01,1.055), ncol=2,frameon=False,fontsize=10)
    fig.text(.05,.035, f"环境查询 {agent['queries']} 次     计划调整 {agent['revisions']} 次     "
             f"斗间及返场复核 {agent['review_s']:.2f} s",fontsize=10,color=MUTED)
    fig.text(.95,.035,f"停车误差 {report['transit']['park_error_m']*100:.2f} cm     "
             f"总用时 {duration:.2f} s",fontsize=10,color=MUTED,ha='right')
    fig.savefig(output,dpi=155)
    plt.close(fig)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('report',type=Path)
    parser.add_argument('output',type=Path)
    args = parser.parse_args()
    if args.report.resolve() == args.output.resolve():
        parser.error('Use a different path for the plot')
    render(json.loads(args.report.read_text(encoding='utf8')), args.output)
