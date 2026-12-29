"""Plot the V3 pilot from audit products only (matplotlib, optional CJK font)."""
import argparse
import csv
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib import font_manager
import numpy as np

INK, FADE, TEAL, RUST, LINE = '#142e44', '#526477', '#087d75', '#ba542e', '#d9e4e8'


def style():
    for path in ['/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc',
                 '/usr/share/fonts/truetype/wqy/wqy-microhei.ttc']:
        if Path(path).is_file():
            font_manager.fontManager.addfont(path)
            plt.rcParams['font.family'] = font_manager.FontProperties(fname=path).get_name()
            break
    plt.rcParams.update({'font.size': 10.5, 'text.color': INK, 'axes.labelcolor': FADE,
                         'xtick.color': FADE, 'ytick.color': FADE, 'axes.unicode_minus': False,
                         'axes.spines.top': False, 'axes.spines.right': False,
                         'axes.spines.left': False, 'axes.edgecolor': LINE, 'xtick.major.size': 0,
                         'ytick.major.size': 0, 'legend.frameon': False, 'axes.axisbelow': True})


def rows(folder, name):
    with (folder/name).open(newline='', encoding='utf-8') as f:
        return list(csv.DictReader(f))


def title(ax, text):
    ax.set_title(text, loc='left', fontsize=13, fontweight='bold', pad=12, color=INK)
    ax.grid(axis='y', color=LINE, lw=.8)


def save(fig, folder, name):
    fig.savefig(folder/name, dpi=200, facecolor='white')
    plt.close(fig)


def pilot(folder):
    info = json.loads((folder/'findings.json').read_text())
    loads = rows(folder, 'depth_audit.csv')
    pairs = rows(folder, 'paired_response.csv')
    kg = {(r['name'], r['cycle']): float(r['scale_kg']) for r in loads}
    fig, axes = plt.subplots(1, 2, figsize=(11.2, 4))
    fig.subplots_adjust(left=.065, right=.982, top=.82, bottom=.19, wspace=.28)
    a, b = axes
    title(a, 'A   同形首斗的料仓净增量  /  kg')
    for i, (key, label, color) in enumerate((('sand', '砂料', TEAL), ('gravel', '碎石', RUST))):
        x = np.arange(1, len(pairs)+1)
        y = np.asarray([kg[(r[key], '1')] for r in pairs])
        if i == 0:
            sand = y
        else:
            a.vlines(x, y, sand, color='#9eabb7', lw=1.6)
        a.scatter(x, y, s=41, color=color, label=label, zorder=3)
    a.set_xticks(x)
    a.set_xlabel('配对场景编号')
    a.set_ylim(840, 1000)
    a.legend(loc='upper center', ncol=2, borderaxespad=0, handletextpad=.3)
    title(b, 'B   斗刃沿入口方向的进尺  /  m')
    pos = np.arange(1, len(loads)+1)
    start, end = [np.asarray([float(r[k]) for r in loads]) for k in ('lip_at_breakout_m', 'lip_peak_m')]
    b.vlines(pos, start, end, color='#b2c4c9', lw=1.7)
    b.axhline(1.25, lw=1.1, ls=(0, (3, 3)), c=FADE)
    b.scatter(pos, start, s=21, c=INK, label='发出脱离命令', zorder=3)
    b.scatter(pos, end, s=21, c=RUST, label='最终峰值', zorder=3)
    b.set_xticks([1, 4, 8, 12, 16, 20, 24])
    b.set_yticks([1.20, 1.25, 1.30, 1.35])
    b.set_ylim(1.19, 1.365)
    b.set_xlabel('斗序号，按采集清单排序')
    b.legend(loc='upper center', ncol=2, borderaxespad=0, handletextpad=.25)
    save(fig, folder, 'pilot.png')
    gain = 100*np.asarray(info['relative_rmse_reduction'])
    fig, ax = plt.subplots(figsize=(10.8, 2.9))
    fig.subplots_adjust(left=.065, bottom=.18, top=.81, right=.985)
    pos = np.arange(6)
    title(ax, '相对沿用上一拍测量值，独立空载轨迹的一步预测 RMSE 降幅')
    ax.bar(pos, gain, color=[INK, INK, TEAL, TEAL, RUST, RUST], width=.58)
    for i, val in zip(pos, gain):
        ax.text(i, val+2, f'{val:.1f}%', ha='center', va='bottom', fontsize=11)
    ax.set_ylim(0, 117)
    ax.set_yticks([0, 25, 50, 75, 100], labels=['0', '25%', '50%', '75%', '100%'])
    ax.set_xticks(pos, labels=['车速', '铰接角速度', '举升速度', '翻斗速度', '举升合力', '翻斗力'])
    save(fig, folder, 'empty.png')


def forces(folder):
    loads = rows(folder, 'depth_audit.csv')
    pairs = json.loads((folder/'pilot.json').read_text())['paired']['pairs']
    offsets = [-p['lead_s'] for p in pairs if p['lead_s'] is not None]
    windows, labels = [], []
    for r in loads:
        t = int(r['confirm_tick'])
        with np.load(folder/(r['name']+'.signals.npz'), allow_pickle=False) as p:
            sl = slice(t-200, t+291)
            if not p['valid'][sl, 4:].all():
                raise ValueError('Incomplete contact window in '+r['name'])
            y = p['residual'][sl, 4:]/1000.
            windows.append(np.column_stack((y, p['si'][sl, 97], p['si'][sl, 99])))
            labels.append(r['material'])
    data = np.stack(windows)
    x = np.arange(-196, 291)*.01
    # Backward 50 ms moving average for plotting, never used to build the inputs.
    data = np.lib.stride_tricks.sliding_window_view(data, 5, axis=1).mean(-1)
    fig, axes = plt.subplots(3, 1, sharex=True, figsize=(11.2, 7.3))
    fig.subplots_adjust(top=.926, left=.077, right=.976, bottom=.135, hspace=.48)
    for i, (axis, label) in enumerate(zip(axes, ('A   举升合力残差  /  kN', 'B   翻斗力残差  /  kN',
                                                 'C   斗刃最大进尺与后轴进尺  /  m'))):
        title(axis, label)
        if offsets:
            axis.axvspan(min(offsets), max(offsets), color='#e0e7ec', alpha=.9)
        axis.axvline(0., ls='--', color=FADE, lw=1.1)
        axis.axhline(0., color=FADE, lw=.55)
        axis.set_xlim(x[0], x[-1])
        for j, (kind, legend, color) in enumerate((('sand', '砂料', TEAL), ('gravel', '碎石', RUST))):
            if i < 2:
                y = data[np.asarray(labels) == kind, :, i]
            else:
                legend = ('斗刃最大进尺', '后轴进尺')[j]
                color = [INK, TEAL][j]
                y = data[:, :, i+j]
            q1, middle, q3 = np.percentile(y, [25, 50, 75], 0)
            axis.fill_between(x, q1, q3, color=color, alpha=.16, lw=0)
            axis.plot(x, middle, lw=1.6, color=color, label=legend)
        axis.legend(loc='upper left', bbox_to_anchor=(.0, 1.01), ncol=2,
                    borderaxespad=0, columnspacing=1, handlelength=1.4, handletextpad=.4)
    axes[1].set_yticks([0, 5, 10, 15, 20])
    if offsets:
        axes[0].text(np.mean(offsets), .93, '首斗配对差异', transform=axes[0].get_xaxis_transform(),
                     ha='center', va='top', size=9.5, color=FADE)
    axes[0].text(.04, .94, '确认接触', transform=axes[0].get_xaxis_transform(),
                 ha='left', va='top', size=9.5, color=FADE)
    axes[-1].set_xticks([-1.5, -1., -.5, 0., .5, 1., 1.5, 2., 2.5])
    axes[-1].set_xlabel('相对各斗接触确认的时间  /  s')
    fig.text(.077, .023, '24 斗，按各自传感器事件对齐。实线为中位数，色带为四分位区间。仅展示时做 50 ms 后向均值。', color=FADE)
    save(fig, folder, 'residuals.png')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('folder', type=Path)
    args = parser.parse_args()
    style()
    pilot(args.folder)
    forces(args.folder)
