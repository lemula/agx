"""Reconstruct paired pile toe profiles from a YARD_CAPTURE=1 dispatch."""
import argparse
import base64
import csv
from itertools import groupby
import json
from math import atan, degrees
from pathlib import Path
import sys

import matplotlib
matplotlib.use('Agg')
from matplotlib import pyplot as plt
from matplotlib.lines import Line2D
import numpy as np

# Allow standalone replay without an installed ROS workspace.
sys.path.insert(0, str(Path(__file__).resolve().parents[1]/'ROS2/src/shantui_perception'))
from shantui_perception.face import measure_face


BAYS = {'S01': (-12.3, '碎石'), 'S02': (0., '干砂')}
GRID = np.arange(-20, 21)/5


def profile(trace, row, tick, following=None):
    packet = json.loads(trace.with_name(f'{trace.stem}_frame_{tick}.json').read_text())
    if packet['tick'] != tick:
        raise ValueError(f'Mismatched lidar packet at tick {tick}')
    points = np.frombuffer(base64.b64decode(packet['cloud'], validate=True), '<f4').reshape(-1, 3)
    # Seal triggers the post-cut exposure on the following physics tick.
    # Interpolate the stationary rear-axle estimate between logged poses.
    def pose(r):
        return np.array([float(r[key]) for key in ('est_x', 'est_y', 'est_yaw')])

    position = pose(row)
    if following is not None:
        span = int(following['tick']) - int(row['tick'])
        if not 1 <= span <= 5 or following['source'] != row['source']:
            raise ValueError('Missing pose at the post-cut survey')
        position += (pose(following)-position)/span
    center = BAYS[row['source']][0]
    depths = np.full(len(GRID), np.nan)  # Matplotlib breaks lines at missing cells.
    for x, toe, _, _ in measure_face(points, position, center):
        depths[round((x-center)*5) + 20] = toe
    return depths


def read_pairs(trace):
    pairs = []
    with trace.open(newline='') as stream:
        reader = csv.DictReader(stream)
        for _, rows in groupby(reader, key=lambda r: r['cycle']):
            before = after = None
            for row in rows:
                if row['stage'] == 'Approach' and before is None:
                    before = row
                if row['stage'] == 'Seal':
                    after = row
                    break
            following = next(rows, None)
            if after is None or following is None:
                continue  # A running or interrupted trial can end before Seal.
            tick = int(before['tick'])
            if tick != int(before['face_tick']) or before['source'] != after['source']:
                raise ValueError(f'Inconsistent pre-cut survey at tick {tick}')
            seal_tick = int(after['tick'])+1
            pairs.append((before, seal_tick, profile(trace, before, tick),
                          profile(trace, after, seal_tick, following)))
    if not pairs:
        raise ValueError('No paired Approach and Seal exposures in trace')
    return pairs


def plot(trace, output):
    pairs = read_pairs(trace)
    navy, grey, orange, teal, purple = '#122d42', '#516573', '#c56210', '#007e77', '#7044a5'
    plt.rcParams.update({'font.family': ['Noto Sans CJK JP', 'DejaVu Sans'],
                         'axes.unicode_minus': False, 'text.color': navy,
                         'axes.labelcolor': grey, 'xtick.color': grey, 'ytick.color': grey})
    height = 1.47 + 1.95*len(pairs)
    fig = plt.figure(figsize=(13, height), facecolor='white')
    fig.text(.048, 1-.40/height, '山推装载机    /    每斗入铲前后的料堆坡脚', fontsize=19, weight='bold')
    fig.text(.048, 1-.73/height, '激光雷达点云重建    ·    沿料堆宽度每 0.2 m 取一列，缺测处留空',
             fontsize=10.5, color=grey)
    fig.legend(handles=[Line2D([], [], color=orange, ls='--', label='铲前'),
                        Line2D([], [], color=teal, lw=2.2, label='铲后'),
                        Line2D([], [], color=purple, marker='D', ls='', label='入铲目标')],
               loc='upper right', bbox_to_anchor=(.96, 1-.12/height), ncol=3, frameon=False, fontsize=11)
    fig.text(.953, 1-.73/height, f'共 {len(pairs)} 组铲前、铲后扫描    ·    +Z 指向料堆内部',
             ha='right', fontsize=10.5, color=grey)
    limits = np.concatenate([np.r_[p, q, float(r['entry_y'])] for r, _, p, q in pairs])
    lo, hi = np.floor((np.nanmin(limits)-.08)*5)/5, np.ceil((np.nanmax(limits)+.08)*5)/5
    history = {}
    for i, (r, seal_tick, pre, post) in enumerate(pairs):
        bottom = 1-(2.49+1.95*i)/height
        ax = fig.add_axes([.084, bottom, .55, 1.46/height])
        ax.set_facecolor('#f3f7f8')
        ax.spines[:].set_visible(False)
        ax.set(xlim=(-4.1, 4.1), ylim=(lo, hi), ylabel='坡脚 Z  (m)')
        ax.set_xticks(range(-4, 5))
        ax.yaxis.set_major_locator(matplotlib.ticker.MaxNLocator(5))
        ax.tick_params(length=0, pad=5, labelsize=9)
        ax.set_axisbelow(True)
        ax.grid(color='white', lw=1.2)
        if i == len(pairs)-1:
            ax.set_xlabel('相对货舱中线的横向距离  (m)')
        source = r['source']
        center, material = BAYS[source]
        x, z = float(r['entry_x']), float(r['entry_y'])
        xx = x-center
        ax.fill_between(GRID, pre, post, where=post > pre, color=teal, alpha=.14)
        ax.plot(GRID, post, '.-', color=teal, lw=2., ms=5.)
        ax.plot(GRID, pre, '.--', color=orange, lw=1.45, ms=4.)
        ax.axvline(xx, color=purple, ls=':', lw=1.3)
        ax.plot(xx, z, marker='D', color=purple, ms=8, mec='white', mew=1., zorder=5)

        # Mark only a return to an earlier cut in the same bay, never infer
        # delivery or overall mission success from these survey frames.
        previous = next((n for n, old_x in reversed(history.get(source, []))
                         if abs(old_x-x) <= .5), None)
        history.setdefault(source, []).append((r['cycle'], x))
        tag = f"第 {r['cycle']} 斗     {source}  {material}"
        if previous:
            tag += f'     复铲第 {previous} 斗附近'
        yaw, grade = degrees(float(r['entry_yaw'])), degrees(atan(float(r['face_slope'])))
        info = [(1.21, tag, 12, purple if previous else navy),
                (.89, f'目标 X / Z    {x:.3f} / {z:.3f} m', 10.5, navy),
                (.59, f'目标航向    {yaw:.2f}°      局部坡角    {grade:.1f}°', 10.5, navy),
                (.29, f"转斗电缸目标行程    {float(r['entry_curl'])*1000:.2f} mm", 10.5, navy),
                (.01, f"采样时刻    {int(r['tick'])/100:.2f} s    →    {seal_tick/100:.2f} s", 9.5, grey)]
        for dy, text, size, color in info:
            fig.text(.675, bottom+dy/height, text, fontsize=size, color=color,
                     weight='bold' if dy > 1. else 'normal')
    fig.text(.048, .19/height, '目标坐标使用全局地图，航向从 +X 轴起算。复铲指同舱两次目标横向间距不超过 0.5 m。此图仅展示取料，不判定卸料结果。',
             fontsize=9.5, color=grey)
    fig.savefig(output, dpi=135)
    plt.close(fig)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('trace', type=Path)
    parser.add_argument('output', type=Path)
    args = parser.parse_args()
    plot(args.trace, args.output)
