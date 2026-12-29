"""Audit ShantuiIndoor S02 → H03 CSVs and print comparable Markdown tables.

Usage: python3 compare_localization.py walls.csv amcl.csv lio_ndt.csv
No ROS graph or algorithms are loaded. Unity truth is read only for scoring.
"""
import argparse
import csv
from pathlib import Path

import numpy as np


INTEGERS = ('tick cycle scan_tick inliers delivered hits traffic_hits moving agx_active '
            'probe_contacts detour replans waiting sensor_seed solves').split()
FLOATS = 'x y yaw est_x est_y est_yaw truth_x truth_y scale_kg inside_kg delta_kg match_m'.split()


def read(path):
    with path.open(encoding='utf-8-sig', newline='') as fp:
        reader = csv.DictReader(fp, strict=True)
        header = reader.fieldnames or []
        if len(header) != len(set(header)):
            raise ValueError('存在重复列')
        missing = set(['stage']+INTEGERS+FLOATS)-set(header)
        if missing:
            raise ValueError('缺少字段 ' + ', '.join(sorted(missing)))
        rows = list(reader)
    if not rows or any(None in r or None in r.values() or not r['stage'] for r in rows):
        raise ValueError('日志为空，或存在缺失、错位的采样值')
    data = {'stage': np.asarray([r['stage'] for r in rows])}
    for name in INTEGERS+FLOATS:
        a = np.asarray([r[name] for r in rows], dtype=float)
        if not np.isfinite(a).all() or name in INTEGERS and not np.equal(a, np.rint(a)).all():
            raise ValueError(f'{name} 包含无效数据')
        data[name] = a
    return data


def summarize(path):
    d = read(path)
    problems = []

    def check(ok, error):
        if not np.all(ok):
            problems.append(error)

    t, phase, cycle = d['tick'], d['stage'], d['cycle']
    dt = np.diff(t)
    check(t[0] == 0 and np.all((0 < dt) & (dt <= 5)), '仿真时序不完整')
    check(phase[-1] == 'Complete' and not np.isin(phase[:-1], ['Complete', 'Full', 'Fault']).any(),
          '终态或中途异常，末态为 '+phase[-1])
    check(np.array_equal(np.unique(cycle), [1, 2, 3]) and np.all(np.diff(cycle) >= 0),
          '作业周期不连续')
    receipts = np.flatnonzero(np.diff(d['delivered']))+1
    check(d['delivered'][0] == 0 and np.array_equal(d['delivered'][receipts], [1, 2, 3])
          and np.array_equal(cycle[receipts], [1, 2, 3]) and np.all(d['delta_kg'][receipts] > 0),
          '未逐斗完成三次正质量交付')
    check((d['hits'] == 0) & (d['traffic_hits'] == 0) & (d['probe_contacts'] == 0),
          '存在结构、托盘或探针接触')
    check(np.isin(d['moving'], [0, 1]) & (d['moving'] == d['agx_active']),
          '动态托盘和 AGX 碰撞启用状态不一致')
    check(np.ptp(d['moving']) == np.ptp(d['sensor_seed']) == 0, '交通状态或传感器种子改变')
    check((d['inliers'] > 0) & (d['match_m'] >= 0), '缺少配准证据')
    scan = d['scan_tick']
    age = t-scan
    check(scan[0] == 0 and np.all((age >= 0) & (age <= 15))
          and np.all((np.diff(scan) >= 0) & (np.diff(scan) <= 15)), '扫描过期或时序异常')
    check(np.isin(d['detour'], [0, 1]) & np.isin(d['waiting'], [0, 1]), '绕行或等待状态异常')
    check(d['replans'][0] >= 0 and np.all(np.diff(d['replans']) >= 0), '重规划计数异常')

    # Compare against recorded truth, independent of the tracker's own reference error.
    planar = np.hypot(d['est_x']-d['x'], d['est_y']-d['y'])*1000
    yaw = np.abs(np.rad2deg((d['est_yaw']-d['yaw']+np.pi) % (2*np.pi)-np.pi))
    rmse = lambda a: np.sqrt(np.mean(a*a))
    # Existing check_indoor.py pose gates apply even when a backend uses more than 720 points.
    check(rmse(planar) <= 50 and planar.max() <= 150 and yaw.max() <= 2,
          '超出定位门槛，位置 RMSE 50 mm、峰值 150 mm、航向峰值 2°')
    net = d['scale_kg'][-1]-d['scale_kg'][0]
    particles = d['inside_kg'][-1]-d['inside_kg'][0]
    check(min(net, particles) > 0 and abs(net-particles) <= max(25., .05*net),
          '料斗增重与颗粒净增量不符')
    tips = []
    for n in (1, 2, 3):
        here = cycle == n
        dock = np.flatnonzero(here & (phase == 'Dock'))
        tip = np.flatnonzero(here & (phase == 'Tip'))
        verify = np.flatnonzero(here & (phase == 'Verify'))
        if not (len(dock) and len(tip) and len(verify) and dock[-1] < tip[0] < verify[0]):
            problems.append(f'第 {n} 斗靠斗、倾倒或称重序列缺失')
            continue
        i = tip[0]
        tips.append(i)
        check(d['solves'][i]-d['solves'][dock[0]] >= 30, f'第 {n} 斗缺少靠斗 LPV-MPC 求解')
        check(d['scale_kg'][verify[-1]] > d['scale_kg'][i] and
              d['inside_kg'][verify[-1]] > d['inside_kg'][i], f'第 {n} 斗未测得增重')
    # H03 corridor and tip geometry refer to the physical rear axle.
    lateral = np.abs(d['y']+7.80)*1000
    heading = np.abs(np.rad2deg((d['yaw']+np.pi) % (2*np.pi)-np.pi))
    check((lateral[tips] < 100) & (heading[tips] <= 3), '倾倒起点超出 H03 对准门槛')
    corridor = np.flatnonzero(phase == 'Dock')
    dock_max = (f'{lateral[corridor].max():.2f} / {heading[corridor].max():.4f}'
                if len(corridor) else '—')
    tip_max = (f'{lateral[tips].max():.2f} / {heading[tips].max():.4f}' if len(tips) == 3 else '—')
    episodes = lambda k: np.count_nonzero(np.diff(d[k], prepend=0) > 0)
    wait = dt @ d['waiting'][:-1]/100
    label = path.stem.replace('|', r'\|')
    estimate = [label, f'{len(t)}', f'{d["inliers"].min():.0f}', f'{age.max()*10:.0f}',
                f'{rmse(planar):.3f}', f'{np.percentile(planar, 95):.3f}', f'{planar.max():.3f}',
                f'{rmse(yaw):.5f}', f'{np.percentile(yaw, 95):.5f}', f'{yaw.max():.5f}']
    job = [label, '未通过' if problems else '通过', f'{t[-1]/100:.2f}', f'{d["delivered"][-1]:.0f}',
           f'{net:.2f}', f'{particles:.2f}', f'{episodes("detour")} / {d["replans"].max():.0f}',
           f'{episodes("waiting")} / {wait:.2f}', dock_max, tip_max]
    # In ShantuiIndoor the one-way and return trajectories start at different x.
    traffic = (d['truth_x'][0], d['truth_y'][0]) if d['moving'][0] else None
    return estimate, job, problems, (d['sensor_seed'][0], traffic)


def table(header, rows):
    print('| ' + ' | '.join(header) + ' |')
    print('|---' + '|---:'*(len(header)-1) + '|')
    for row in rows:
        print('| ' + ' | '.join(row) + ' |')
    print()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('logs', nargs='+', type=Path)
    args = parser.parse_args()
    estimates, jobs, warnings, settings = [], [], [], set()
    for path in args.logs:
        try:
            estimate, job, problems, setting = summarize(path)
        except (OSError, ValueError, csv.Error) as error:
            warnings.append(f'{path.name} 无法评估，{error}')
            continue
        settings.add(setting)
        estimates.append(estimate)
        jobs.append(job)
        warnings.extend(f'{path.name} {message}' for message in problems)
    if estimates:
        table(['日志', '行数', '最少内点', '最大扫描龄期 ms', '位置 RMSE mm', '位置 P95 mm',
               '位置峰值 mm', '航向 RMSE °', '航向 P95 °', '航向峰值 °'], estimates)
        table(['日志', '验收', '用时 s', '交付斗数', '秤净增 kg', '颗粒净增 kg', '绕行段 / 重规划次',
               '等待次 / s', '靠斗峰值 mm / °', '倾倒起点峰值 mm / °'], jobs)
        print('定位误差按记录行统计，航向取最短角差。靠斗与倾倒两列为真值后桥相对 H03 '
              '中心线的最大横距与最大航向偏差。等待时间按相邻记录之间的状态持续时长累计。')
        if len(settings) > 1:
            warnings.append('传感器种子或动态托盘初始条件不同，不能作为同条件对比')
    for message in warnings:
        print(f'\n> **警告**　{message}')
    return int(bool(warnings))


if __name__ == '__main__':
    raise SystemExit(main())
