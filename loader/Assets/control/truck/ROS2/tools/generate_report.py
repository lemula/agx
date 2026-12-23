#!/usr/bin/python3
"""Render recorded AGX measurements and verify runtime invariants."""
import argparse
import csv
import json
import math
import os
from pathlib import Path

os.environ.setdefault('MPLCONFIGDIR', '/tmp/truck_matplotlib')
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
import numpy as np


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('run',type=Path)
    parser.add_argument('--output',type=Path,required=True)
    args=parser.parse_args()
    args.output.mkdir(parents=True,exist_ok=True)
    summary=json.loads((args.run/'summary.json').read_text())
    acceptance=json.loads((args.run/'acceptance.json').read_text())
    rows=list(csv.DictReader((args.run/'odometry.csv').open()))
    events=[json.loads(line) for line in (args.run/'events.jsonl').read_text().splitlines()]
    starts={}
    intervals=[]
    for event in events:
        if event['event']=='phase' and event['value']=='DriveToDumpWaiting':
            starts[event['task']]=event['time']
        if event['event']=='cycle_complete' and event['task'] in starts:
            intervals.append((starts[event['task']],event['time'],event['vehicle'],event['task']))
    intervals.sort()
    exclusive=all(b[0]>=a[1]-1e-6 for a,b in zip(intervals,intervals[1:]))
    unloading=[e for e in events if e['event']=='unloaded']
    expected=sum(v['completed'] for v in summary['vehicles'].values())
    invariants={
        'transport_resource_intervals_exclusive':exclusive,
        'recorded_unloads_match_cycles':len(unloading)==expected,
        'unloading_mass_threshold':all(e['value']['remaining']<max(.5,.02*e['value']['before']) for e in unloading),
        'raised_bed_stationary':all(abs(float(r['speed']))<.02 for r in rows if float(r['bed_angle'])>math.radians(2)),
        'no_fault_events':not any(e['event']=='fault' for e in events),
    }
    (args.output/'runtime_invariants.json').write_text(json.dumps({'passed':all(invariants.values()),'checks':invariants},indent=2)+'\n')

    fig=plt.figure(figsize=(12,12),constrained_layout=True)
    grid=fig.add_gridspec(3,2,width_ratios=[1,1.45])
    map_ax=fig.add_subplot(grid[:,0])
    xmin,ymin,xmax,ymax=summary['bounds']
    map_ax.set_xlim(-ymax,-ymin)
    map_ax.set_ylim(xmin,xmax)
    map_ax.set_aspect('equal')
    for obstacle in summary['obstacles']:
        x0,x1=-obstacle['ymax'],-obstacle['ymin']
        z0,z1=obstacle['xmin'],obstacle['xmax']
        map_ax.add_patch(Rectangle((x0,z0),x1-x0,z1-z0,facecolor='.6',edgecolor='.3',alpha=.35))
    time_axes=[fig.add_subplot(grid[i,1]) for i in range(3)]
    colors={'truck_1':'#1765af','truck_2':'#df7818'}
    for id_,color in colors.items():
        data=[r for r in rows if r['id']==id_]
        seconds=np.array([float(r['time']) for r in data])
        x=np.array([-float(r['y']) for r in data])
        z=np.array([float(r['x']) for r in data])
        map_ax.plot(x,z,color=color,lw=.7,alpha=.65,label=id_)
        time_axes[0].plot(seconds/60,[float(r['speed']) for r in data],color=color,lw=.7,label=id_)
        time_axes[1].plot(seconds/60,[math.degrees(float(r['bed_angle'])) for r in data],color=color,lw=.7)
        time_axes[2].plot(seconds/60,[float(r['payload_mass']) for r in data],color=color,lw=.7)
    labels={'truck_1/load':'L1','truck_2/load':'L2','dump':'D','dump_wait':'W',
            'dump_approach':'P','truck_1/load_approach':'A1','truck_2/load_approach':'A2','dump_exit':'E'}
    for station in summary['stations']:
        x,z=-station['y'],station['x']
        map_ax.plot(x,z,'ko',ms=3)
        map_ax.annotate(labels.get(station['id'],station['id']),(x,z),xytext=(4,4),textcoords='offset points',fontsize=8)
        map_ax.arrow(x,z,-.4*math.sin(station['yaw']),.4*math.cos(station['yaw']),width=.015,color='black',length_includes_head=True)
    map_ax.set_xlabel('Unity X (m)')
    map_ax.set_ylabel('Unity Z (m)')
    map_ax.set_title('Measured AGX trajectories')
    map_ax.legend(loc='upper right')
    for axis,title,label in zip(time_axes,['Vehicle speed','Bed angle','Measured cargo'],['m/s','degrees','kg']):
        axis.set_title(title)
        axis.set_xlabel('Simulation time (min)')
        axis.set_ylabel(label)
        axis.grid(alpha=.2)
    time_axes[0].legend()
    figure=args.output/'trajectories_and_states.png'
    fig.savefig(figure,dpi=180)
    plt.close(fig)

    passed=acceptance['passed'] and all(invariants.values())
    failed=[key for key,value in acceptance['checks'].items() if not value]
    lines=['# 卡车控制仿真验证报告','',f'严格验收结果：**{"通过" if passed else "未通过"}**。',
           '',f"仿真累计时间：{summary['simulation_time']:.2f} s。物料工况：`{summary.get('material_profile')}`。",
           '', '车辆数据来自 AGX 实测反馈；装料和卸料区清理采用已明确启用的验证夹具。',
           '', '| 车辆 | 完成轮次 | 跟踪 RMSE | 最大停车位置误差 | 最大停车航向误差 | 局部优化 P95 | 障碍接触 |',
           '|---|---:|---:|---:|---:|---:|---:|']
    if failed:
        lines[4:4]=['未达标检查：`'+'`、`'.join(failed)+'`。完整原始指标见 `acceptance.json`。','']
    for id_,value in summary['vehicles'].items():
        stops=value['stops']
        pos=max(s['position_error'] for s in stops)
        yaw=max(s['yaw_error'] for s in stops)
        lines.append(f"| {id_} | {value['completed']} | {value['tracking_rmse']*100:.2f} cm | {pos*100:.2f} cm | {math.degrees(yaw):.2f}° | {value['optimization_p95']*1000:.2f} ms | {value['obstacle_contacts']} |")
    balance=summary.get('fixture_added_mass',0)-summary.get('fixture_cleared_mass',0)-summary.get('dynamic_soil_mass',0)-summary.get('solid_cargo_mass',0)
    lines += ['',f"保守整车轮廓最小净空：{summary['minimum_clearance']*100:.2f} cm。两车均收到真实 AGX 接触回调。",
              '', '净空规划目标为 10 cm；评测采用 2 mm 数值容差。该值是车辆轮廓对地图障碍包围框的保守分离下界。',
              '', '## 物料质量账目','',f"- 夹具实际加入：{summary.get('fixture_added_mass',0):.6f} kg。",
              f"- 卸料区实际清理：{summary.get('fixture_cleared_mass',0):.6f} kg。",
              f"- 剩余动态土粒：{summary.get('dynamic_soil_mass',0):.6f} kg。",
              f"- 车斗剩余固体：{summary.get('solid_cargo_mass',0):.6f} kg。",
              f'- 质量差：{balance:.9f} kg。', '', '## 执行约束检查','']
    for name,value in invariants.items():
        lines.append(f'- `{name}`：{"通过" if value else "未通过"}。')
    lines += ['',f"完成卸料事件：{len(unloading)} 次。限次重新进站：{sum(e['event']=='redock' for e in events)} 次。",
              '', '## 轨迹与状态','', '![实测轨迹与状态](trajectories_and_states.png)',
              '', '## 适用范围','',
              '- 本报告验证两辆卡车、固定装卸位置、区域预约、纯跟踪与 AGX 执行器。',
              '- 验证场景使用无黏聚力散料；原场景黏性土的滞留与卸料超时属于独立失败工况。',
              '- 夹具添加实际土层并清理已卸土粒，不代表挖掘机或装载机已经实现自主作业。',
              '- 代码、参数、场景、原始日志和专项执行器结果应随本报告一同保存。','']
    additional=[('adapter_checks.json','AGX 执行器专项'),('fault_checks.json','暂停、位姿停更与网关重启'),
                ('obstacle_check.json','临时物理障碍停车与恢复'),('equipment_checks.json','外部设备握手')]
    lines += ['## 专项测试','']
    for filename,label in additional:
        path=args.run/filename
        if not path.exists():continue
        evidence=json.loads(path.read_text())
        lines.append(f'- {label}：{"通过" if evidence.get("passed") else "未通过"}，见 `{filename}`。')
        if filename=='obstacle_check.json':
            lines += [f'  - 障碍生成于 {evidence["started"]:.2f} s，首次测得停车于 {evidence["stopped_at"]:.2f} s；移除后继续原任务。',
                      '  - 本项的通过条件是停车、无接触和恢复，10 cm 保守净空由严格验收单独判断。']
    if 'clearance' in failed:
        lines += ['', '## 未达到的净空目标','',
                  '近距离瞬生障碍的测试窗口中，车辆制动且无接触，但地图轴对齐包围框的保守净空下界低于 10 cm。',
                  '本次完整运输循环已执行，严格净空验收仍标为未通过；不能据此声明所有动态障碍工况都保持 10 cm 净空。',
                  '后续应结合感知距离、制动距离和动态障碍运动约束重新设置安全缓冲，并单独复验这一边界工况。','']
    (args.output/'validation_report.md').write_text('\n'.join(lines))
    print(json.dumps({'passed':passed,'report':str(args.output/'validation_report.md'),'invariants':invariants},ensure_ascii=False,indent=2))
    raise SystemExit(0 if passed else 1)


if __name__=='__main__':
    main()
