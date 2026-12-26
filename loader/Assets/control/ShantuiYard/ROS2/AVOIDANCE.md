# 铰接式装载机的局部规划与动态避障

## 运行与切换

在 `Assets/control/ShantuiYard` 运行 `bash ROS2/test.sh`。已有安装目录也需重建，确保使用带航向权重选项的求解器和新版控制逻辑。然后用 Unity 2022.3.62f3 打开 **Tools → Shantui Yard → Open indoor perception**，切到 Game 点击 Play。需要可用的图形设备、AGX 及[室内感知环境](INDOOR.md)。

在场景中选中 `S02 to H03 | ROS 2 driver`，在 Play 前设置 **Indoor Rig**。只选用一种试验。左上角显示当前阶段、已完成斗数和 LPV-MPC 求解次数。下方的 GLOBAL、DETOUR 和 YIELD 分别表示沿全局路径、跟踪替代路线和等待。Replans 是累计换线次数。Track 和 V 显示首个跟踪目标的位置及速度，规划器会检查全部目标。

| Cross Traffic | Return Traffic | 批处理环境变量 | 工况 |
| --- | --- | --- | --- |
| 开 | 开 | `YARD_TRAFFIC=return` | 默认，托盘先静止，车辆倒车时开始横穿，之后从另一侧返回 |
| 开 | 关 | `YARD_TRAFFIC=1` | 托盘从场景启动时单向横穿 |
| 关 | 任意 | `YARD_TRAFFIC=0` | 清空通道，复测原传感器场景 |

**Block Route** 或 **Wrong Tag** 优先级更高，启用后取消正常往来交通，用于试验近距离停车或拒绝错误工位。手动 STOP 和故障锁存都需要退出 Play，恢复前应检查原因。

## 数据与模块

每个传感器周期仅传输车载观测及车辆反馈。托盘的运动脚本、世界坐标和速度设定只在 Unity 仿真端。横穿托盘长宽均为 1.10 m，高 1.60 m。[IndoorRig](../Runtime/IndoorRig.cs) 在首次采样前添加运动学刚体和 AGX 实体碰撞盒，取 Unity 激光盒的世界尺寸计算半长。每步以 10 ms 后的目标位置给定刚体速度，由 AGX 积分带动激光盒和渲染模型。AGX 接触求解会对装载机施力，托盘保持规定运动，不模拟托盘被撞飞或倾翻。车辆接触时锁存计数并停止作业。每 50 ms 或更密的真值采样另用于检查几何间距及两套碰撞盒的平面中心是否重合。

| 功能包 | 实现和替换入口 |
| --- | --- |
| shantui_perception | [Obstacles.update](src/shantui_perception/shantui_perception/obstacles.py) 只处理后轴局部点云、帧号与定位。可换成自定义检测器与跟踪器。 |
| shantui_interfaces | [ObstacleTrack](src/shantui_interfaces/msg/ObstacleTrack.msg) 记录地图平面中心、速度和包围半径。[YardState](src/shantui_interfaces/msg/YardState.msg) 携带测量时刻和目标数组。[YardCommand](src/shantui_interfaces/msg/YardCommand.msg) 增加 detour、waiting、replans。 |
| shantui_planning | [全局规划](src/shantui_planning/shantui_planning/__init__.py) 提供固定目标的两段 V 形路径。[LocalPlanner](src/shantui_planning/shantui_planning/local.py) 维护当前选择。用 `LocalPlanner(generate=...)` 替换候选生成器，或用 `Mission(indoor=True, local=...)` 注入完整策略。 |
| shantui_lpv | [Tracker](src/shantui_lpv/shantui_lpv/__init__.py) 从切换点跟踪新 Leg，输出有符号车速和铰接角速度。预测为 10 步，每步 0.2 s。反馈 100 Hz，常规求解 5 Hz，前进末段和靠斗进退求解 20 Hz。 |
| shantui_scoop | 铲装、电缸和载荷控制保持独立，作业区内不插入侧向绕行动作。 |
| shantui_yard | [Fusion](src/shantui_yard/shantui_yard/fusion.py) 决定数据有效性和紧急停车。[Mission](src/shantui_yard/shantui_yard/mission.py) 在运输阶段协调全局路径、局部选择与 LPV-MPC。[Controller](src/shantui_yard/shantui_yard/node.py) 统一发布命令与可视化路径。 |

感知、规划和跟踪均可脱离 Unity 测试。保留六个功能包。室内仿真由原有三个 ROS 2 节点在同一进程锁步运行，不需要额外启动规划进程。

## 从点云到动作

1. **检测与跟踪**。10 Hz 点云经过姿态变换，提取厂房已测通道内离地 0.145–3.78 m 的点，投影到 0.2 m 栅格聚类。根据可见立面及最小托盘尺寸估计中心和半径。利用恒速预测做一对一近邻关联，最近 0.8 s 回归速度。短时失测时外推并放大半径，超过 0.6 s 失效。原始点云的近场停车检查独立运行。
2. **预测冲突**。每次收到新障碍帧，检查当前运输段及换向后的下一段。以约 0.10 m 弧长间隔采样，依据当前速度、加减速和换向停留时间估计未来 11 s 内的车辆姿态。后轴坐标下检查后架纵向 [−2.10, 1.76] m、铰点坐标下前架和铲斗纵向 [−0.28, 3.76] m，半宽 1.48 m，两个矩形相对转角为实车模型的铰接角。目标圆外额外预留 0.23 m 加 0.035 m/s 乘预测时长的余量。
3. **生成绕行段**。当预计余量为负时，倒车阶段在当前可衔接的位置搜索转角分配和铰接峰值。候选使用铰接车运动学积分生成，保留相同的起止工位、直线段和零速换向。从中排除转向空间不足、剩余余量不足、接续距离超过 2.3 cm 或衔接航向及铰接角不连续的分支。规划器综合评估间距、换向点偏移及长度，沿用安全的已选路径并逐帧复核。
4. **重新并线**。在满足预测间距后，局部分支至少保留 1.10 m 的末端直线，短于 2.40 m 会增加代价。对接直线重合、铰接参考接近零且剩余距离超过 0.25 m 时，还要检查实测后轴距原线采样点不足 9 cm，航向差小于 0.035 rad，铰接角绝对值小于 0.045 rad。满足条件才重新跟踪原路径。离线检查另要求实际后轴稳定回到原路线 10 cm 内，并继续行驶至少 0.25 m、0.5 s。
5. **让行与保护**。转弯后无法从当前位置平滑切换、前进段遇新障碍或全部候选不安全时，输出零速、零铰接角速度，保持电缸位置。连续三帧安全且车速低于 0.025 m/s 才从当前位置继续。持续阻塞超过 8 s、检测到原始点云侵入近场或感知失效会触发故障停车。禁止用普通让行状态覆盖故障。

铲完即退会改变出舱时刻。倒车绕行分支的铰接参考仍小于 0.001 rad（绝对值）、预测余量低于 0.10 m 时，提前搜索更宽的共用直线分支，应对横穿目标的初始速度估计变化。替代分支至少有 0.16 m 预测余量。选路代价对净空的奖励上限从 0.80 m 增至 1.60 m，为托盘刚起步时速度估计的变化预留距离。搜索无果但原路线余量仍非负时沿用原分支。余量为负时仍按上述让行逻辑处理，近场急停独立生效。

## H03 靠斗与停车

驶向 S02 或 H03 的前进弯道上，若剩余距离大于 2.4 m 且横向偏差超过 0.10 m，LPV-MPC 以至少 0.80 m/s 生成参考轨迹预览。这样即使车辆减速，预测窗口仍可覆盖前方弯道。该值仅用于预测，实际车速仍可降至零。

1. 前进末段按 0.52 m/s² 的制动减速度生成预览，倒车保留 0.78 m/s²，障碍预测也采用相应减速度。前进最后 2.4 m 提高求解频率，航向代价取原来的 3 倍。倒车换向前的最后 2.4 m 若横向误差超过 0.10 m，也切换到该航向代价和 20 Hz 求解，保持倒车制动包络与停稳要求。靠斗直线进退采用 4 倍航向代价，限速 0.49 m/s，铰接目标范围 ±0.04 rad，速率上限 0.08 rad/s。铲取直线的跟踪权重保持原值。
2. 换向和需要停车的工况在剩余路径短于 2.5 cm 时制动并回正。发生后溜时，剩余距离达到 4.5 cm 才允许恢复跟踪。轮速为零仍可能侧滑。只有连续 26 帧估速绝对值低于 0.025 m/s、铰接角绝对值低于 0.009 rad，且位置变化范围的对角线小于 5 mm、航向变化范围小于 0.002 rad，才确认停稳。100 Hz 下该窗口跨度为 250 ms。正常前进的最后 0.70 m 以 0.45 m/s 交接。托盘碰撞预测也按该速度包络计算抵达时间。
3. 在前进末段预举。默认力反馈模式进入靠斗直线前检查后轴相对交接点 (7, −7.8) m 的纵向和横向偏差，分别不超过 8 和 9 cm。航向、铰接角绝对值分别不超过 0.03、0.01 rad。用当前车头方向估算后轴驶到卸料线时的横差，要求 `|y + 7.8 + (8.70 − x) sin(yaw)| ≤ 0.065 m`。这是小角度近似，只用作直线对接许可。OBF 模式沿用其载荷偏差阈值，见 [Mission._aligned](src/shantui_yard/shantui_yard/mission.py)。
4. 默认力反馈模式靠斗保留 0.09 rad 航向、0.18 m 横差、0.07 rad 铰接角的保护。越过斗沿后继续倒车降臂。翻斗前和退到称重位时用 30 帧速度和位姿判停。开始翻斗还须满足举升与收斗到位、航向误差不超过 3°、横差不超过 10 cm、料斗有余量。参见[行驶与动臂协同](README.md#行驶与动臂协同)。
5. 室内干砂切入进尺上限从 1.31 m 调至 1.25 m，给转运中的干砂留出余量。通用铲装律仍默认 1.39 m。称重、物料收支和碰撞验收标准不变。调节入口为 `Scoop(max_advance=...)`，具体工况在 Mission 的默认铲装工厂中选择。

## 批量复测

在未被编辑器占用、已配置 AGX 和图形设备的 Unity 工程根目录运行。每轮重新启动场景，轮内的三斗连续作业，共用砂堆与料斗。不要传入 `-nographics` 或 `-quit`。默认激光噪声种子为 1173。改变种子会改变测距扰动，不会改变车辆或托盘的起始坐标。

```bash
set -e
yard=Assets/control/ShantuiYard
bash "$yard/ROS2/test.sh"
export UNITY="$HOME/Unity/Hub/Editor/2022.3.62f3/Editor/Unity"
export YARD_INDOOR=1
out="$PWD/Library/ShantuiYard/repeat_$(date +%Y%m%d_%H%M%S)"
mkdir -p "$out"
run_yard_trial() {
    local name=$1
    shift
    env YARD_OUTPUT="$out/$name" "$@" "$UNITY" -batchmode -noaudio -projectPath "$PWD" \
        -executeMethod ShantuiYard.Editor.YardTrial.Run -logFile "$out/$name.log"
}
run_yard_trial docking_probe YARD_TRAFFIC=1 YARD_PROBE=1
run_yard_trial docking_stop YARD_CRATE=1 YARD_CONTACT=1
for i in 1 2 3; do
    run_yard_trial "docking_run$i" YARD_TRAFFIC=return YARD_SENSOR_SEED=$((1172+i)) YARD_CAPTURE=1
done
python3 -B "$yard/Python/check_docking.py" --rolling "$out"/docking_run*.csv \
    --probe "$out/docking_probe.csv" --contact "$out/docking_stop" --output "$out/docking.json"
python3 -B "$yard/Python/check_coordination.py" --rolling "$out"/docking_run*.csv --output "$out/coordination.json"
```

可选 `YARD_CLIP=1` 将第一斗至进入 Verify 前的观察相机图像按仿真时间每 50 ms 输出为一张 1280 × 720 JPEG。用独立输出目录保存，按 20 fps 播放。此选项仅用于批处理演示，不改变车载相机、点云、控制周期或 AGX 步长。

两项物理测试均独立于正常作业。第一项发射 AGX 动态球，记录运动学托盘的接触力和球速变化。第二项在 `Block Route` 触发停车后继续仿真 130 步，记录制动间距。确认车辆已停稳且无接触后，批处理夹具才驱动托盘以 0.30 m/s 移向装载机，首次接触立即结束，核对接触计数和求解后法向力。控制器在此期间始终保持停车。此项试验的主记录应以 Fault 结束，单独的 `_contact.csv` 记录有意触碰过程。正常三斗任务要求全程无接触。

在 ShantuiYard 目录执行 `python3 -B Python/check_docking.py` 可复核随附的[独立复测记录](../Reports/docking.json)。验收调用已有的三斗收支、传感器、绕行与回归检查，再核对 AGX 刚体、车体接触、真实停稳和卸料姿态。控制器使用每个反馈周期的测量值，离线脚本只检查实际记录到的采样点。

## 查看 ROS 2 数据

在 ROS2 目录另开终端，加载环境后查询当次仿真命名空间。每个仿真进程的编号独立。

```bash
source env.sh
export ROS_DOMAIN_ID=84 ROS_AUTOMATIC_DISCOVERY_RANGE=LOCALHOST
ros2 topic list --no-daemon | grep -E '/(global_path|local_path|state|command)$'
```

在 RViz 中设置固定坐标系为 `map`，添加两个 Path 显示项，选用同一个 `/simulation/yard_<进程号>` 下的 `global_path` 与 `local_path`。独立入口对应 `/shantui`。有订阅时在状态变化及每秒定期发布 `nav_msgs/Path`，显示本次两段运输的几何参考，采样间距约 0.3 m。等待时清空局部路径，运输结束清空两条路径。倒车时姿态仍指向车头。实际控制使用厘米级弧长采样、行驶方向及铰接角，显示话题不参与闭环。

## 适用范围

适用于已知工位之间有可行换向空间的通道。默认的障碍筛选区域为 X ∈ (−19,12) m、Z ∈ (−30,−0.45) m。区域外物体仍可触发原始近场保护。不同场地需要更新地图、障碍区域、传感器外参与车辆包络。当前跟踪器使用轴对齐最小托盘先验，靠近的目标可能合并，急转、加速、遮挡和粉尘会影响预测。无法保证对任意突发目标均能找到绕行路线。狭窄铲取和靠斗阶段保留停车联锁。尚未完成实车延迟、制动、传感器盲区、人员防护与硬件在环验证。
