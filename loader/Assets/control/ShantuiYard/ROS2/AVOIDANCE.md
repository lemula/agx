# 铰接式装载机的局部规划与动态避障

## 运行与切换

在 `Assets/control/ShantuiYard` 运行 `bash ROS2/test.sh`。本次修改了 ROS 2 消息，已有安装目录也需重建。实机或回放端依赖这些消息的功能包应同步重建。然后用 Unity 2022.3.62f3 打开 **Tools → Shantui Yard → Open indoor perception**，切到 Game 点击 Play。需要可用的图形设备、AGX 及[室内感知环境](INDOOR.md)。

在场景中选中 `S02 to H03 | ROS 2 driver`，在 Play 前设置 **Indoor Rig**。只选用一种试验。左上角显示当前阶段、已完成斗数和 LPV-MPC 求解次数。下方的 GLOBAL、DETOUR 和 YIELD 分别表示沿全局路径、跟踪替代路线和等待。Replans 是累计换线次数。Track 和 V 显示首个跟踪目标的位置及速度，规划器会检查全部目标。

| Cross Traffic | Return Traffic | 批处理环境变量 | 工况 |
| --- | --- | --- | --- |
| 开 | 开 | `YARD_TRAFFIC=return` | 默认，托盘先静止，车辆倒车时开始横穿，之后从另一侧返回 |
| 开 | 关 | `YARD_TRAFFIC=1` | 托盘从场景启动时单向横穿 |
| 关 | 任意 | `YARD_TRAFFIC=0` | 清空通道，复测原传感器场景 |

**Block Route** 或 **Wrong Tag** 优先级更高，启用后取消正常往来交通，用于试验近距离停车或拒绝错误工位。手动 STOP 和故障锁存都需要退出 Play，恢复前应检查原因。

## 数据与模块

每个传感器周期仅传输车载观测及车辆反馈。托盘的运动脚本、世界坐标和速度设定只在 Unity 仿真端。横穿托盘是 Unity Physics 射线可见的移动测试物体，使用 1.10 × 1.10 × 1.60 m 箱体。它没有 AGX 触碰响应。间距另从每 50 ms 或更密的场景真值记录计算。AGX 仍负责车体、轮胎、电缸、物料和 H03 称重。

| 功能包 | 实现和替换入口 |
| --- | --- |
| shantui_perception | [Obstacles.update](src/shantui_perception/shantui_perception/obstacles.py) 只处理后轴局部点云、帧号与定位。可换成自定义检测器与跟踪器。 |
| shantui_interfaces | [ObstacleTrack](src/shantui_interfaces/msg/ObstacleTrack.msg) 记录地图平面中心、速度和包围半径。[YardState](src/shantui_interfaces/msg/YardState.msg) 携带测量时刻和目标数组。[YardCommand](src/shantui_interfaces/msg/YardCommand.msg) 增加 detour、waiting、replans。 |
| shantui_planning | [全局规划](src/shantui_planning/shantui_planning/__init__.py) 提供固定目标的两段 V 形路径。[LocalPlanner](src/shantui_planning/shantui_planning/local.py) 维护当前选择。用 `LocalPlanner(generate=...)` 替换候选生成器，或用 `Mission(indoor=True, local=...)` 注入完整策略。 |
| shantui_lpv | [Tracker](src/shantui_lpv/shantui_lpv/__init__.py) 从切换点开始跟踪新 Leg，继续输出有符号车速和铰接角速度。保持原 10 步预测、0.2 s 求解周期、100 Hz 反馈。 |
| shantui_scoop | 铲装、电缸和载荷控制保持独立，作业区内不插入侧向绕行动作。 |
| shantui_yard | [Fusion](src/shantui_yard/shantui_yard/fusion.py) 决定数据有效性和紧急停车。[Mission](src/shantui_yard/shantui_yard/mission.py) 在运输阶段协调全局路径、局部选择与 LPV-MPC。[Controller](src/shantui_yard/shantui_yard/node.py) 统一发布命令与可视化路径。 |

感知、规划和跟踪均可脱离 Unity 测试。保留六个功能包。室内仿真由原有三个 ROS 2 节点在同一进程锁步运行，不需要额外启动规划进程。

## 从点云到动作

1. **检测与跟踪**。10 Hz 点云经过姿态变换，提取厂房已测通道内离地 0.145–3.78 m 的点，投影到 0.2 m 栅格聚类。根据可见立面及最小托盘尺寸估计中心和半径。利用恒速预测做一对一近邻关联，最近 0.8 s 回归速度。短时失测时外推并放大半径，超过 0.6 s 失效。原始点云的近场停车检查独立运行。
2. **预测冲突**。每次收到新障碍帧，检查当前运输段及换向后的下一段。以约 0.10 m 弧长间隔采样，依据当前速度、加减速和换向停留时间估计未来 11 s 内的车辆姿态。后轴坐标下检查后架纵向 [−2.10, 1.76] m、铰点坐标下前架和铲斗纵向 [−0.28, 3.76] m，半宽 1.48 m，两个矩形相对转角为实车模型的铰接角。目标圆外额外预留 0.23 m 加 0.035 m/s 乘预测时长的余量。
3. **生成绕行段**。当预计余量为负时，倒车阶段在当前可衔接的位置搜索转角分配和铰接峰值。候选使用铰接车运动学积分生成，保留相同的起止工位、直线段和零速换向。从中排除转向空间不足、剩余余量不足、接续距离超过 2.3 cm 或衔接航向及铰接角不连续的分支。规划器综合评估间距、换向点偏移及长度，沿用安全的已选路径并逐帧复核。
4. **重新并线**。前进后，当前分支与原参考在对接直线上重合、铰接参考接近零时，将原路径剩余段重新交给 LPV-MPC。保持固定卸料、称重和停车目标。离线检查另要求实际后轴稳定回到原路线 10 cm 内，并继续行驶至少 0.25 m、0.5 s。
5. **让行与保护**。转弯后无法从当前位置平滑切换、前进段遇新障碍或全部候选不安全时，输出零速、零铰接角速度，保持电缸位置。连续三帧安全且车速低于 0.025 m/s 才从当前位置继续。持续阻塞超过 8 s、检测到原始点云侵入近场或感知失效会触发故障停车。禁止用普通让行状态覆盖故障。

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
