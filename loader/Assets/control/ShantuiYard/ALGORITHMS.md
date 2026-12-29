# 山推电缸装载机的算法与作业流程

[返回项目说明](README.md) · [作业顺序](#1-作业顺序) · [数据流](#2-每个控制周期的数据流) · [算法与源码](#3-算法与源码) · [运行频率](#4-运行频率) · [日志核对](#5-如何核对一次运行)

**双料调度场景**　[ShantuiDual 的逐斗雷达选点与满仓返场](ROS2/DISPATCH.md#如何从点云选择一斗)采用独立的坡面估计、入铲规划和力反馈导纳控制。下文记录的是原有三斗回归场景。

**适用场景**　[ShantuiIndoor.unity](Scenes/ShantuiIndoor.unity) 中的山推电缸装载机从 S02 干砂舱取料，运到固定料斗 H03。任务以称重复核通过的斗数计数，目标为连续 3 斗。室内场景默认开启托盘往返横穿。

**控制分工**　`Mission` 有限状态机决定当前作业阶段。运输时，全局规划和局部避障决定路线，LPV-MPC 跟踪车辆运动。切入和填斗时，OBF 使用 LSTM-MDN 世界模型和 PPO 策略控制进给、举升和卷斗。进料、靠斗和退车时，`Coordination` 根据实际行程协调车辆与工作装置。下文的源码链接均相对于本目录。

> 本机演示已配置 OBF 的两份权重。其他机器上是否启用 OBF 取决于启动参数，详见[铲装策略](#33-铲装策略)。任务采用状态机和 LPV-MPC。本文以原四墙定位为基线。ShantuiIndoor 可切换为 [EKF + AMCL 或 FAST-LIO2 + NDT](ROS2/LOCALIZATION.md)，保持规划、跟踪与铲装接口一致。

## 1 作业顺序

第一斗从 S02 入口起步。后两斗从 H03 返回时已经开始调姿。下表的状态名可直接对照 Unity 的 Game 面板和 CSV 的 `stage` 列。

| 顺序 | 状态与动作 | 本阶段执行的算法和切换条件 |
| --- | --- | --- |
| 1 | `Start → Lower` 起步、放斗 | 检查车辆授权、定位、料斗余量和入口姿态。边前进边降臂、放平铲斗，姿态达标后用稳定样本的缸力中位数估算空载基线。 |
| 2 | `Scan → Approach → Probe` 识别、接近、探料 | 同步检查 S02 标牌、干砂颜色和坡面。LPV-MPC 沿进料直线接近，探料速度约 0.41 m/s。坡脚距离与持续的缸力上升或打滑共同确认接触。 |
| 3 | `Cut → Fill` 切入、填斗 | 只在这两个状态调用铲装策略。OBF 给出进给、举升和卷斗动作，导纳控制在负载过高、打滑或停滞时接管。状态机检查进尺、卷斗行程和退出请求。 |
| 4 | `Breakout → Reverse` 脱离砂堆 | 减小进给并抬臂收斗。车速、轮速和离地间隙允许换向后开始倒车，按实际退距继续举升，并根据电缸跟随情况限速。 |
| 5 | `Weigh → Seal` 称重、收斗 | 在运输姿态停稳，用左右举升缸力估算载荷。载荷至少 600 kg 才能继续收斗并规划到 H03 的路线。 |
| 6 | `ExitBay → EnterDock` 重载运输 | 先倒车，换向点停稳后向前行驶。局部规划预测移动障碍，选择绕行、并回原线或停车等待。LPV-MPC 跟踪当前路线，末段提前举升。 |
| 7 | `Raise → Dock` 复核、靠斗 | 复核 H03 标牌、料斗几何、余量、车辆对中和斗底净空。条件满足就带速进入靠斗直线，继续举升到卸料高度。 |
| 8 | `Tip → RollBack` 翻斗、回卷 | 到位停稳后记录卸料前的 H03 重量，翻斗并保持，再回卷到允许倒车的姿态。 |
| 9 | `BackClear → LowerClear` 倒车降臂 | 边退边回卷、降臂。斗齿和外角退出斗沿后刷新深度观测，继续倒车降至运输位，最后停车。 |
| 10 | `Verify` 复核卸料 | 对比 H03 增重和铲斗残留，合格才增加 `delivered`。第 3 斗完成后进入 `Complete`。未满 3 斗且余量不足时进入 `Full`。 |
| 11 | `ExitDock → EnterBay → Start` 空载返回 | 仍需装料且料斗有余量时，生成返回下一条进料车道的 V 型路线。倒车、停稳换向、前进，回程末段提前降臂放平，再进入下一斗。 |

[Mission.update](ROS2/src/shantui_yard/shantui_yard/mission.py) 管理整轮任务，内部的 `Scoop` 阶段交给 [Scoop.step](ROS2/src/shantui_scoop/shantui_scoop/__init__.py) 管理 `Lower` 到 `Weigh`。对外报告的是铲装子状态。首帧可以直接显示 `Lower`，`cycle` 是当前斗号，`delivered` 才是已验收斗数。异常时控制器可进入 `Fault` 并要求保持停车。

### 三处连续动作

| 位置 | 行驶与电缸如何配合 | 仍需停车的情况 |
| --- | --- | --- |
| 回到 S02 | 后两斗沿回程最后约 1.90 m 同时降臂、放平铲斗，以约 0.45 m/s 接入进料直线。第一斗从静止起步时同步放斗。 | 入口留有 0.80 m 调姿距离。电缸滞后时减速停车，识别失败时禁止继续进料。 |
| 接近 H03 | 对中后从后轴 `x ≈ 4.35 m` 开始预举。到 `x ≈ 7 m` 时举升行程至少 255 mm，斗刃、斗底高度均至少 1.85 m，核验通过即可继续前进举升。 | 姿态或净空不满足时禁止继续靠斗。在 `x ≈ 8.70 m` 停稳，举升行程达到 400 mm 后才翻斗。 |
| 退出 H03 | 按实际倒车距离将举升行程从 400 mm 降到约 255 mm。后轴 `x ≤ 7.12 m`、铲斗外角距近沿至少 8 cm 且回卷达标后，继续倒车降到 70 mm。 | 退到 `x ≈ 6.45 m` 后停稳称重。回卷滞后、净空不足或退车中再次侵入斗沿保护范围时停车。 |

源码见 [Coordination.prepare_bay、prepare_dock、extraction、withdrawal、clear_of_rim](ROS2/src/shantui_scoop/shantui_scoop/coordination.py) 和 [Mission._travel、_dock](ROS2/src/shantui_yard/shantui_yard/mission.py)。这些位置和行程针对当前山推模型与场地标定。

## 2 每个控制周期的数据流

Unity 在每个 AGX 物理步前采样，等待同一个 `tick` 的控制指令后再推进仿真。Unity 与 Python 子进程用标准输入、输出传输逐行 JSON。Python 进程内的 `unity`、`indoor_perception`、`yard_controller` 三个 ROS 2 节点共用单线程执行器。规划、跟踪和铲装通过函数调用协作。

```mermaid
flowchart TD
    A["Unity / AGX 采样"] -->|"JSON 测量包"| B["unity 桥接节点"]
    B -->|"传感器话题"| C["Fusion 定位、识别、障碍跟踪"]
    B -->|"车辆反馈和上一步阶段"| C
    C -->|"state / YardState"| D["Controller 与 Mission 状态机"]
    C -.->|"localization"| V["里程计与路径可视化"]
    D -->|"运输去程或回程"| E["V 型全局路径与局部避障"]
    E -->|"当前参考轨迹"| F["LPV-MPC"]
    D -->|"进料、退堆或靠斗直线"| F
    D -->|"Cut 和 Fill"| G["OBF 推理与导纳保护"]
    D -->|"按阶段调姿"| H["行驶与电缸协同"]
    E -.->|"global_path / local_path"| V
    F --> I["状态机汇总指令并检查限幅"]
    G --> I
    H --> I
    I -->|"command / YardCommand"| J["unity 桥接节点回传 JSON"]
    J --> K["车轮、转向、举升和翻斗电缸"]
    K -->|"推进物理并产生下一帧反馈"| A
```

图中的三个控制分支按状态选用。车辆跟踪和电缸调姿可以在同一周期执行。切入、填斗时由 `Scoop` 处理进给，控制节点每帧只发布一条最终指令。

### 各阶段的指令来源

| 作业阶段 | 车速与铰接角速度 | 举升与卷斗目标 |
| --- | --- | --- |
| 调姿、扫描、接近、退堆 | `Scoop._track → Mission._scoop_lane → Tracker.straight` 跟踪进料直线或倒车直线 | `Scoop._axes` 更新姿态。后两斗接近和探料时，`_clearance` 根据实测离地高度修正举升行程 |
| 探料、切入、填斗 | `Probe` 给定探料速度，`Cut、Fill` 使用铲装策略的进给量。铰接角采用限幅回正控制 | `Scoop._fill` 将获准的举升、卷斗速率转换成行程目标 |
| 重载运输、空载回程 | `Mission._travel → LocalPlanner.update → Tracker.step` 选路并跟踪 | 运输中保持姿态，靠近工位后由 `prepare_dock` 或 `prepare_bay` 预先调姿 |
| 精确靠斗、退离料斗 | `Mission._dock → Tracker.straight` 跟踪限速直线 | 靠斗时继续举升，退离时由 `withdrawal` 和 `clear_of_rim` 约束下降行程 |
| 停稳翻斗、初始回卷 | 保持停车，满足 `can_withdraw` 后才能开始倒车 | `Mission._axes` 和 `_move_axes` 按行程目标控制翻斗、回卷 |

最终执行前，[YardDriver.Step](Runtime/YardDriver.cs) 检查指令序号、幅值、碰撞和急停状态。收到保持或结束指令、检测到碰撞或触发急停时，调用 `Drive.Hold()`，车轮目标速度归零并保持当前电缸位置。

### 消息和调用边界

仿真话题位于 `/simulation/yard_<PID>` 命名空间。下表使用相对话题名。地图平面 `x、y` 分别对应 Unity 的 `X、Z`，位置参考点为后轴中心。长度用 m，角度用 rad，力用 N，质量用 kg。

| 数据来源 → 去向 | 传输内容 | 对应代码 |
| --- | --- | --- |
| Unity → Python | `YardDriver.Start` 启动 `bash sim.sh indoor`。`Step` 读取轮速、铰接角、电缸、斗刃及斗底几何、H03 支撑称重和传感器帧。 | [YardDriver.cs](Runtime/YardDriver.cs) · [IndoorRig.Observe](Runtime/IndoorRig.cs) · [sim.sh](ROS2/sim.sh) |
| 桥接节点 → 感知 | `scan` 为 720 点水平激光扫描，`points` 为三维点云，`imu` 提供偏航角速度，`camera/image_raw` 为前视 RGB，`hopper/depth` 为 H03 顶视深度。其余车辆反馈直接填入待融合状态。 | [indoor_bridge.unpack、main](ROS2/src/shantui_yard/shantui_yard/indoor_bridge.py) |
| 感知 → 控制器 | `Fusion.process` 按上一帧阶段处理观测，发布 `state`。含 `x、y、yaw、speed、gamma`、缸力与行程、`scan[5]`、`hopper_id、hopper_kg、free_height`、障碍轨迹及安全标志。 | [fusion.py](ROS2/src/shantui_yard/shantui_yard/fusion.py) · [YardState.msg](ROS2/src/shantui_interfaces/msg/YardState.msg) · [ObstacleTrack.msg](ROS2/src/shantui_interfaces/msg/ObstacleTrack.msg) |
| 控制器 → 桥接节点 | `Controller.update` 检查时序，调用 `Mission.update`，发布 `command`。`speed` 为有符号后轴速度，`rate` 为铰接角速度，`lift、curl` 为目标行程。`hold、done、success、reason` 表示停车、结束、成功和原因。 | [node.py](ROS2/src/shantui_yard/shantui_yard/node.py) · [YardCommand.msg](ROS2/src/shantui_interfaces/msg/YardCommand.msg) |
| 桥接节点 → Unity | 校验指令与测量的 `tick` 一致，回传 JSON。`Drive` 分配四轮速度，按铰接角速度和角度误差控制转向，补偿左右举升缸行程差，限制电缸行程、速度和功率。 | [YardDriver.Step](Runtime/YardDriver.cs) · [ShantuiElectricDrive.Drive、ScrewAxis.Move](../LPV_MPC/Shantui/ShantuiElectricDrive.cs) |
| 诊断与可视化 | `localization` 发布里程计。控制节点可按订阅情况发布 `global_path` 和 `local_path`，供 RViz 显示。跟踪器直接接收规划器生成的路径对象。 | [Fusion.process](ROS2/src/shantui_yard/shantui_yard/fusion.py) · [path_message](ROS2/src/shantui_yard/shantui_yard/node.py) |

**两个容易混淆的数据源**

- ROS 话题 `scan` 用于墙面定位。`YardState.scan` 是由三维点云计算的 5 个斗刃到坡脚的距离。`Scan` 是触发工位采样的状态名。
- 室内控制使用融合定位、障碍跟踪结果、料斗支撑反力和顶视深度。Unity 记录的真实车姿、托盘真值和腔内颗粒质量供独立核对。斗刃高度、斗底高度与伸距仍使用仿真机构几何反馈。

## 3 算法与源码

### 3.1 定位与识别

新增定位模式使用单独的 `spinning` 话题传输带时间和强度的点云，配合六轴 `imu`、`scan`、相机和轮速。定位与重定位逻辑见 [Pipeline.update](ROS2/src/shantui_localization/shantui_localization/pipeline.py)。下表列出原定位及通用感知算法。

| 功能 | 输入、处理方法和输出 | 实现入口 |
| --- | --- | --- |
| 后轴定位 | 已知初始货舱和室内墙面地图。用轮速、陀螺仪积分预测位姿，再用激光点到墙线距离的迭代加权最小二乘匹配修正位姿。相邻扫描间的位移用于修正持续轮滑造成的速度偏差。 | [Localization.update、_match](ROS2/src/shantui_perception/shantui_perception/localization.py) |
| S02 进料识别 | 前视图必须读到唯一正确的 ArUco 标牌 2，并通过干砂颜色检查。三维点云分成 5 条带，逐带拟合连续坡面、外推到地坪，扣除斗刃伸距。至少 3 个距离有效，取中位数。 | [placard、sand_color](ROS2/src/shantui_perception/shantui_perception/vision.py) · [sand_ranges](ROS2/src/shantui_perception/shantui_perception/cloud.py) · [toe_range](ROS2/src/shantui_perception/shantui_perception/__init__.py) |
| H03 对接识别 | 读取 ArUco 标牌 13，拟合迎车壁面及上沿。测得壁面距离应为 5.8 ± 0.22 m，中心横向偏差不超过 0.20 m。 | [hopper](ROS2/src/shantui_perception/shantui_perception/cloud.py) · [Fusion.process](ROS2/src/shantui_yard/shantui_yard/fusion.py) |
| 料斗余量 | 顶视深度图经过有效性检查后，按低分位深度估算最高料面到斗沿的余量。铲斗遮挡时保留本次卸料前的读数，越过斗沿后强制刷新。 | [headroom](ROS2/src/shantui_perception/shantui_perception/vision.py) · [Overhead.shader](Runtime/Overhead.shader) |
| 障碍跟踪 | 通道点云栅格化、膨胀、连通域聚类，再做带距离门限的最近邻关联和短窗口线性回归，输出障碍中心、速度和包围半径。 | [Obstacles.update、_Track.observe](ROS2/src/shantui_perception/shantui_perception/obstacles.py) |
| 近场保护 | 根据当前速度、制动距离、铰接角和作业阶段检查前后车架及铲斗扫掠区域。余量耗尽时直接触发停车保护。 | [hazard](ROS2/src/shantui_perception/shantui_perception/cloud.py) |

### 3.2 路径规划与轨迹跟踪

1. **生成全局参考。** [plan](ROS2/src/shantui_planning/shantui_planning/__init__.py) 根据进料车道、起始位置和固定对接点，积分铰接运动学模型，生成带弧长、位姿、铰接角和方向的两段 `Leg`。去程和回程均含一次倒车转前进的换向。室内三斗的进料车道中心依次为 `x = 0.05、−2.55、2.55 m`，每斗重新识别坡脚。
2. **按点云更新局部路线。** [LocalPlanner.update、predict、lattice](ROS2/src/shantui_planning/shantui_planning/local.py) 在运输阶段预测未来最多 11 s 内的障碍运动。按恒速外推障碍圆，检查其与前、后车架包围矩形的间距。存在冲突时，在允许换线的倒车段采样转弯角度和峰值铰接角，综合净空、路线长度、换向点偏移和回正空间选路。没有安全分支时等待，满足位姿和共线条件后重新接回全局路线。
3. **跟踪选定路线。** [Tracker.step、straight](ROS2/src/shantui_lpv/shantui_lpv/__init__.py) 以 `[x, y, yaw, gamma]` 为状态，控制后轴速度和铰接角速度。直线进退使用短程速度参考。换向点要求停稳，同向进站则将预测轨迹沿末端切线延伸，以约 0.45 m/s 交接。
4. **求解与执行。** [运动学模型](../LPV_MPC/Python/model.py) 沿参考轨迹逐步线性化，[LinearMPC.solve](../LPV_MPC/Python/tracking.py) 使用 OSQP 求解带速度、铰接角和铰接角速度约束的二次规划。预测 10 步，每步 0.2 s，总计 2 s。每次取首个控制量并限制指令变化率。车辆动力学、土壤变形和颗粒接触由 AGX 求解。

全局规划覆盖固定工位间的路线，局部规划在 `ExitBay、EnterDock、ExitDock、EnterBay` 启用。铲装和贴近料斗时保留近场保护，不插入侧向绕行动作。共享求解器的构建方式见 [shantui_lpv/CMakeLists.txt](ROS2/src/shantui_lpv/CMakeLists.txt)。

### 3.3 铲装策略

[Controller.__init__](ROS2/src/shantui_yard/shantui_yard/node.py) 读取 `obf_world_model` 和 `obf_policy` 参数。其默认值来自 `SHANTUI_OBF_WORLD` 和 `SHANTUI_OBF_POLICY`。两项都配置时加载 OBF，只配置一项时启动报错。两项都未配置时默认使用 [admittance 导纳控制](ROS2/src/shantui_scoop/shantui_scoop/__init__.py)，可另行开启专家采集扰动。模型权重和本机配置不随公开工程分发。

**一次切入与填斗的计算顺序**

1. [Scoop._observe、_fill](ROS2/src/shantui_scoop/shantui_scoop/__init__.py) 滤波缸力和滑移率，估算切入进尺、阻力及停滞情况。每斗开始时清空策略记忆。
2. [observation_from_state](ROS2/src/shantui_OBF/shantui_obf/signals.py) 取卷斗行程、举升行程、卷斗缸力、左右举升缸平均力、估计车速、轮速六个量，经编码后与上次动作送入 [LSTM-MDN 世界模型](ROS2/src/shantui_OBF/shantui_obf/world_model.py)。
3. [PPOPolicy.predict](ROS2/src/shantui_OBF/shantui_obf/policy.py) 选取混合分布中权重最大分量的均值，将预测的六维信号与 LSTM 的隐藏状态及记忆状态拼接，进行确定性 PPO 推理。
4. [OBFLaw.__call__](ROS2/src/shantui_OBF/shantui_obf/policy.py) 将动作换算为进给速度、举升速率和卷斗速率。`Scoop` 在 `Cut` 控制进给，进入 `Fill` 后再依照速率更新电缸目标行程。
5. 同步计算导纳控制量。归一化缸力比达到 0.70、滑移率超过 0.25 或检测到停滞，任一条件成立即锁定本斗的保护模式。导纳控制接管，限制进给并加快举升、回卷。缸力比达到 0.95 时请求提前出堆。[Coordination.end_flat_cut](ROS2/src/shantui_scoop/shantui_scoop/coordination.py) 也可按平切姿态、进尺和阻力提前结束切入。

**离线训练与在线控制的边界**　[轨迹采集](ROS2/src/shantui_OBF/scripts/collect_dataset.py) → [世界模型训练](ROS2/src/shantui_OBF/scripts/train_world_model.py) → [梦境环境](ROS2/src/shantui_OBF/shantui_obf/dream_env.py) → [PPO 训练](ROS2/src/shantui_OBF/scripts/train_policy.py) 属于离线流程。当前仿真仅加载权重做推理，由 `Mission` 内嵌调用策略，不启动独立的 `obf_node.py`。卸料和返回由状态机、协同控制及跟踪器处理。

### 3.4 称重与任务结束

- **铲斗称重**　`Weigh` 采用举升 70 mm、卷斗 95 mm 的固定姿态，停稳后累计 100 个有效样本。[estimate_kg](ROS2/src/shantui_perception/shantui_perception/__init__.py) 按 `max(0, (平均左右举升缸合力 − 46780) / 66.8)` 估算质量，输入为 N，输出为 kg。
- **H03 收料**　[HopperScale.Sample](Runtime/HopperScale.cs) 按支撑反力、重力和空斗皮重计算质量，再进行低通滤波。`Verify` 在运输姿态取连续 100 帧，要求料斗读数极差小于 25 kg。窗口均值减去翻斗前读数即为本斗增重。
- **计数与结束**　[Mission.update、_room](ROS2/src/shantui_yard/shantui_yard/mission.py) 要求增重至少达到铲斗估算载荷的 90%，卸后残留不超过 5%。通过才计数。下一斗要求 H03 读数不高于 3150 kg 且剩余高度至少 0.26 m。`Complete` 表示 3 斗均通过，`Full` 表示复核后余量不足、提前停车，`Fault` 表示控制器检测到异常。

## 4 运行频率

频率按仿真时间计算。一次控制周期为 10 ms，画面帧率和物理步频可不同。

| 模块 | 标称频率 | 调用条件 |
| --- | ---: | --- |
| AGX 物理步、ROS 2 控制、里程推算、阶段与联锁检查 | 100 Hz | 每个 `tick`，按状态更新车辆与电缸指令 |
| OBF 策略推理 | 约 50 Hz | 仅 `Cut、Fill`。[模型配置](ROS2/src/shantui_OBF/shantui_obf/config.py) 的采样间隔为 15 ms，当前按 10 ms 累计并在达到阈值后清零，一般每两步更新一次 |
| LPV-MPC 求解 | 5 / 20 Hz | 常规运输和进料直线为 5 Hz，前进末段、精确靠斗进退及部分换向前航向恢复为 20 Hz。求解间隔内每步仍做指令限幅 |
| 水平激光、三维点云、定位修正、障碍跟踪 | 10 Hz | 运输中局部规划按新障碍帧更新 |
| 顶视深度 | 4 Hz | 料斗受遮挡时使用已确认的余量。首次进入 `LowerClear` 和 `Verify` 后触发额外采样 |
| 前视 RGB | 2.5 Hz | 进料和靠斗时额外采集工位图像 |

`Scan` 和首次 `Raise` 会让 [IndoorRig.Observe](Runtime/IndoorRig.cs) 在下一物理步同步采集激光、点云、RGB 和深度。快速交接时，日志中对应的新观测可能显示在 `Approach` 或 `Dock` 首帧。可用 `image_tick、cloud_tick` 与 `tick` 核对。

## 5 如何核对一次运行

默认双向横穿场景的记录位于 Unity 工程的 `Library/ShantuiYard/avoidance.csv`。从本目录执行以下命令，检查完整三斗日志。

```bash
python3 -B Python/check_coordination.py ../../../Library/ShantuiYard/avoidance.csv --rolling
```

- 用 `cycle、stage、delivered` 还原顺序。应看到三次 `Verify` 通过，最终 `delivered = 3` 且 `stage = Complete`。手动停止产生的半程记录不能作为完整三斗验收。
- 用 `speed、cmd、lift、curl` 核对进料、靠斗和卸后退车时的动作重叠。`speed` 为仿真实测速度，`cmd` 为控制器指令速度。换向、翻斗和称重仍允许停车。
- 用 `detour、replans、waiting` 核对绕行与等待，用 `scale_kg、inside_kg` 比较支撑称重和颗粒质量，用 `hits、traffic_hits` 检查结构和托盘接触。

相关入口见 [协同验收脚本](Python/check_coordination.py)、[连续动作与物料收支检查](Python/check_haul.py)、[室内感知说明](ROS2/INDOOR.md)、[局部规划说明](ROS2/AVOIDANCE.md) 和 [OBF 训练说明](ROS2/src/shantui_OBF/README.md)。以上阈值来自当前仿真配置，实机部署前需重新标定传感器、执行器、制动距离和称重关系。
