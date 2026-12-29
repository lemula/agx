# ShantuiIndoor 室内定位与三斗对照

2026-12-29 · ROS 2 Jazzy · Unity 2022.3.62f3 · AGX · 定位功能分支验证提交 `f2fb56f`

**本次结论**　同一力反馈铲装工况下，原四墙定位、EKF + AMCL、FAST-LIO2 + NDT 均连续交付 3 斗。原四墙定位的全程平面均方根误差最低。新方案能用反光地标区分形状对称的厂房两端，并在错误初值下恢复定位。仿真数据不能作为实机精度承诺。

![三斗后桥轨迹与误差曲线](../Reports/localization.png)

## 1. 在本机切换算法

先停止 Play。在 **Tools → Shantui Yard → Open indoor perception** 打开 [ShantuiIndoor](../Scenes/ShantuiIndoor.unity)。选中 **S02 to H03 | ROS 2 driver → Indoor Rig → Localizer**。勾选 **Cross Traffic** 并取消 **Return Traffic** 可复测本文的单向托盘工况。点击 Play 开始，退出 Play 后再切换。

| Inspector 选项 | 启动变量 `YARD_LOCALIZER` | 传感器和定位方法 |
|---|---|---|
| Original | 不设置，保持原场景默认值 | 原始四墙定位和原始传感器 |
| Walls With Targets | `walls` | 仍使用原四墙匹配，加入与新方案相同的场地反光凸台，作为对照 |
| Amcl | `amcl` | 自适应粒子滤波、二维似然场、点到线精配准和地标校验 |
| Fast Lio Ndt | `lio_ndt` | 外部 FAST-LIO2 节点、三维 NDT 地图匹配和地标校验 |

启动变量优先于 Inspector。新模式按启动配置生成测绘地标，不需要重建场景。旧项目或没有编译 FAST-LIO2 的机器可以继续运行 Original。选用 Fast Lio Ndt 时，找不到后端会报错并停机，不自动回退到旧定位或仿真真值。

## 2. 构建和复测

以下命令在 Ubuntu 24.04 的 **Bash** 中执行。需具备本工程原有的 AGX 授权、图形环境、[ROS 2 和 LPV-MPC 依赖](README.md)。额外需要 ROS 2 版 FAST_LIO 源码、已初始化的 ikd-Tree、PCL、Eigen、pcl_ros、pcl_conversions 和 util-linux 的 `setpriv`。本次使用本机已适配 ROS 2 的 FAST_LIO 源码和 Velodyne 点格式，未将外部源码、可执行文件或模型权重收入仓库。

```bash
cd ~/workspace/loader/agx/loader/Assets/control/ShantuiYard/ROS2
bash build_fastlio.sh "$HOME/workspace/truck_ws/src/FAST_LIO"
bash test.sh
source env.sh
ros2 pkg prefix fast_lio
ros2 pkg prefix shantui_localization
```

[build_fastlio.sh](build_fastlio.sh) 仅在临时目录内构建外部源码，调整回放队列、互斥锁、回调周期和调试日志路径。保留 FAST-LIO2 的迭代滤波、点云去畸变、配准与增量建图。可传入另一份兼容 ROS 2 源码路径。原始 ROS 1 版不能直接套用该脚本。仅测试 AMCL 时可跳过 FAST-LIO2 构建。

### 批处理对照

使用未被其他 Editor 占用的工程路径。比较时要统一铲装策略、随机种子、初值和交通。下表的力反馈组在独立工程副本中运行，副本的 `ROS2/.env` 未设置 `SHANTUI_OBF_WORLD` 或 `SHANTUI_OBF_POLICY`。本机原工程的私有配置没有改动。若配置这两项则使用 OBF，详见第 5 节。

```bash
cd ~/workspace/loader/agx/loader
UNITY="$HOME/Unity/Hub/Editor/2022.3.62f3/Editor/Unity"
OUT="$PWD/Library/ShantuiYard/Localization"
mkdir -p "$OUT"
for mode in walls amcl lio_ndt; do
  YARD_LOCALIZER="$mode" YARD_SENSOR_SEED=1173 YARD_TRAFFIC=1 \
  YARD_CAPTURE=1 YARD_INDOOR=1 YARD_OUTPUT="$OUT/$mode" \
  "$UNITY" -batchmode -noaudio -projectPath "$PWD" \
    -executeMethod ShantuiYard.Editor.YardTrial.Run -logFile "$OUT/$mode.log" || break
done
cd Assets/control/ShantuiYard/ROS2
source env.sh
/usr/bin/python3 -B compare_localization.py "$OUT"/{walls,amcl,lio_ndt}.csv
/usr/bin/python3 -B replay_localization.py "$OUT/lio_ndt"
```

[对照脚本](compare_localization.py)检查激光扫描时间、逐斗交付、LPV-MPC 靠斗求解、碰撞、称重与颗粒净增量、位置和航向。缺少估计值的日志无法通过。使用安装了 Matplotlib、NumPy 和 Noto Sans CJK SC 字体的 Python 运行 `plot_localization.py <四墙.csv> <AMCL.csv> <LIO.csv> <输出.png>` 可重绘曲线。

## 3. 模块边界和数据流

```text
Unity / AGX
  后轮轮速 + 六轴 IMU ──→ 100 Hz 轮速惯性 EKF ──→ 连续 odom、两次扫描间的位姿
  滚动激光 + 六轴 IMU ──→ FAST-LIO2 ──→ 相对运动、去畸变 ──→ 3D NDT ┐
  水平激光 + EKF 增量 ──→ AMCL 似然场 + 局部精配准 ──────────────────┤ 二选一
  水平激光 + 高强度回波 ──→ 全局候选与非对称地标校验 ────────────────┤
  RGB 图像 ──→ 标志板角点、IPPE 和重投影一致性 ────────────────────┘
                       ↓
  map → odom → rear_axle，定位诊断，YardState
                       ↓
  原有任务状态机 → 全局和局部规划 → LPV-MPC → 电缸和走行控制
```

| 模块 | 输入和输出 | 实现 |
|---|---|---|
| 仿真传感器 | 12 环 × 360 列，10 Hz，100 Hz 六轴 IMU。每个物理步内插值各列发射时刻。传感器支架沿用虚拟水平稳定，横滚、俯仰轴仅保留噪声。 | [IndoorRig](../Runtime/IndoorRig.cs) · [LioRig](../Runtime/LioRig.cs) |
| ROS 2 接口 | `imu`、`scan`、`spinning`、`camera/image_raw`。原有 `points` 继续用于物料、料斗和障碍物感知。 | [indoor_bridge](src/shantui_yard/shantui_yard/indoor_bridge.py) · [transport](src/shantui_localization/shantui_localization/transport.py) |
| 后桥连续里程计 | 状态为位置、航向和纵向速度。以加速度、角速度预测，按滑移情况调整轮速观测方差。 | [inertial](src/shantui_localization/shantui_localization/inertial.py) |
| AMCL | 独立实现的自适应粒子滤波，使用静态似然场，KLD 重采样控制 96～1024 个粒子，对主峰做点到线精配准。集成在 ROS 2 感知节点中，不依赖 Nav2。 | [amcl](src/shantui_localization/shantui_localization/amcl.py) |
| FAST-LIO2 | 单独的 ROS 2 `fastlio_mapping` 进程，等待每圈末端对应的里程计，用局部增量给 NDT 初值。 | [fastlio](src/shantui_localization/shantui_localization/fastlio.py) |
| 地图和 NDT | 以 0.5 m 体素表示测绘平面，计算三维高斯均值和正则化协方差。用 FAST-LIO2 两帧相对平移与 100 Hz 陀螺仪修正原始回波时刻，按高斯似然加权迭代配准。高度参与似然，优化变量限制为平面 `x,y,yaw`。 | [survey](src/shantui_localization/shantui_localization/survey.py) · [ndt](src/shantui_localization/shantui_localization/ndt.py) |
| 重定位 | 提取正交墙方向，生成四个朝向候选。按反射强度、多个测绘目标和可见 ArUco 的投影一致性验证。 | [recovery](src/shantui_localization/shantui_localization/recovery.py) · [placards](src/shantui_localization/shantui_localization/placards.py) |
| 结果发布 | `Pipeline` 选择算法并检查质量，`Fusion` 保持原有 `state` 和 `localization`。在车辆命名空间内发布 `tf` 和 `localization/diagnostics`。 | [pipeline](src/shantui_localization/shantui_localization/pipeline.py) · [outputs](src/shantui_localization/shantui_localization/outputs.py) · [fusion](src/shantui_yard/shantui_yard/fusion.py) |

**时间约定**　`spinning` 的消息头为本圈结束时刻，每点 `time` 为从该圈起点算起的秒数，另含 XYZ、intensity、ring。适配器给 FAST-LIO2 转为起始时刻并统一平移私有时间轴。仿真在车辆静止时重复第一圈和 IMU 信号预热，之后每圈都需要真实的后端回包。实机应使用硬件同步与实际静止初始化。

**地图约定**　[hall.csv](src/shantui_localization/config/hall.csv) 以米列出六个不对称反光凸台的边界，供 Unity 和 ROS 2 共用。雷达只输出带噪强度，不传地标编号。固定地图不包含料堆、移动车辆或后桥真值。原四墙算法的扫描也能看到新增凸台，但估计器仍仅拟合四面墙。

## 4. 打滑与自动重定位

- **打滑检测。** 每 100 ms 计算轮速累计路程与匹配后后桥纵向位移的差，再除以时间。只把与车轮转动同向的超额速度作为空转证据。铲入、收斗、脱堆阶段的触发线取 0.055 m/s 与轮速绝对值的 14% 中较大者，其他阶段将固定项提高到 0.10 m/s。触发时放宽速度状态的不确定度，增大轮速观测方差，按实测偏差修正速度，两圈恢复正常后解除。切换前进和倒车方向时不沿用反向补偿。
- **自动重定位。** 初值或跟踪失配时，先估计厂房正交墙的主方向，对相差 90° 的候选分别估计平移。要求两组墙都有足够观测，至少两个独立凸台各有 3 个强回波，超过 65% 的强回波与测绘位置一致，且只有一个候选通过。再由所选匹配器精配准。若 FAST-LIO2 的局部增量跳变，该圈重试改用连续轮速惯性增量做点云时间补偿。
- **视觉校验。** 利用已知内参、支架外参和标志板角点，检查 IPPE 双解、可见面、正深度及地图位姿的重投影误差。明显矛盾时拒绝。相机当前承担一致性检查，车辆无需持续看到标志牌。
- **停车边界。** 无法唯一定位、扫描或 IMU 缺失、后端超时，或估计后桥在 0.1 s 内跳变超过 0.32 m 或 0.12 rad 时触发故障停车。支持定位器内部在下一条控制命令发出前自动恢复。已经锁存的故障不会自动解除，人工移车后需重新启动任务。系统不会在没有可靠位置的情况下继续盲行。

新定位模式额外记录 `<YARD_OUTPUT>.localization.csv`，每圈可检查里程计相对增量、轮速、滑移差值和状态、识别到的反光地标数、地标匹配比例、视觉重投影误差、累计恢复次数、残差、内点数及计算耗时。视觉值为 −1 表示此圈没有有效的同步标志板。

## 5. Unity / AGX 结果

以下数据来自定位功能分支。合入主分支时保留了原有的单料控制和避障逻辑，不包含其他分支的双料调度功能。

### 同条件三斗对照

使用同一份 [ShantuiIndoor](../Scenes/ShantuiIndoor.unity) 的隔离工程副本，保持原编辑器不受批处理影响。选择 S02 干砂、H03 固定料斗、力反馈铲装、种子 1173、单向移动托盘、AGX 碰撞和相同 LPV-MPC。每组独立运行到 `Complete`，都发生一次绕行，料仓结构与托盘接触次数均为零。三组都检查了估计位姿、激光内点、每斗称重增加、场景中颗粒净增加、求解次数与状态顺序。没有将真值作为控制输入。

| 定位方法 | 交付 | 仿真时间 | 秤净增 | 颗粒净增 | 平面 RMSE | 平面 P95 | 平面峰值 | 航向 RMSE |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 原四墙定位 | 3/3 | 195.15 s | 2756.08 kg | 2755.84 kg | 0.802 mm | 1.628 mm | 6.008 mm | 0.00066° |
| EKF + AMCL | 3/3 | 195.62 s | 2755.02 kg | 2755.24 kg | 1.084 mm | 1.593 mm | 16.990 mm | 0.00054° |
| FAST-LIO2 + NDT | 3/3 | 195.22 s | 2747.06 kg | 2746.82 kg | 1.123 mm | 2.041 mm | 13.133 mm | 0.00228° |

平面误差采用相同时间戳的后桥位置欧氏距离，航向为最短角差。按 Unity CSV 的记录行统计，通常每 5 个物理步一行，另保留状态切换点。**匹配残差、车辆定位误差和实际靠斗偏差是三个不同的量。**

| 定位方法 | 靠斗时后桥横偏峰值 | 靠斗航向偏差峰值 | 翻斗起点横偏峰值 | 翻斗起点航向偏差峰值 |
|---|---:|---:|---:|---:|
| 原四墙定位 | 17.74 mm | 0.5334° | 5.62 mm | 0.1432° |
| EKF + AMCL | 122.26 mm | 2.9559° | 73.79 mm | 1.1763° |
| FAST-LIO2 + NDT | 12.42 mm | 0.4813° | 3.09 mm | 0.1146° |

第二张表以真实后桥位姿相对于 H03 中心线计算。AMCL 在第二、第三斗接近时的实际偏差较大，仍交付成功。本次 FAST-LIO2 + NDT 的靠斗横偏和航向峰值更小，但三条路线触发的滑移修正、铲装载荷和运动也有差异。单次闭环结果不能证明定位器对载荷或靠斗精度有因果提升。

FAST-LIO2 + NDT 处理了 1,953 圈，每圈最少匹配到 4 个反光凸台，触发 1 次滑移告警。滑移告警是传感器差异判据，未使用独立轮地接触真值标注。排除初始化首圈后，定位调用耗时中位数 10.70 ms，P95 为 14.68 ms。AMCL 分别为 1.70 ms 和 5.46 ms。该时间包含本机通信和计算，仿真采用锁步，不能据此声称达到实机硬实时要求。

### 对称初值与打滑试验

[故障回放脚本](replay_localization.py)读取 Unity 捕获的同一帧初始扫描及图像。使用默认停车先验绕场地中心旋转 180° 得到错误初值 `(36, −10.5, −π/2)`，估计完成后才读取真值评分。

| 定位方法 | 首次位置误差 | 首次航向误差绝对值 | 处理结果 |
|---|---:|---:|---|
| 原四墙定位 | 36.225345 m | 179.99976° | 错误匹配仍被接受 |
| EKF + AMCL | 0.000439 m | 0.00032° | 全局恢复 1 次 |
| FAST-LIO2 + NDT | 0.000085 m | 0.00027° | 全局恢复 1 次 |

固定起始观测，连续 0.2 s 人为输入 0.9 m/s 轮速，两组新算法均在首个 100 ms 周期内检出空转，修正后车速约为 0.0001 m/s，轮速恢复后告警解除。另用合成扫描测试倒车空转、地标缺失与行驶里程计突跳。该实验用于验证算法响应，未在真实砂堆上测定打滑率。

### 本机 OBF 追加验证

以下试验沿用本机配置的 OBF 权重，和上面的力反馈组分开评估。错误初值组将 `YARD_INITIAL_POSE=36,-10.5,-1.5707963267948966` 传入 ROS 2 单料任务，没有移动 Unity 中的车辆。两种新方案均在首帧匹配到 5 个反光凸台，自动全局重定位一次，然后完成三斗。

| 交通与初值 | 定位 | 交付 | 用时 | 秤净增 | 平面 RMSE |
|---|---|---:|---:|---:|---:|
| 单向，错误先验 | EKF + AMCL | 3/3 | 194.96 s | 2520.70 kg | 0.769 mm |
| 单向，错误先验 | FAST-LIO2 + NDT | 3/3 | 194.82 s | 2638.75 kg | 0.996 mm |
| 双向，正常先验 | FAST-LIO2 + NDT | 3/3 | 194.93 s | 2651.37 kg | 0.966 mm |

试验过程还保留了以下边界情况。

- 原四墙定位配 OBF，单向托盘试验及复跑均在 159.86 s 第三斗称重时触发载荷不足，前两斗交付 1795.19 kg。双向托盘试验在 27.00 s 触发通道阻塞保护。两次终止都没有证据表明是定位丢失。
- 在进一步修正打滑首次触发时的速度协方差前，单向 OBF 组中 FAST-LIO2 + NDT 和 AMCL 也分别完成三斗。为避免混用版本，主对照表只使用修正后的力反馈试验数据。
- 第一次复制已打开工程的编译缓存时遇到 AGX 路径和 IndoorRig 组件加载问题。直接反馈的结果已排除。[YardTrial](../Editor/YardTrial.cs) 会拒绝缺失 IndoorRig 的室内批处理。有效试验使用隔离工程重新导入场景和资源。
- 力反馈四墙组第一次写出完整的 `Complete` 结果后，Unity 进程退出码为 134。使用相同条件复跑，退出码为 0，两个 CSV 逐字节相同。主表和图中四墙数据均经复跑确认。

## 6. 适用边界

- 本场地为规则厂房，NDT 地图只建模竖直墙面和地标。迁移至另一厂房要重新测绘、标定外参和核对坐标。普通地标板无法自动提供高强度回波，实物要配套反光材料并检查测距与反射率。
- 仿真没有验证积灰、扬尘、长时间全遮挡、机械振动与硬件时钟漂移。协方差用于算法内部估计，尚未通过真实测量标定。需使用外部真值复核定位和斗刃误差。
- 本工作区运行 `bash ROS2/test.sh`，colcon 报告 9 个包、566 项测试、0 失败、0 错误、0 跳过。覆盖真实 FAST-LIO2 节点通信、初值歧义、扫描顺序、局部里程计跳变、反向打滑和地标丢失。
