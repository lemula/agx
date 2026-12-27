# 卡车协同运输控制

用于 Unity 2022.3 / AGXUnity 的双卡车运输、倒车卸料和返回控制。ROS 2 Jazzy 执行行为树、Nav2 Smac Hybrid A* 全局规划、局部轨迹优化及 Pure Pursuit；Unity 执行真实车辆物理和翻斗动作。

设计依据为项目 `agx` 目录中的《双卡车运输与倒车卸料控制计划》和《挖掘机—卡车—装载机异构协同研究路线》。当前实现固定工艺下的单机技能、任务编号、联合装载资源、区域互斥和执行反馈；LLM 工艺生成、CP-SAT 优化调度及挖掘机/装载机自主作业属于后续上层接入范围。

## 验证结果（2026-11-15）

双车已各完成 10 轮真实 AGX 装载、运输、倒车卸料与返回，零故障、零障碍接触；停车误差小于 4 cm / 3°。完整结果见 [验证索引](Validation/Reports/README.md)。

**严格净空验收未通过**：近距离瞬生障碍工况的地图包围框保守净空下界为 9.17 cm，低于 10 cm 目标。车辆在该工况停车并在障碍移除后恢复；不能将循环完成等同于所有动态工况均满足净空目标。

## 1. 文件结构

| 目录 | 内容 |
|---|---|
| `Runtime` | Unity TCP 桥接、真实地速闭环、换向及翻斗互锁、点位、操作面板 |
| `Editor` | 场景配置、验证场景、独立批处理入口、AGX 执行器测试 |
| `ROS2/src/truck_interfaces` | 车辆状态、SI 单位指令、轨迹、设备握手消息 |
| `ROS2/src/truck_unity_bridge` | TCP 网关、`/clock`、TF、里程计和操作面板握手转发 |
| `ROS2/src/truck_navigation` | 每车行为树、资源管理、Smac 调用、局部优化、纯跟踪及评测 |
| `Validation` | 验证场景、场景备份、修复的显示/坡道资源、独立散料材质、验证记录 |

原物理脚本 `Assets/import/truck/Physics/TruckPhysicsController.cs` 增加了 `BeforeApplyControls` 回调。自动适配器在每个 AGX 物理步开始时通过该回调写入一次控制，保留原有传动链和 Ackermann 执行机构。

## 2. 构建与启动

### 在 Unity 中直接播放

本机已构建 ROS 2 工作区时，在 Linux Unity 编辑器中打开 `Assets/Scenes/Excavator.unity` 或 `Assets/Scenes/Excavator_Recovered.unity`，点击 **Play**，在 **Game** 视图查看卡车控制面板。默认等待外部网关 1.5 秒。未连接时，编辑器自动启动本地 ROS 2 控制器并循环运行。两辆车由干料夹具装载，依次占用运输通道，另一辆车会在装载位等待。挖掘机和装载机不参与自动装料。

原相机只看到装载区。点击面板中的 **跟随 1 号车** 或 **跟随 2 号车** 观察途中和卸料动作，点击 **原视角** 返回。切换只影响播放时的相机。

点击 **Stop** 会关闭本次演示自动启动的进程。外部启动的网关优先，退出播放不会关闭它。本机演示期间修改的脚本在退出播放后重新加载，避免 AGX 原生物理对象失效。输出目录显示在 Console 中，默认在 `/tmp/truck-demo-<会话号>/`。

如需自行启动 ROS 2，可取消 `Truck Autonomous Control → Truck Unity Bridge → Auto Start Demo`，或先启动下方命令再播放。人工握手、关闭干料夹具、锁步验证及批处理均不会自动启动 ROS 2。若面板提示启动失败，先检查工作区是否已构建，再查看本次输出目录的 `launch.log`。

### 首次构建和手动启动

前提：ROS 2 Jazzy、`colcon`、系统 Python 3、NumPy、SciPy 和 PyYAML。Nav2/行为树依赖在 `ROS2/.deps` 下提供本地前缀，运行不需要管理员权限。迁移到新机器时可执行 `bash ROS2/install_local_dependencies.sh` 下载并解压依赖；已使用的依赖版本记录在 `ROS2/dependency-lock.json`。

```bash
cd "$(git rev-parse --show-toplevel)/loader/Assets/control/truck"
bash ROS2/build.sh
source ROS2/setup_env.sh
ros2 launch truck_navigation truck.launch.py \
  fixture:=true cycles:=0 autostart:=true output_dir:=/tmp/truck_runtime
```

`setup_env.sh` 使用独立 `ROS_DOMAIN_ID=44`；可通过环境变量覆盖。脚本使用 bash，zsh 用户可先进入 bash 再 source。

在 Unity 中打开 `Assets/Scenes/Excavator.unity`。首次配置或需要重新标定时，运行 **Tools → Truck Control → Configure Excavator Scene**。正式场景已按松散干料自动循环演示配置。启动 ROS 后进入 Play Mode，夹具在停车位实际添加干料，并在车辆离开卸料区后清理已卸物料。设 `cycles:=0` 持续循环。

### 人工操作面板

Game 视图显示各车阶段、速度、载荷、车斗角度和故障。需要人工或外部设备真实装车时，将 `TruckUnityBridge.ValidationFixtureEnabled` 关闭，启用 `TruckOperatorPanel.UseOperatorHandshakes`，并用 `fixture:=false` 启动 ROS。

1. 确认卸料区、倒车通道已清空，并有可用容量。
2. 将物料实际装入车辆；确认装载设备臂架退出。
3. 点击对应车辆的“确认本轮装载完成”。空载、运动中或未制动的车辆不能确认完成。
4. 车辆自动运输、倒车卸料、落斗和返回。每轮需要新的装载完成确认。

对接外部设备时，关闭 `TruckOperatorPanel.UseOperatorHandshakes`，由设备控制器发布 `/equipment/status`。消息必须带当前车辆和任务编号，按仿真时间更新，状态超过 0.5 s 即失效。`/truck_fleet/status` 提供当前任务编号、阶段、资源持有者及故障。

### 暂停、恢复与故障确认

```bash
ros2 service call /truck_fleet/pause std_srvs/srv/Trigger '{}'
ros2 service call /truck_fleet/resume std_srvs/srv/Trigger '{}'
ros2 service call /truck_fleet/acknowledge_fault std_srvs/srv/Trigger '{}'
```

暂停保持已占用资源。恢复从当前实测状态重新规划，并保留任务检查点。故障确认要求车辆停车并制动；卸料超时还要求实际残留量已降低到阈值内。物理碰撞及 Unity 会话变化需要现场检查并重新初始化，不能直接确认继续。

短时定位/通信停更触发自动保持；恢复后只有在同一会话、同一任务、车辆已制动停车且连续获得新反馈时，才重新规划继续。人工暂停独立保持，不会被该自动恢复解除。任一车辆人工接管或停用时，车队暂停自动动作并保留资源。

## 3. 控制与协同逻辑

```text
反应式优先选择
├─ 故障停车 / 人工暂停
└─ 重复运输任务
   ├─ 原装载位停车，申请挖掘机与装载位联合资源
   ├─ 等待本轮装载完成、臂架退出与离场许可
   ├─ 预约主通道、卸料位、倒车通道
   ├─ 前进至等待位，再调整至卸料准备位
   ├─ 停车换向，倒车入位
   ├─ 抬斗、检测卸空、落斗
   ├─ 前进驶出，释放卸料作业区
   ├─ 返回装载准备位，必要时执行规划出的前后向调整
   └─ 倒车停回本车装载位，释放通行资源
```

首版主通道单车占用，装载与另一车运输可并行。资源集合原子申请，故障与通信中断不自动释放占用区域。装载完成标志绑定完整任务编号，不能用于下一轮。

### 全局与局部规划

- Smac 提供 Dubins 和 Reeds–Shepp 两个规划插件；普通运输优先前进，返回装载区及必要重规划允许前后向调整。
- 以完整车体轮廓检查墙体、平台、坡道、设备、另一辆车及卸料土粒占用。栅格分辨率 0.05 m，规划转弯半径 1.2 m。
- 路径按行驶方向分段，换向处先停车。固定停车目标要求位置与航向同时满足；内部换向点采用较宽航向容差，并保持整车碰撞复核。
- 局部优化采用后轴自行车模型，状态为 `x,y,yaw,v,steering`，优化加速度和转角速度。运行频率 5 Hz，预测 3 s，步长 0.15 s，求解预算 140 ms。
- 碰撞分离距离和模型积分使用批量计算；发布前加密检查轮廓扫掠，并复核纯跟踪指令的制动范围。
- 纯跟踪运行 20 Hz，限制当前段内的路径投影搜索。倒车选择车后目标点并输出负速度；末端使用沿目标航向延伸的虚拟前视点，避免仅追逐终点位置而损失航向。

### 坐标与参数

以真实后轴中心为参考，车辆前方为 x、左方为 y；Unity 到 ROS 位置转换为 `(z,-x,y)`，航向由转换后的实际车头方向求得。CAD 车架自身坐标轴不作为车头坐标轴。

导入模型的转向销约定已通过实际行驶校验，适配器默认 `SteeringSign=-1`；转角反馈由实际转向关节计算。

| 参数 | 默认值 |
|---|---:|
| 轴距 | 0.5082 m |
| 虚拟前轮最大转角 / 转角速度 | 25° / 0.6 rad/s |
| 规划最小转弯半径 | 1.2 m |
| 重载 / 空载速度上限 | 0.30 / 0.40 m/s |
| 倒车 / 末端对位速度上限 | 0.15 / 0.05 m/s |
| 固定点位位置 / 航向容差 | 0.05 m / 3° |
| 停车判据 | 地速小于 0.02 m/s，保持 0.3 s |
| 规划净空 | 0.10 m |
| Unity 指令看门狗 | 0.3 s 本地经过时间 |
| 位姿 / 局部轨迹有效期 | 0.2 / 0.6 s |

### 翻斗与物料

车辆必须制动、到位并获得卸料授权才能抬斗。车斗高于 2°时禁止行驶。抬斗先请求 50°；持续滞留时在原有 55°机械限位内请求 54.5°。卸空阈值为 `max(0.5 kg, 本次载荷的 2%)`，稳定 1 s 后落斗。30 s 未满足卸空判据则停车等待处理。

载荷来自承料地形实际固体质量及仍在车斗范围内的动态土粒。已经落到地面的土粒不作为车斗载荷。`IsDumping` 只表示抬斗状态。

原场景 `dirt_1` 的土粒和土粒—地形黏聚力均为 2500 Pa，可能造成滞留。验证场景使用独立的 `Dry Loose Soil.asset`，将黏聚力设为零，密度和其他参考参数保留。正式场景也按用户选择使用此松散干料，并启用自动循环演示夹具。`dirt_1` 原资产未修改；两车承料地形通过已保存的预制体覆盖引用干料材质。

## 4. 仿真验证

打开 `Assets/control/truck/Validation/TruckCooperationValidation.unity`。该场景启用手动步进及验证夹具：每次接收有效控制批次后执行 5 个 0.01 s 的 AGX 物理步。

```bash
source ROS2/setup_env.sh
ros2 launch truck_navigation truck.launch.py \
  fixture:=true cycles:=10 output_dir:=/tmp/truck_control_acceptance
```

验证夹具会在停车的装载位向 AGX 承料地形实际添加土层，基于真实载荷触发装载完成；车辆驶出并释放卸料区后，将已卸物料转移到测试汇。记录实际加入、清理和动态土粒质量。自动循环演示与验证场景均启用夹具；关闭场景夹具开关后，相关请求无效。

该测试验证卡车完整物理任务及设备握手接口；夹具装料和清料不等同于挖掘机自主装车、铲车自主清料。车辆位姿来自 AGX 回读，行驶和翻斗均由物理执行器驱动。

```bash
# 算法回归
/usr/bin/python3 -m unittest discover -s ROS2/src/truck_navigation/test -v
# 任务验收
ros2 run truck_navigation evaluate /tmp/truck_control_acceptance/summary.json --cycles 10
```

输出包括 `events.jsonl`、`odometry.csv`、`status.json`、`summary.json` 和 `acceptance.json`。各停车点记录实际误差，碰撞统计要求实际收到 AGX 接触回调。

执行器专项验证：在验证场景 Play Mode 中停止 ROS，再通过 Unity MCP 调用 `TruckControl.Editor.TruckAdapterValidation.Run()`。结果写入 `Validation/adapter_checks.json`，覆盖真实地速、停车换向、墙钟看门狗、过期指令、翻斗授权、抬斗行驶互锁及转向限幅。

实际执行结果、适用工况与未达到项以 `Validation/Reports` 中的验证报告为准。

## 5. 场景资源与维护

- 首次配置前的工作场景保存在 `Validation/Excavator_before_control.unity`，重复配置不会覆盖这份备份。
- 场景原有 `AccessRamp` 网格引用与土粒显示预制体引用丢失。配置工具根据现有平台尺寸重建连接地面的封闭坡道，并创建土粒显示资源；坡道按障碍物进入卡车地图。
- 卸料准备位距卸料位约 2.5 m，装载准备位距装载停车位约 5.5 m，避开平台边缘的狭窄调头空间；全局进站路径增加终端直线段。重新布置环境后须重新验证整个进出路线。
- Unity MCP 用于编辑和诊断，运行时不依赖 MCP 调用频率。ROS 与 Unity 通过本机 TCP 15100 端口交换指令和反馈。

通信由 Unity 主线程以非阻塞套接字读写；重连重发同一状态快照及序号。网关重新连接时清空过期指令并重新同步命令序号，手动步进只接受基于当前观测的命令。


### 专项验证命令

通信及任务恢复测试（只操作给定 launch 日志中的本次网关进程）：

```bash
/usr/bin/python3 ROS2/tools/run_fault_checks.py \
  --launch-log /tmp/truck_ros.log --output /tmp/truck_run/fault_checks.json
```

设备握手测试应独立运行，使用 `fixture:=true auto_equipment:=false` 启动，然后运行：

```bash
/usr/bin/python3 ROS2/tools/run_equipment_checks.py \
  --output /tmp/truck_run/equipment_checks.json
```

同时运行多个实例时，Unity 桥接端口与 launch 的 `port:=15101` 必须一致，并使用独立 `ROS_DOMAIN_ID`。验证工具中的近距障碍脚本为 Unity MCP 的方法体；其输出路径需随测试目录调整。

`fixture:=true` 默认自动提供设备握手；`auto_equipment:=false` 保留真实物料夹具，但要求外部设备状态满足任务编号、时效及许可条件。Unity 主线程采用非阻塞通信，运行时允许应用失焦继续仿真。
