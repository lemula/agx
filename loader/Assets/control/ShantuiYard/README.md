# 山推电缸装载机 · 室内自主铲运

**V3 第四阶段**　[高堆举升、单策略全流程 PPO 与配对消融](V3_PHASE4.md)记录从接触到返场的四维连续控制、物料留出验证、控制先验与学习贡献的分离方法。只在独立仿真副本中运行。

**V3 第三阶段**　[单策略四通道 PPO 训练与行驶闭环验证](V3_PHASE3.md)记录空载直线、弯道、连续换向、带载运输和电驱限幅审计。新控制入口仅用于隔离的 Unity 批处理仿真。

**V3 第二阶段**　[20 条示范、空载响应、160 维观测与只读行为克隆](V3_PHASE2.md)记录数据接口、运行与离线复验方式、工程结果及适用边界。新增开关默认关闭。

**V3 第一阶段**　[控制基线、四通道采集与物料响应标定](V3_PHASE1.md)包含三对全流程复测、12 次固定试切的结果及复现命令。采集默认关闭。

**室内定位实验**　[FAST-LIO2 + NDT、EKF + AMCL 与原四墙定位](ROS2/LOCALIZATION.md)可在 ShantuiIndoor 的 Indoor Rig → Localizer 中切换。文档包含构建、重定位回放、打滑检测和三斗对照结果。

**P0 智能体闭环**　[ROS 2 技能与仿真验收](ROS2/AGENT.md)支持在两斗之间按仓重调整顺序。使用下方双料场景，开启 **大模型闭环**，输入“碎石和干砂各两斗，顺序不限”。指定顺序时锁定预览队列。

**中文指令演示**　[自定义斗数、作业顺序和起点](ROS2/DISPATCH.md)使用独立场景 [ShantuiDual](Scenes/ShantuiDual.unity)。先运行 `bash ROS2/test.sh`，进入 **Tools → Shantui Yard → Open dual yard**，点击 Play，生成并确认任务。Codex CLI 需已登录。可输入“先碎石后干砂，各五斗，交替执行”。面板右下角可切换动态托盘，默认开启。[双料避障与返场验证](ROS2/DISPATCH.md#双料交替与动态避障)包含复测方法。系统每斗重新扫描料堆，更新入铲点和角度。当前料仓无法再接收完整一斗时，停止剩余任务并返回停车点。

查看[算法与作业流程](ALGORITHMS.md)，按作业阶段查找控制算法、ROS 2 数据流和源码入口。

## 默认演示 · ROS 2 行驶与动臂协同

先在本目录执行 `bash ROS2/test.sh`，更新已有工作区的求解器和控制代码。在 Unity 选择 **Tools → Shantui Yard → Open indoor perception**，或双击 [ShantuiIndoor.unity](Scenes/ShantuiIndoor.unity)。切换至 Game，点击 Play。选择 **View yard** 观察通道内红色移动托盘与装载机的相对运动。默认勾选 **Cross Traffic** 和 **Return Traffic**。运行环境、ROS 2 话题、算法替换和批处理复测命令见[动态避障说明](ROS2/AVOIDANCE.md)。

### 连续进料、靠斗与退车

ROS 2 控制器根据实际行驶距离和电缸反馈协调行驶与升降。详见[控制参数](ROS2/README.md#行驶与动臂协同)。基础演示使用 [ShantuiYardDemo.unity](Scenes/ShantuiYardDemo.unity)，室内传感器场景使用 [ShantuiIndoor.unity](Scenes/ShantuiIndoor.unity)。两个场景共用同一套控制逻辑。

1. **进料**。第一斗起步时同步放臂和放平铲斗，后续在回程最后约 1.90 m 开始下降。车辆以约 0.45 m/s 进入铲装直线，在运动中扫描砂堆，确认坡脚后继续加速，探料时再降速。
2. **靠斗**。在最后一段前进轨迹上预举。后轴到达 X ≈ 7 m 时检查对中、余量、斗底净空和 H03 身份。条件满足时直接接入靠斗直线，继续前进举升，停稳后翻斗。
3. **卸后退车**。先回卷到允许倒车的角度，随后边退边回卷、降臂。斗齿和外角完全离开料斗后继续倒车降至运输位，在 X ≈ 6.45 m 停稳复核重量。换向、称重、翻斗和安全联锁仍可要求停车。

从本目录执行下列命令，分别核对两个场景在本机产生的最新记录。验收检查实测车速与动作重叠、料斗净空、称重与物料收支。普通演示与室内双向横穿场景分别写入 `haul.csv` 和 `avoidance.csv`。

```bash
python3 -B Python/check_haul.py ../../../Library/ShantuiYard/haul.csv --rolling
python3 -B Python/check_coordination.py ../../../Library/ShantuiYard/avoidance.csv --rolling
```

### 连续作业验证

在 Unity 2022.3.62f3 和 AGX 的隔离工程副本中使用本地 OBF 策略和松散干砂。下表是三个交接点首次进入对应阶段时的后轴实测速度，负号表示倒车。每斗到位后仍需停稳翻斗，完成后另行称重。模型权重、运行日志和本地配置未随工程发布。

| 场景 | 三斗用时 | 料斗最终净重 | 扫描砂堆时 | 靠斗交接时 | 退出斗沿时 |
| --- | ---: | ---: | ---: | ---: | ---: |
| ShantuiYardDemo | 195.88 s | 2636.04 kg | 0.449–0.450 m/s | 0.434–0.450 m/s | −0.474 至 −0.469 m/s |
| ShantuiIndoor | 197.56 s | 2661.83 kg | 0.443–0.453 m/s | 0.431–0.449 m/s | −0.487 至 −0.468 m/s |

基础场景第二、三斗各有 2.90 s 在前进中同时降臂、放平铲斗。每次转入靠斗直线前，动臂已随车前进举升约 3.45 s。退出斗沿后又有约 2.3 s 在倒车中继续降臂，直至运输位。这里按实测速度超过 0.08 m/s、对应电缸行程变化速率超过 0.01 m/s 且方向正确的采样区间累加。原地称重和翻斗不计入。

室内场景使用双向横穿托盘和噪声种子 1173。首斗在 18.20 s 绕行，32.90 s 接回原路线。第二斗通过路口时托盘尚未靠近。第三斗在外侧车道行进中扫描砂堆时，S02 标牌中心偏离相机光轴 127.25 像素，超出先前的 125 像素检测范围。进料扫描按两侧车道的视角取 145 像素，仍须同帧确认唯一正确标牌、干砂颜色和坡面。靠斗检测范围未变。

室内整轮最小托盘采样间距 0.9964 m，举升靠斗及退出阶段的最小垂直余量 0.5163 m，车辆与托盘、场地结构均无接触。早期一次批处理在 Unity 音频线程异常退出。表中室内结果来自临时副本禁用音频后独立启动的一次完整运行，未更改原工程音频配置。以上为仿真结果，实机需重新标定车速、电缸响应与安全距离。

### 先前版本的第一斗实测对照

[历史 28 秒仿真片段](Reports/Media~/coordination.mp4) · [首斗新旧曲线](Reports/coordination.png) · [现行协同控制策略](ROS2/src/shantui_scoop/shantui_scoop/coordination.py)

以下记录使用先前版本，在 H03 停车预举，退离时停车完成最后一段降臂。动作顺序参考[网易灵动装载机](https://dong.163.com/productSummary/loader)。

| 动作 | 原版用时 | 协同用时 | 同时动作时间 | 同时动作时行驶距离 | 同时动作时斗底高差 |
| --- | ---: | ---: | ---: | ---: | ---: |
| 退离砂堆并举升 | 6.37 s | 6.35 s | 2.20 s | 1.13 m | +0.17 m |
| 靠近 H03 并举升 | 9.14 s | 7.16 s | 1.65 s | 0.71 m | +0.83 m |
| 卸后后退并下降 | 11.07 s | 8.14 s | 3.05 s | 1.42 m | −0.76 m |

相同噪声种子 1173，比较[原版](Reports/docking_run1.csv)与[协同版](Reports/coordination_run1.csv)首斗。三个阶段合计从 26.58 s 缩至 21.65 s，节省 4.93 s。整段运输、称重和翻斗均未计入。视频取自同一工况的单独录制，省略途中转运，按仿真原速播放。字幕使用后轴速度、举升缸相对行程和斗底高度。

本轮平顺性优化将 LPV-MPC 速度更新限制到 1.80 m/s²，将铰接角速度更新限制到 1.40 rad/s²，并在倒车举升完成后等待 12 个 10 ms 周期的静止反馈。这样可以削弱求解周期造成的速度折点，同时保留靠斗端点误差保护。铲装段仍遵循力反馈和砂堆接触限幅，未把安全停车改成延迟停车。

![车辆速度与举升电缸行程曲线，绿色区间是同步动作](Reports/coordination.png)

### 连续作业验收

[验收脚本](Python/check_coordination.py)在原有称重、相机与雷达、AGX 接触、绕行并线和末端姿态检查上，增加实测同向动作、斗沿净空及停稳复核。相邻记录平均车速绝对值超过 0.08 m/s 且举升缸速率绝对值超过 0.01 m/s，方向同时符合本阶段才计时。三个区间分别从 Breakout 到 Weigh、Raise 到 Tip、RollBack 到 Verify，最低重叠时长分别为 0.70、1.00、2.00 s。旧版九斗用相同规则统计，三个阶段的重叠时长均为零。

从本目录复核已保存的记录。

```bash
python3 -B Python/check_coordination.py
/usr/bin/python3 -B Python/plot_coordination.py Reports/coordination_run1.csv --output Reports/coordination.png
```

调试阶段，过早出舱触发了托盘近场停车，另有回程姿态超限。保留原保护和托盘运动时序，改用电缸反馈限速，室内切入进尺上限调至 1.25 m，绕行路线在直线倒车时提前复核。并行批处理曾遇到 Unity Mono 异常退出及停顿。中断记录只用于诊断和视频展示，验收要求独立启动后一次连续完成三斗。未做硬件在环或实机验证。

## 历史对照 · 动态绕行、AGX 碰撞与靠斗控制

### 三次独立启动，每次连续三斗

在 Unity 2022.3.62f3 的隔离工程副本运行同一套室内场景、ROS 2 节点和 AGX 车辆。每轮改变激光噪声种子，轮内不重置砂堆和料斗。三轮均通过。每轮前两斗遇到相反方向横穿的托盘，绕行后接回原轨迹，第三斗沿全局路线完成。正常作业中车体与托盘、H03 和 S02 挡墙接触计数均为零。

| 记录与种子 | 仿真时间 | H03 三斗净增 | 横向跟踪均方根 | 托盘最小采样间距 | 靠斗峰值航向误差 | 卸料起始最大航向误差 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| [1 · 1173](Reports/docking_run1.csv) | 226.95 s | 2734.81 kg | 1.97 cm | 1.2313 m | 0.00941 rad | 0.172° |
| [2 · 1174](Reports/docking_run2.csv) | 225.78 s | 2721.13 kg | 1.84 cm | 1.2300 m | 0.00827 rad | 0.154° |
| [3 · 1175](Reports/docking_run3.csv) | 227.17 s | 2720.03 kg | 3.96 cm | 1.2282 m | 0.04178 rad | 0.673° |

九斗累计 **8175.97 kg**。开始卸料时最大横差 3.18 cm，九次卸后称重窗口的斗内残留均为 0 kg。横向跟踪误差使用运输中真实后轴位置和当前有效参考计算。靠斗峰值统计 Dock 首帧至 Tip 首帧，卸料起始指标只取 Tip 首帧。每次举升开始时，真实纵向速度绝对值均不超过 0.0007 m/s。

![历史保护停车与新版三次九斗靠斗结果](Reports/docking.png)

[验收报告](Reports/docking.json) · [绕行现场](Reports/docking_route.png) · [第三次第三斗卸料](Reports/docking_tip.png) · [验收脚本](Python/check_docking.py)

### 诊断与控制修改

[历史失败记录](Reports/avoidance_guard.csv)在 35.30 s 已并线，距 H03 中线约 5 mm。35.78 s 控制器估速为 0，后轴仍以 0.0897 m/s 后溜并伴随侧滑，控制器提前进入举升。40.85 s 靠斗航向误差增至 0.09088 rad，原有 0.09 rad 保护生效。独立调试另观察到通道局部砂层隆起和单侧轮心抬高，未能确定旧记录的全部扰动力来源。

局部规划为绕行分支预留回正距离，并线时同时校验实测姿态。LPV-MPC 在前进末段提前减速，在最后 2.4 m 和靠斗进退阶段将求解频率从 5 Hz 提至 20 Hz。保留原靠斗及卸料限制，增加连续位姿判停、停车与重新起步滞回、举升前卸料点横差预测和举升过程联锁。室内进尺上限由 1.39 m 调为 1.31 m，给堆尖留出余量。具体数值和测试方式见[控制说明](ROS2/AVOIDANCE.md)。

第三轮举升前横差一度约 7.8 cm，车辆已朝原线收敛。第三斗举升首帧航向绝对误差为 0.02927 rad，接近新增的 0.03 rad 许可上限。调参阶段曾有持续侧滑触发偏离停车、较早版本举升许可拒绝对接，另有一次批处理在第三斗卸后退车时停止输出，已终止该进程。均未计入表中。三轮结果只覆盖本场景、运动模式和所列噪声条件，未进行实车验证。

### 两项独立物理测试

1. [碰撞探针](Reports/docking_probe.csv)中，AGX 动态球撞击移动托盘，峰值法向力 961.435 N，球的水平速度从 −2.00 变为 +0.29526 m/s。
2. [近场保护](Reports/docking_stop.csv)在 1.70 s 触发，[制动阶段](Reports/docking_stop_braking.csv)最小纵向间距 0.809 m。停车后控制器保持锁止，单独驱动托盘接近装载机，[接触阶段](Reports/docking_stop_contact.csv)记录到首次车体接触，峰值法向力约 186 kN。托盘是按速度驱动的运动学刚体，此力只用于确认接触求解生效，不用于实机载荷推算。

在本目录执行 `python3 -B Python/check_docking.py` 即可重算。生成对比图可执行 `/usr/bin/python3 -B Python/plot_docking.py Reports/docking_run*.csv --output Reports/docking.png`。

## 历史对照 · 仅参与激光测距的托盘

以下数据保留自接入 AGX 之前的版本，供核对绕行路线和原始故障。当前版本的碰撞、靠斗和复测数据见上表。

![第一斗绕行时的车身和托盘](Reports/avoidance_detour1.png)

托盘先静止，17.66 s 开始以 0.46 m/s 横穿，82.80 s 起反向返回。障碍脚本仅按仿真时间移动。车辆通过激光点云估算位置和速度，预测两段车身与铲斗的扫掠范围。第一次倒车时，控制器在 18.20 s 和 18.50 s 两次调整路线。第二斗遇到反向托盘时再次绕行。第三斗沿原路径运输。沿途由同一 LPV-MPC 跟踪各段，在直线重合处重新接回原路线。铲装和举升卸料仍执行原有工位联锁。

| 斗次 | H03 称重净增 | 后轴绕离原线峰值 | 托盘最小间距 | 回归时刻 | 回归后行驶 | 回归后距原线峰值 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| [第一斗](Reports/avoidance_tip1.png) | 993.12 kg | 1.84 m | 1.24 m | 33.70 s | 2.09 m | 1.55 cm |
| [第二斗](Reports/avoidance_detour2.png) | 946.28 kg | 3.17 m | 1.41 m | 116.60 s | 3.66 m | 8.08 cm |
| [第三斗](Reports/avoidance_tip3.png) | 844.13 kg | 0.065 m | — | 无需绕行 | — | — |

本次 **220.39 s** 完成三斗，称重稳定窗口净增合计 **2783.53 kg**，末帧秤读数 2783.58 kg，独立颗粒统计 2783.52 kg。LPV-MPC 求解 720 次，全部运输段对当前跟踪参考的横向误差均方根 **2.60 cm**。这与主动绕离原路线的距离是两个指标。三次卸后斗内残留均为 0 kg。前两斗绕行期间未进入等待。

![首斗全局路线、实际路线、托盘轨迹与间距](Reports/avoidance.png)

[第二斗路线与跟踪误差](Reports/avoidance_second.png) · [第二斗卸料](Reports/avoidance_tip2.png) · [验收报告](Reports/avoidance.json) · [全过程采样](Reports/avoidance.csv) · [卸后停车](Reports/avoidance_parked.png)

在此历史版本中，红色托盘参与 Unity 激光测距，未接入 AGX 碰撞响应。离线按场景真值对前后车架及铲斗包络与托盘做矩形距离复核，最大采样间隔 50 ms。将原空通道轨迹按每斗离舱时刻对齐重放，前两斗各有 54 和 80 个采样点与托盘重叠。该对照为几何回放。实机部署仍需验证障碍类别、遮挡、定位误差、制动和时延。局部绕行只允许在运输段且具备足够转向空间时启用，无法绕开时停车等待或锁存故障。

### 复测与故障记录

单向横穿（`YARD_TRAFFIC=1`）复测在 220.71 s 内连续完成三斗，称重净增 2792.16 kg。首斗绕行与托盘的最小采样间距为 1.45 m，33.80 s 回归原路线。第二、三斗均沿原路线行驶。见[单向验收](Reports/avoidance_single.json)和[单向采样](Reports/avoidance_single.csv)。

在本目录执行 `python3 -B Python/check_avoidance.py` 即可重算随附记录。脚本同时复用原有三斗和传感器验收，并区分一次和两次横穿。完整仿真从未被编辑器占用的 Unity 工程根目录运行，保留图形设备，不要传入 `-quit`。

```bash
export UNITY="$HOME/Unity/Hub/Editor/2022.3.62f3/Editor/Unity"
export YARD_OUTPUT="$PWD/Library/ShantuiYard/avoidance_$(date +%Y%m%d_%H%M%S)"
YARD_TRAFFIC=return YARD_CAPTURE=1 YARD_INDOOR=1 "$UNITY" -batchmode -noaudio \
  -projectPath "$PWD" -executeMethod ShantuiYard.Editor.YardTrial.Run -logFile "$YARD_OUTPUT.log"
python3 -B Assets/control/ShantuiYard/Python/check_avoidance.py "$YARD_OUTPUT.csv" --output "$YARD_OUTPUT.json"
/usr/bin/python3 -B Assets/control/ShantuiYard/Python/plot_avoidance.py "$YARD_OUTPUT.csv" "$YARD_OUTPUT.png" --cycle 1
```

另一次[双向复跑](Reports/avoidance_guard.csv)已回归原线，但首斗靠斗时航向偏差达到 0.0909 rad，超过 0.09 rad 门限，40.85 s 触发保护并禁止卸料。该次与成功试验从铲入阶段开始就存在缸力及载砂差异，尚不能确定偏移根因。保留原有靠斗门限，未把此试验计作完成。准备隔离工程时还有一次旧版近场制动短测在 Unity 退出清理时发生原生进程错误，重跑后退出符合预期。

## 对照试验 · 室内传感器闭环和空通道

在本目录运行 `bash ROS2/test.sh` 构建和测试 ROS 2 工作区。Unity 选择 **Tools → Shantui Yard → Open indoor perception**，或双击 [ShantuiIndoor.unity](Scenes/ShantuiIndoor.unity)。取消 Indoor Rig 的 Cross Traffic，切到 Game 后点击 Play。右侧可看车载图像、定位质量、工位编号和料位。需要本机可用的图形设备、AGX 授权和 ROS 2 Jazzy。环境、话题、模块和设备接入方法见[室内感知说明](ROS2/INDOOR.md)。

![室内厂房、分隔货舱、作业通道与固定敞口料斗](Reports/indoor_hall.png)

厂房长 78 m、宽 48 m、檐高 10.5 m。六个货舱与一排六个敞口料斗分列作业区两侧，配有工位牌、门窗、桁架、护栏、车道线和排水沟。**本次作业固定使用 S02 和 H03**。S02 为 AGX 可变形干砂，H03 内口 4.2 × 3.2 m、口沿高 1.45 m，配称重支座及顶视深度相机。邻舱碎石等物料与其他料斗是静态场景，S06 预留。

1. 利用已测四壁地图和已知起步区初始化，后轮转速和陀螺仪提供 100 Hz 预测，车顶水平激光每 100 ms 做点到直线配准。ROS 2 控制器只使用融合后的位姿和速度。仿真位姿、颗粒质量及旧测距值只用于记录和独立验收。
2. 三次分别沿 X 为 0.05、−2.55、2.55 m 的取料线接近。每次重新识别 S02 的 ArUco 标牌和砂色，用密集点云拟合坡脚。先前落砂可能使后续切入提前，第二斗起按斗刃和斗底高度调整降臂。铲装控制器根据电缸反馈、轮滑和进尺协调推进行程、举升和卷斗。全程不补料、不重置砂面。
3. 规划 V 形路线，LPV-MPC 跟踪前进和倒车段。举升前必须在同一采样时刻看见 H03 标牌并从点云确认料斗立面和边沿。对正后翻斗、退离，再复测料位和重量。第三斗复核通过后停车。点云进入制动范围、传感器超时或识别不符时锁存停车。

### 三斗验收

| 斗次 | 离堆载砂 | H03 称重净增 | 入料率 | 卸后残留 | 工位相机 |
| --- | ---: | ---: | ---: | ---: | --- |
| [第一斗](Reports/indoor_tip1.png) | 1013.18 kg | 994.70 kg | 98.18% | 0.00 kg | [S02](Reports/indoor_sand1.jpg) · [H03](Reports/indoor_hopper1.jpg) |
| [第二斗](Reports/indoor_tip2.png) | 957.92 kg | 950.77 kg | 99.25% | 0.00 kg | [S02](Reports/indoor_sand2.jpg) · [H03](Reports/indoor_hopper2.jpg) |
| [第三斗](Reports/indoor_tip3.png) | 838.50 kg | 825.32 kg | 98.43% | 0.00 kg | [S02](Reports/indoor_sand3.jpg) · [H03](Reports/indoor_hopper3.jpg) |

同一次 Unity + AGX 仿真连续运行 **221.56 s**。三斗称重净增按每次卸后稳定窗口与翻斗前的差值求和，共 **2770.79 kg**。末帧秤读数 2770.66 kg，颗粒统计 2770.71 kg。顶视相机测得净空由 1.210 m 降至 0.747 m。卸料期间斗刃与斗底采样点相对口沿最小高度余量 0.686 m，未检测到车辆接触作业舱挡墙或 H03。

LPV-MPC 求解 724 次。按真值复核运输段后轴横向误差，均方根 **3.18 cm**、绝对峰值 **18.41 cm**。融合定位平面误差均方根 1.06 mm、峰值 15.21 mm。该定位结果依赖规则墙面、已知起步区、固定噪声和同步仿真。激光未模拟粉尘、全部车身遮挡或每颗游离砂粒。该历史基线依赖工位标牌，采用遇障停车策略。实机仍需外参标定、时钟同步、CAN 驱动及独立制动验证。

![三斗轨迹、称重、定位和跟踪误差](Reports/indoor.png)

[验收 JSON](Reports/indoor.json) · [采样 CSV](Reports/indoor.csv) · [点云和深度图](Reports/indoor_scans.png) · [传感器样本](Reports/indoor_sensors.npz) · [运输](Reports/indoor_loaded.png) · [停车](Reports/indoor_parked.png)

### 停车与拒绝卸料试验

在 Play 前选择 `S02 to H03 | ROS 2 driver` 上的 Indoor Rig，单独启用以下选项。两项测试预期进入 Fault，批处理退出码为 1。每次测试都使用单独的输出前缀。

- **Block Route** 或 `YARD_CRATE=1`。托盘以 2.5 m/s 横穿接近路线。1.70 s 时车辆以 0.5537 m/s 行驶，收到停车指令。随后继续运行 130 个 AGX 步，0.60 s 后车速保持在 0.025 m/s 以下，斗刃与托盘最小纵向间隔 0.809 m。[触发记录](Reports/indoor_obstacle.csv) · [制动记录](Reports/indoor_braking.csv) · [停车画面](Reports/indoor_braked.png)
- **Wrong Tag** 或 `YARD_WRONG=1`。将目标图案换成 H04 的 14 号标记。36.18 s 时载砂车辆拒绝举升与卸料，H03 净增为零。[车载图像](Reports/indoor_wrong.jpg) · [停车记录](Reports/indoor_wrong.csv)

调参时，侧线设在 ±1.85 m 的试验在第二斗入堆时停滞。侧线 ±2.35 m、运输速度上限 1.16 m/s、进尺阈值 1.21 m 的试验在第二次靠斗时横向偏差 10.92 cm，超过 10 cm 限制而停车。错牌测试期间有一次 Unity 原生进程崩溃，重跑后完成联锁验证。上述试验均未计入连续三斗结果。

### 重跑室内场景

直接验证随附数据时，在本目录执行 `python3 -B Python/check_indoor.py` 和 `/usr/bin/python3 -B Python/verify_sensors.py`。前者包含原有的物流、换向、净空和停车复核，后者从六张前视图、六帧点云和三帧深度重新计算工位观测，并复核两项停车试验。深度样本取自 Verify 初期，表面沉降会使其与每斗末帧读数略有不同。

重跑时从未被编辑器占用的 Unity 工程根目录执行以下命令。每次要保存翻斗截图时使用新的输出前缀，已有同名翻斗截图会保留。保留图形设备，避免传入 `-nographics` 或 `-quit`。双显卡机器建议选用独立显卡。

本次在独立工程副本中执行，关闭音频，并让副本中的 AGX 编辑器工具从副本自身解析包目录。原工程的 AGX 绑定和音频设置未改动。三个场景的验收记录分开保存。

```bash
export UNITY="$HOME/Unity/Hub/Editor/2022.3.62f3/Editor/Unity"
export YARD_OUTPUT="$PWD/Library/ShantuiYard/indoor_$(date +%Y%m%d_%H%M%S)"
YARD_TRAFFIC=0 YARD_CAPTURE=1 YARD_INDOOR=1 "$UNITY" -batchmode -noaudio -projectPath "$PWD" \
  -executeMethod ShantuiYard.Editor.YardTrial.Run -logFile "$PWD/Library/indoor.log"
python3 -B Assets/control/ShantuiYard/Python/check_indoor.py "$YARD_OUTPUT.csv" \
  --output "$YARD_OUTPUT.json"
```

## 对照场景 · 直接反馈的 S02 → H03 铲运

以下两节分别保留直接反馈铲运和单舱回砂的历史配置与验收记录。

**运行三斗演示**　使用本机 ROS 2 Jazzy 和已授权的 AGX，在 Unity 2022.3.62f3 中打开 **Tools → Shantui Yard → Open ROS 2 haul** 或双击 [ShantuiYardDemo.unity](Scenes/ShantuiYardDemo.unity)，切换到 Game 并点击 Play。面板显示作业状态、料斗净重、求解次数和通过复核的斗数。用 **View yard / Follow vehicle** 切换视角。**STOP** 锁存停车，重新进入 Play 才能开始新任务。

首次使用或改动 ROS 源码后，在本目录运行 `bash ROS2/test.sh` 进行构建和测试。仅构建可用 `bash ROS2/build.sh`。首次 Play 检测不到安装目录时会自动构建。依赖、替换算法的方法和实机接口见 [ROS 2 工作区说明](ROS2/README.md)。

### 控制流程

1. 从空斗、空料斗开始，依次选择 S02 的三条取料线，中心 X 为 0.05、−1.70、1.70 m。每次重新扫描坡脚，至少三列测距有效才能接近。接触后根据举升阻力、轮滑和进尺协调进给、举升及卷斗。退出料堆，静止采样 1 s，用双举升缸力估重。全程不补砂、不重置砂面。
2. 根据实际退离位置与下一条取料线规划 V 形路线。车辆倒车、停稳换向，再前进至料斗前。轨迹跟踪由 LPV-MPC 完成，100 Hz 更新反馈，常规求解周期 0.2 s，预测 10 步。进入砂堆后由铲装律接管进给，运输阶段不执行切入控制。
3. 固定料斗 H03 的进料侧中心在 Unity 平面 (X, Z) = (12.8, −7.8) m，内口宽 4.2 m、深 3.2 m，口沿高 1.45 m。车辆在接近时预举，对正后低速直进，停稳翻斗，回卷后边退边降臂。复核料斗支承反力增量和空斗估重，满足条件才记一斗。前两斗返回 S02，第三斗在 H03 外停车。料斗净重超过 3150 kg 或剩余高度小于 0.26 m 时禁止开始下一斗。

控制逻辑分为接口、感知、规划、LPV-MPC、铲装和任务编排六个 ROS 2 功能包，算法库组合在一个控制节点内。[Unity 驱动](Runtime/YardDriver.cs) 经独立桥接节点收发带序号的测量与指令。**验证范围为固定工位与清空的通道**。使用理想后轴定位、坡面射线和简化料位测量，尚未接入实车 CAN、激光雷达或相机定位避障。独立控制节点默认未使能，实机需完成驱动接入、参数标定、独立急停与断链制动验证及硬件在环试验。

### Unity + AGX 三斗验收

| 斗次 | 离堆载砂量（含堆尖） | H03 称重净增 | H03 内颗粒净增 | 入料率 | 卸后斗内残留 |
| --- | ---: | ---: | ---: | ---: | ---: |
| [第一斗](Reports/haul_tip1.png) | 1011.99 kg | 997.01 kg | 997.01 kg | 98.52% | 0.00 kg |
| [第二斗](Reports/haul_tip2.png) | 1008.06 kg | 998.15 kg | 998.17 kg | 99.02% | 0.00 kg |
| [第三斗](Reports/haul_tip3.png) | 937.19 kg | 926.14 kg | 926.18 kg | 98.82% | 0.00 kg |

三斗称重净增合计 **2921.30 kg**，比离堆统计总量少 35.94 kg。称重净增取每斗卸料稳定窗口均值减去翻斗前读数，末帧滤波读数为 2920.94 kg。料斗只在空载启动时去皮一次。[独立复核](Python/check_haul.py) 另按斗刃附近的颗粒和料斗内的颗粒统计质量，不将颗粒质量送入控制器。AGX 原生斗腔读数不包含全部堆尖，不能与总载砂量相加。面板上的 Payload 来自电缸力估算，不能代替料斗称重。

验收要求每斗原生斗腔留砂至少 600 kg，料斗称重和颗粒净增均在离堆载砂量的 90%–103% 内，卸后残留至多 5%。检查靠斗横向偏差、航向、斗刃与斗底采样点净空、各段换向停稳、求解次数和末端停车。两次同配置仿真（有画面与无画面）生成的 CSV 逐字节一致。全程 221.93 s，求解 728 次，往返运输段后轴横向误差均方根 3.13 cm、绝对峰值 10.29 cm，未检测到车辆与挡墙或料斗接触。调参期间另有一次 Unity 原生进程崩溃，调用栈涉及 FMOD，未计入结果。无画面复测仅在临时工程中禁用音频。

![三斗实测轨迹、质量及横向误差](Reports/haul.png)

[验收报告](Reports/haul.json) · [采样记录](Reports/haul.csv) · [载砂运输](Reports/haul_loaded.png) · [卸料后停车](Reports/haul_parked.png)

### 重跑与复核

在本目录执行 `python3 -B Python/check_haul.py` 可直接复核随附记录。重跑仿真时，Unity 默认将 CSV 写到项目的 `Library/ShantuiYard/haul.csv`，每 5 个物理步及阶段切换时记录一次。以下命令从未被编辑器占用的 Unity 工程根目录执行。需要截图时移除 `-nographics`，设置 `YARD_CAPTURE=1` 并使用新的输出前缀。

```bash
export UNITY="$HOME/Unity/Hub/Editor/2022.3.62f3/Editor/Unity"
YARD_OUTPUT="$PWD/Library/ShantuiYard/haul" \
  "$UNITY" -batchmode -nographics -noaudio -projectPath "$PWD" \
  -executeMethod ShantuiYard.Editor.YardTrial.Run -logFile "$PWD/Library/yard.log"
python3 -B Assets/control/ShantuiYard/Python/check_haul.py Library/ShantuiYard/haul.csv \
  --output Library/ShantuiYard/haul.json
```

## 单舱回砂对照试验（保留）

以下说明只适用于原有的 `ShantuiDrySand` 场景。该场景可单独比较铲装策略，不向 H03 运料。

在 Unity 2022.3.62f3 的 **Tools → Shantui Yard → Open dry sand trial** 打开 [ShantuiDrySand.unity](Scenes/ShantuiDrySand.unity)，切至 Game，点击 Play。在层级面板选择 `S02 | Shantui scoop trial`，在 Play 前设置 Sand Mission 的三个选项。

| 选项 | 默认选项 | 对照试验 |
| --- | --- | --- |
| Cycles | 3，连续铲取 | 设为 1，停在第一斗保料称重姿态 |
| Tracking | Straight，直线速度参考与铰接回正 | LPV，复用项目已有 LPV-MPC，前进跟前轴、后退跟后轴 |
| Filling | Force Feedback，举升阻力与轮滑反馈 | Fixed，同一状态机，按固定进尺和电缸速度作对照 |

只需一个业务组件 `SandMission`，沿用 [Shantui_Electric](../../import/shantui_loader/Shantui_Electric.prefab) 和 [ShantuiElectricDrive](../LPV_MPC/Shantui/ShantuiElectricDrive.cs)。场景中增加了铲斗工作边、轮胎与斗壳接触材料、干砂和挡墙。原山推预制件、论文场景和求解器均保持原样。默认配置无需 Python、ROS 或训练权重。

**范围**　单一货舱的直线铲取试验。默认前两斗称重后举升并倒回原堆，回退后重新测距，最后一斗保留在铲斗内。全程不补料、不重置料堆。三次留砂量不能累加为实际外运量。未实现跨舱选料、室内全局导航、料箱卸料和料位联锁。画面里的球体是 AGX 在砂堆受扰后生成的粗粒化颗粒，初始空斗。

![退离料堆后保料](Reports/visual_weigh.png)

[接近料堆](Reports/visual_approach.png) · [切入并开始收斗](Reports/visual_cut.png)

### 替换单舱算法

四个接口均由普通 C# 类实现。场景组件只连接输入、控制、底层驱动和日志，不要求给每个算法挂一个 Unity 组件。只用一种跟踪器和一种铲装策略，均在启动时选择。

| 接口 | 输入和输出 | 可替换的实现 |
| --- | --- | --- |
| [ISandSensor](Runtime/ProfileScanner.cs) | 每 10 ms 输出一个 `ScoopSample`，扫描时另给坡脚距离 | `ProfileScanner` 用五列俯视射线在 Unity TerrainCollider 上取首个连续坡面，再取中位数。轮速、地速、姿态、斗刃离地高和缸力为理想仿真测量。 |
| [ILanePlanner](Runtime/LaneMotion.cs) | 有符号剩余距离、限速、减速斜率及最小爬行速度 → 10 个 0.2 s 速度参考 | `StraightLane` 仅生成直线短段，每步重算剩余距离，正向驶入、负向退出。 |
| [ITravelTracker](Runtime/LaneMotion.cs) | 参考与测量 → 后轴速度、铰接角速率 | `StraightTracker` 或 [LpvTracker](Runtime/LpvTracker.cs)。只有选择后者才启动 [lane_worker.py](Python/lane_worker.py)，调用 [LinearMPC](../LPV_MPC/Python/tracking.py)，与既有工程共用运动学和 QP。 |
| [IFillLaw](Runtime/Filling.cs) | 相对进尺、归一化阻力、轮滑、停滞及收斗状态 → 是否开始收斗、进给速度、举升和收斗速度 | `Admittance` 或 `FixedFeed`。不读场景对象、路径、颗粒或目标质量。 |

在自己的试验入口的 `Awake` 中对场景里的组件调用 `mission.Configure(filling: new MyFillLaw())` 即可单独替换铲装算法。也可按需传入 `perception`、`planning`、`tracking`。未传入的参数沿用 Inspector 选择。只在 Start 前调用一次，任务结束时由任务组件释放跟踪器。下例是可替换策略的最小形式，内置 FixedFeed 已提供等价实现。

```csharp
using ShantuiYard;

public sealed class MyFillLaw : IFillLaw
{
    public FillRates Compute(float advance, float resistance, float slip,
                             bool stalled, bool filling)
        => new FillRates {
            StartFilling = filling || advance >= .52f,
            Feed = .4f, Lift = .039f, Curl = .065f
        };
}
```

[任务状态机](Runtime/ScoopController.cs)只处理阶段、统一限幅和保护，输入为数值样本。接近、后退和回砂调位走规划与跟踪接口。探料、切入和铲装时停止更新行驶跟踪器，直接协调进给、举升和收斗。两个控制器不会同时向车辆发送指令。换向后重新计算跟踪指令。底层只有 [SandMission](Runtime/SandMission.cs) 调用 `Drive.Drive`。

### 铲取原理和标定

- 物理步长 0.01 s。地形分辨率 257 × 257，网格间距 0.10 m，地坪以下可挖深度为零。砂堆初始坡比 0.66，高度上限 2.25 m。材料为 AGX 的 `sand_1`，密度 1474 kg/m³，黏聚为零。
- 空斗降至举升 −48 mm、翻斗 −35 mm，测空载基线，检查斗刃和底板位置，再对当前车道扫描。探料速度 0.41 m/s，滤波举升合力高于基线 4.4 kN 或滑移超过 20% 持续约 80 ms 时确认接触，接触点必须落在扫描预测带内。
- 进尺由车体速度积分和斗刃相对后轴伸距变化计算。阻力由滤波后的双举升缸合力扣除低位空载基线后除以 110 kN，再限制在 0–1。高阻或轮滑时降低进给、提前抬臂，进尺不足时延迟卷斗。铲入阶段至多以 0.45 m/s 进给。切入结束后继续统计制停与收斗伸距，日志里的最大进尺可高于触发值。
- 举升 70 mm、翻斗 95 mm 为保料称量姿态。退过首次接触位置至少 1.75 m，速度绝对值低于 0.025 m/s，姿态稳定约 0.48 s 后再连续采 100 个物理步。由平均举升合力减去空载 46780 N，再除以 66.8 N/kg 估重。该比例来自本模型静态空斗和单次载砂标定，载荷重心和车身俯仰会改变估计值，不能直接用作实车衡器。
- 无有效坡面、探料无接触、进尺停滞、左右缸不同步、过载、姿态异常、跟踪器失效或称重不足时制动并保持工作装置。当前传感器限定为无遮挡的试验车道，未实现完整激光雷达、相机识别或 SLAM。不要把该控制器用于人员或障碍混行的实车场地。

### 验收和实验记录

[SandLog](Runtime/SandLog.cs) 独立读取 AGX 原生斗重，并对称重末帧颗粒中心做一次斗腔几何检查。两种读数有重叠，不能相加。原生数据不送回铲装或行驶策略。起铲前斗重低于 10 kg，退离后连续 100 个样本的最低值至少 600 kg，极差小于均值的 5%，电缸估重相对误差小于 20%，斗腔内独立统计超过原生均值的 40%，并通过退距和保护检查才算有效。600 kg 是仿真试验通过线，不代表山推额定斗容。

每次 Play 的最新文件写到 `Library/ShantuiYard/scoop.csv` 和 `scoop.json`。CSV 每 5 个物理步和阶段切换时记录，JSON 按物理步汇总。建议通过 `SHANTUI_OUTPUT` 设置不同的输出路径前缀保存多次实验。下列命令从 Unity 项目根目录执行，使用未被 Editor 占用的项目副本。批处理会主动退出，无需 `-quit`。

```bash
export UNITY="$HOME/Unity/Hub/Editor/2022.3.62f3/Editor/Unity"
SHANTUI_CYCLES=3 SHANTUI_OUTPUT="$PWD/Library/ShantuiYard/straight" \
  "$UNITY" -batchmode -nographics -noaudio -projectPath "$PWD" \
  -executeMethod ShantuiYard.Editor.SandTrial.Run -logFile "$PWD/Library/sand.log"
python3 -B Assets/control/ShantuiYard/Python/check_trial.py Library/ShantuiYard/straight.json
```

- `SHANTUI_TRACKING=LPV` 启用可选跟踪器。解释器默认用 `Library/LpvPython/bin/python`，也可指定 `LPV_PYTHON`，依赖见 [LPV_MPC](../LPV_MPC/Python/requirements.txt)。跟踪求解每 0.2 s 更新，铰接角速度在窄直道限制为 ±0.08 rad/s。
- `SHANTUI_FILL=Fixed` 切换固定进尺对照。用 `SHANTUI_CYCLES=1` 测单铲。`SHANTUI_EMPTY=1` 用临时平地试验缺料拦截，该试验预期返回 1 并保存停车原因。
- `SHANTUI_CAPTURE=1` 配合移除 `-nographics` 保存第一轮接近、切入、保料三个阶段的 Unity 渲染画面。重建场景才需 `SHANTUI_BUILD=1`，会覆盖本目录下生成的场景和材质。
- 直接运行 `python3 -B Assets/control/ShantuiYard/Python/check_trial.py` 复核随附报告。验证脚本仅使用 Python 标准库。

### 单舱 Unity 仿真结果

在 Unity 2022.3.62f3 的独立工程副本中，以 0.01 s 步长运行 AGX。表中每斗质量取退离停车后 100 个物理步的 AGX 斗内质量均值。时间包含重新定位和前两次回砂。

| 跟踪与铲装方式 | 第 1 斗 | 第 2 斗 | 第 3 斗 | 仿真时长 | 结果 |
| --- | ---: | ---: | ---: | ---: | --- |
| [直线跟踪，力反馈](Reports/straight.json) | 944.5 kg | 1016.6 kg | 1024.0 kg | 93.71 s | 3/3 通过，复测的 CSV 和 JSON 一致 |
| [LPV-MPC，力反馈](Reports/lpv.json) | 931.4 kg | 748.8 kg | 836.7 kg | 95.90 s | 3/3 通过，求解 250 次 |
| [直线跟踪，固定进尺](Reports/fixed.json) | 1058.1 kg | — | — | 17.74 s | 单斗对照通过 |
| [空舱保护](Reports/empty.json) | — | — | — | 1.20 s | 无有效坡面，保持停车，未进入称重 |

![两种跟踪模式的实际留砂量](Reports/payload.png)

LPV-MPC 第 2、3 斗的峰值滑移率为 61.0% 和 57.9%，直线组最高为 17.5%。建议在同一初始砂面分别记录进尺、峰值滑移率和留砂量，增加重复次数后再比较算法。试验只覆盖单一直道，固定进尺只跑了一斗。另一次将铰接角限制收紧至 ±0.015 rad 的探索试验中，Unity 原生进程崩溃，调用栈涉及 FMOD 音频回调，原因未确认，未计入上述结果。随附 LPV-MPC 配置使用 ±0.025 rad。
