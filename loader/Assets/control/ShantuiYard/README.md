# 山推电缸装载机 · 从 S02 干砂舱到 H03 固定料斗

**运行三斗演示**　使用本机 ROS 2 Jazzy 和已授权的 AGX，在 Unity 2022.3.62f3 中打开 **Tools → Shantui Yard → Open ROS 2 haul** 或双击 [ShantuiYardDemo.unity](Scenes/ShantuiYardDemo.unity)，切换到 Game 并点击 Play。面板显示作业状态、料斗净重、求解次数和通过复核的斗数。用 **View yard / Follow vehicle** 切换视角。**STOP** 锁存停车，重新进入 Play 才能开始新任务。

首次使用或改动 ROS 源码后，在本目录运行 `bash ROS2/test.sh` 进行构建和测试。仅构建可用 `bash ROS2/build.sh`。首次 Play 检测不到安装目录时会自动构建。依赖、替换算法的方法和实机接口见 [ROS 2 工作区说明](ROS2/README.md)。

### 控制流程

1. 从空斗、空料斗开始，依次选择 S02 的三条取料线，中心 X 为 0.05、−1.70、1.70 m。每次重新扫描坡脚，至少三列测距有效才能接近。接触后根据举升阻力、轮滑和进尺协调进给、举升及卷斗。退出料堆，静止采样 1 s，用双举升缸力估重。全程不补砂、不重置砂面。
2. 根据实际退离位置与下一条取料线规划 V 形路线。车辆倒车、停稳换向，再前进至料斗前。轨迹跟踪由 LPV-MPC 完成，100 Hz 更新反馈，常规求解周期 0.2 s，预测 10 步。进入砂堆后由铲装律接管进给，运输阶段不执行切入控制。
3. 固定料斗 H03 的进料侧中心在 Unity 平面 (X, Z) = (12.8, −7.8) m，内口宽 4.2 m、深 3.2 m，口沿高 1.45 m。车辆对正后举升，低速直进，停车翻斗、回收、退离，再降臂。复核料斗支承反力增量和空斗估重，满足条件才记一斗。前两斗返回 S02，第三斗在 H03 外停车。料斗净重超过 3150 kg 或剩余高度小于 0.26 m 时禁止开始下一斗。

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
