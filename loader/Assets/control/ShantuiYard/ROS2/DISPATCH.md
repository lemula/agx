# 山推自主铲运 · 从中文任务到返场停车

[双料场景](../Scenes/ShantuiDual.unity) · [规划器](src/shantui_agent/shantui_agent/planner.py) · [工位表与校验](src/shantui_agent/shantui_agent/contract.py) · [执行状态机](src/shantui_yard/shantui_yard/mission.py) · [独立验收](../Python/check_dispatch.py)

在 [ShantuiDual](../Scenes/ShantuiDual.unity) 中，输入物料、斗数和顺序，选好出发位姿后预览。车辆依次完成进场、铲装、称重、运输、卸料、换舱和停车。原 [ShantuiIndoor](../Scenes/ShantuiIndoor.unity) 仍用于 S02 → H03 三斗及动态托盘回归。

| 可直接输入的指令 | 操作顺序 |
|---|---|
| 只铲1斗干砂 | 砂 |
| 先铲两斗碎石，再铲一斗沙子 | 石、石、砂 |
| 先沙子一斗，再石头一斗，最后沙子一斗 | 砂、石、砂 |
| 先石头后沙子，各三斗，交替执行 | 石、砂、石、砂、石、砂 |
| 分别将石头和沙子的物料铲两斗放入对应料仓 | 模型自选首舱，每种连续两斗 |

每个启用的货舱有三条已测绘车道，一轮任务内同一车道只铲一次。可选单料或双料，每种 1–3 斗，共 1–6 斗。其他货舱是静态模型。超量、物料名未知、斗数含混或顺序矛盾时拒绝执行，不会截短任务或改送其他料仓。

## 1. 启动

使用 [ROS 2 工程环境](README.md)、本机已登录的 Codex CLI 和带图形设备的 Unity。此版使用 Linux 编辑器、Python 3 和 Bash。开发机实测 Codex CLI 0.144.5。Unity 的中文界面优先使用 Noto Sans CJK SC。先在 Unity 工程根目录执行下列命令，编译八个 ROS 2 包。

```bash
codex --version
codex login status
bash Assets/control/ShantuiYard/ROS2/test.sh
```

1. Unity 菜单选择 **Tools → Shantui Yard → Open dual yard**，切到 Game，点击 Play。
2. 输入任务。填写后轴中心的 X、Z（m）和朝向（度），也可点击右侧通道选点。0° 朝 +X，90° 朝 +Z。**从停车点出发** 恢复默认值 `(-10, -12.8, 0°)`。
3. 点击 **生成任务预览**。左侧列出每斗工位与坐标。右侧绿色是进入首舱的预计空车路线，紫色是末仓到停车点的预计路线。修改起点只重算路线，修改任务文字需重新生成。
4. 检查后点击 **确认并执行**。观察工位、斗次、料仓读数、实测坡脚、相机和 LPV-MPC 状态。**View yard** 切换总览，**STOP** 终止本轮。停车后退出 Play 再开始新任务。

![六斗交替计划及空车进返场路线预检](../Reports/dispatch-preview.png)

### 起点与停车点

起点可选范围是两排工位之间有 AGX 地面且车体可通过的主通道。X 边界为 −20.45 至 12.78 m，Z 边界为 −25.6 至 0 m。**这是场地边界**，后轴在边界内仍需检查车头、车尾、铲斗、转向和制动余量。料堆内部、料斗背面、跨墙及没有可行通路的姿态不允许发车。

只在仿真开始前放置一次车辆。局部激光配准需要初始位姿先验来消除矩形厂房的方向歧义。后续定位来自激光、轮速和陀螺仪，Unity 真值只用于日志验收。每次切舱保留车辆、料堆和两仓状态。停车点选在 H04 前方通道内，后轴目标 `(-10.00, -12.80)`，朝向 +X。默认关闭横穿托盘，保留障碍检测和局部规划。

### 从 ROS 2 命令行生成计划

在工程根目录打开 Bash，执行以下命令。成功后在同一场景的预览界面按 **读取 ROS 2 计划**，核对指令后确认。该入口是可审计的文件交接，命令行本身不发布车辆命令。生成失败不覆盖上次文件。

```bash
export YARD_ROOT="$PWD"
source Assets/control/ShantuiYard/ROS2/env.sh
printf '%s\n' '分别将石头和沙子的物料铲两斗放入对应料仓' |
    ros2 run shantui_agent plan --preview --output "$YARD_ROOT/Library/ShantuiYard/dispatch.json"
```

也可以在刚才的 Bash 环境中单独预检。下例的内部接口使用弧度，面板和批处理入口使用度。命令仅输出两个空车段的后轴轨迹、预计长度与停车点。

```bash
YARD_START_POSE="4,-15.5,0.4537856" /usr/bin/python3 -B -m shantui_yard.preflight \
    < "$YARD_ROOT/Library/ShantuiYard/dispatch.json"
```

若终端可用而 Unity 提示找不到 Codex，检查启动 Unity 的用户、Node.js 和 PATH。面板会优先查找用户的 `~/.npm-global/bin` 与 `~/.local/bin`。CLI 超时、登录失败、模型调用额外工具、计划冲突或站点不合法均不会自动发车。未指定顺序时不同调用可以产生不同合法计划。

## 2. 从模型选择到实测坐标

借鉴 [RPent 的规划、工具执行与环境反馈分层](https://rpent.readthedocs.io/en/latest/rst_source/development/architecture.html)，实现为独立的 ROS 2 包和本地接口，无需部署 RPent 服务。上层只在发车前请求一次模型，运行中使用实时观测闭环更新。

| 模块 | 输入 | 本轮职责 |
|---|---|---|
| [DispatchPanel](../Runtime/DispatchPanel.cs) | 中文指令或本地计划文件 | 异步预览、合法性初检和人工发车确认。将原始预览快照交给桥，避免文件被替换 |
| [shantui_agent](src/shantui_agent/shantui_agent) | 指令与最小工位表 | Codex 逐斗输出 `source, hopper, lane_x` 选择。只读临时目录、禁用 shell 与联网搜索等工具、无项目文件、无相机帧和运行日志。超时 150 秒 |
| [工位校验器](src/shantui_agent/shantui_agent/contract.py) | JSON 候选技能 | 校验物料、数量、顺序、车道占用、候选坐标与版本。从本地地图展开扫描位、靠仓位和仓中心。执行前独立复核原始字节对应的字段 |
| [preflight](src/shantui_yard/shantui_yard/preflight.py) | 计划与起点 | 面板及 ROS 桥分别校验工位和路线。面板显示空车预计路线，控制器在现场重新规划 |
| [Fusion](src/shantui_yard/shantui_yard/fusion.py) | 激光、IMU、轮速、RGB、当前仓顶视测距 | 从设定的起点先验开始墙面配准。每斗重新读取工位标牌和点云，求五列坡脚距离。切仓使旧目标和深度失效，必须采新帧 |
| [全局规划](src/shantui_planning/shantui_planning/__init__.py) 与 [局部规划](src/shantui_planning/shantui_planning/local.py) | 当前车道、目标仓、实测退斗位置 | 按铰接转向和场地边界生成换向轨迹。返程使用刚卸完的仓和下一斗的车道，保留可行性检查 |
| [LPV-MPC](src/shantui_lpv/shantui_lpv/__init__.py) 与 [Scoop](src/shantui_scoop/shantui_scoop/__init__.py) | 融合状态、参考路线、三缸力、滑移与行程 | 行驶跟踪与力反馈导纳铲装。双料入口独立于原有 OBF 权重，无语言推理进入 100 Hz 回调 |
| [Mission](src/shantui_yard/shantui_yard/mission.py) 与 [驱动](../Runtime/YardDriver.cs) | 经核验的逐斗任务 | 控制器独占车辆指令，依次完成铲装、称重、运输、卸料、验收和返回。错误仓号、容量不足、碰撞或异常锁停 |

模型输入包含任务文本、必要的站点和候选信息、固定操作规则及 JSON 格式约束。车辆坐标与控制量由现场地图和控制器复核。只在 Unity 仿真启用这条入口，未接入实机使能。

### 工位表

地图平面 `(x, y)` 对应 Unity `(X, Z)`，单位 m。扫描位与靠仓位以车体后轴为参考，仓口中心是固定设施坐标。每个料舱首次走中线，第二次选任一侧，第三次走另一侧。换舱保留计数。初始后轴扫描参考点 Z 为 −5.58，朝 +Z。靠仓参考点 X 为 7.00，朝 +X。最终翻斗位置由靠仓控制器逼近 X = 8.70。

| 物料 | 源舱 | 首斗 X | 两侧可选 X | 接收仓 | 仓口中心 (X, Z) |
|---|---|---:|---|---|---|
| 碎石 | S01 | −12.25 | −14.85 或 −9.75 | H04 | (14.50, −12.80) |
| 干砂 | S02 | 0.05 | −2.55 或 2.55 | H03 | (14.50, −7.80) |

入铲坐标分两步形成。模型在允许车道中选横向位置。抵达后，用实测点云的坡脚中位距离加刃口伸距，按融合位姿投影到地图，形成当斗 `toe_x, toe_y`。接触时再用阻力和轮滑确认。新场景的 S01 与 S02 共享 AGX 地形及同一铲斗，分别使用 `gravel_1` 区域和低黏聚干砂，实测体摩擦角 44° 和 39°。S01 采用散粒碎石近似，松散颗粒沿用原项目共用渲染材质。物料识别依赖工位绑定、标牌和外观检查，不支持无标牌的任意材料分类。

### 进场和返场如何执行

- `Prepare` 在原地等车身和铲斗稳定，用激光定位结果规划。若已经到达首舱扫描位则直接进入 `Start`。
- `ToBay` 使用 [空车规划器](src/shantui_planning/shantui_planning/transit.py) 按铰接车模型积分，搜索连续转向的弯道和直线组合。候选按里程、换向次数和对正距离评分，检查两段车体的扫掠边界与制动距离。直接连接失败时尝试在通道内停车中转。搜索不到可行解时停车报错。
- 铲运阶段沿用原有 V 形全局规划和局部绕行。跨舱时按刚卸完的仓与下一斗车道配对。所有进场、换舱和返场路线通过同一 LPV-MPC 跟踪。空车进返场遇动态障碍会让行，连续三次确认通道清空并停稳后恢复，阻塞超过 8 秒则锁停。
- 末斗 `Verify` 称重通过后计数并进入 `ReturnPark`。由实际退斗位置规划到固定停车位。`Parking` 要求位置误差不超过 0.14 m，朝向误差不超过 0.06 rad，铰接角不超过 0.015 rad，速度低于 0.025 m/s 并稳定 50 个控制周期。只有最后进入 `Complete` 才算成功。

更换进返场算法时向 `Mission(transfer=...)` 注入接收 `(start, goal)` 并返回 `tuple[Leg, ...]` 的函数，同步替换 `preflight` 引用。V 形规划、局部规划、跟踪器与铲装策略分别使用 `route`、`local`、`tracker` 和 `scoop` 接口。

### 验收

两仓分别由独立承力结构测量，在任务起点各自去皮。卸料前记录目标仓基线，退开后连续取稳定样本。估重至少 600 kg、实收不低于估重的 90%、残余不超过估重的 5% 才计一斗。任意错误目标、顺序或坐标不会由模型自行纠正后继续执行。离线审计额外检查颗粒质量、另一料仓、定位误差、碰撞、LPV 轨迹和停车状态。

## 3. 复测与结果

在 Unity 工程根目录，交互运行生成 `Library/ShantuiYard/dispatch_run.csv` 和对应 `.plan.json`。独立验收可用以下命令，绘图还需 NumPy 和 Matplotlib。

```bash
out=Library/ShantuiYard/dispatch_run
python3 -B Assets/control/ShantuiYard/Python/check_dispatch.py "$out.csv" "$out.plan.json" --output "$out.report.json"
python3 -B Assets/control/ShantuiYard/Python/plot_dispatch.py "$out.csv" "$out.plan.json" "$out.png"
```

批处理从未被其他 Unity 进程占用的工程根目录运行，需本机 AGX 授权和可用图形环境。此命令明确执行预先核准的计划，跳过交互面板。不能加 `-nographics` 或 `-quit`。原始日志和指令文件留在本机。

```bash
export UNITY="$HOME/Unity/Hub/Editor/2022.3.62f3/Editor/Unity"
# 后轴 X、Z、朝向角（度），省略时从停车点出发
export YARD_SPAWN="4,-15.5,26"
export YARD_OUTPUT="$PWD/Library/ShantuiYard/dual_batch"
export YARD_DISPATCH_PLAN="$PWD/Library/ShantuiYard/dispatch.json"
YARD_TRAFFIC=0 YARD_CAPTURE=1 "$UNITY" -batchmode -noaudio -projectPath "$PWD" \
    -executeMethod ShantuiYard.Editor.YardTrial.Run -logFile "$YARD_OUTPUT.log"
python3 -B Assets/control/ShantuiYard/Python/check_dispatch.py "$YARD_OUTPUT.csv" \
    "$YARD_DISPATCH_PLAN" --output "$YARD_OUTPUT.report.json"
```

### 新版 Unity 连续作业实测

测试使用 Unity 2022.3.62f3、AGXUnity 5.5.1、ROS 2 Jazzy、传感器种子 1173。批处理副本均使用 `-noaudio` 并关闭横穿托盘。表中质量是逐斗稳定称重净增之和，时间为仿真秒。横向误差按后轴真值与 LPV-MPC 参考轨迹计算，包含进返场。所有工况单次运行，不据此估算成功率。

| 输入任务 | 起点 (X, Z, 朝向) | 用时 s | H03 干砂 kg | H04 碎石 kg | 横向 RMSE cm | 停车误差 cm |
|---|---|---:|---:|---:|---:|---:|
| 只铲1斗干砂 | (1, −17.5, 90°) | 81.85 | 930.15 | 0 | 1.60 | 3.49 |
| 先铲一斗干砂，再铲一斗碎石，返回停车点 | (−10, −12.8, 0°) | 176.55 | 924.60 | 905.59 | 1.56 | 4.48 |
| 先石头后沙子，各三斗，交替执行 | (4, −15.5, 26°) | 538.00 | 2703.84 | 2513.46 | 1.58 | 4.29 |

两斗指令由主编辑器面板调用 Codex 生成。第一次批处理中 Unity 在 25.8 s 左右因 FMOD 音频线程异常退出。这次中断未计入表格。仅在临时副本的 `ProjectSettings/AudioManager.asset` 设 `m_DisableAudio: 1`，用同一计划从头完整复跑。第二斗卸入 H04 后倒车 16.51 m 回到停车点。主工程音频设置保持原样。

六斗作业行驶 446.21 m，LPV-MPC 求解 3891 次。六次卸料各自的实收比例为 98.31% 至 99.82%，另一仓的颗粒质量增量均为零。车辆最后从 H03 退斗称重位倒车 17.82 m，后轴停在 (−10.043, −12.800) m，朝向偏差 0.21°。日志连续性、碰撞、图像标牌、点云、称重和停车检查均通过。

![从斜向起点进入首舱，碎石与干砂逐斗交替后返场](../Reports/dispatch-six.png)

### 软件测试

在 Unity 根目录执行以下命令。

```bash
bash Assets/control/ShantuiYard/ROS2/test.sh
source Assets/control/ShantuiYard/ROS2/env.sh
/usr/bin/python3 -B -m pytest -p no:cacheprovider -q Assets/control/ShantuiYard/Python/test_dispatch_audit.py
/usr/bin/python3 -B Assets/control/ShantuiYard/Python/check_transit.py
```

通过 `ros2 run shantui_agent plan` 输入“先铲两斗碎石，再铲一斗沙子，完成后回到停车点”，得到 S01、S01、S02 三步计划，车道 X 为 −12.25、−14.85、0.05 m。这一条只检查计划生成。

ROS 2 八个包共 388 项测试通过。计划契约本地测试枚举了两种物料各不超过三斗的 68 种非空序列，另有 5 项日志审计测试。抽样脚本使用种子 1173，从 200 个随机位姿中筛出车身位于可行驶边界内的 166 个。对两个首舱目标共求解 332 条路线，全部找到路径。前 12 个起点的 24 条路线另用 100 Hz 运动学模型闭环跟踪，最大到位误差 2.37 cm。此项只检验运动学，未模拟轮胎、颗粒和传感器。

## 历史四斗记录

以下两轮属于旧版从首舱直接起步、卸料后在仓外停车的记录。复核旧 CSV 时在两个 Python 命令末尾加 `--legacy`。新版默认要求验证进场与返场，不接受旧日志替代。

### 原句任务的一次独立 AGX 连续运行

本次 Codex 计划先砂后石。Unity 2022.3.62f3、AGXUnity 5.5.1、ROS 2 Jazzy，默认传感器种子 1173，关闭横穿托盘。每斗重新测量，四斗之间不复位。共 325.96 仿真秒，LPV 求解 2,344 次，后轴真值横向跟踪 RMSE 为 0.0140 m。无碰撞，非目标仓颗粒增量为零。

| 斗次 | 工位 | 实测坡脚 (X, Z) m | 倾倒开始 s | 稳定净增 kg |
|---:|---|---|---:|---:|
| 1 | S02 → H03 | (0.051, 2.197) | 40.68 | 959.52 |
| 2 | S02 → H03 | (−2.556, 2.196) | 116.79 | 913.65 |
| 3 | S01 → H04 | (−12.260, 2.195) | 211.25 | 915.30 |
| 4 | S01 → H04 | (−14.846, 2.196) | 313.73 | 854.22 |

H03 卸料净增合计 1,873.17 kg，H04 合计 1,769.52 kg。第一斗靠仓中已有 1.474 kg 颗粒落进 H03，单列为倾倒前到料，不重复计入翻斗增量。末帧秤读数分别为 1,874.668 kg 和 1,769.289 kg，受滤波及读数波动影响。上述数据代表一次运行，未估计跨种子成功率。

![同一台山推从两种料堆连续转运至两个料仓的轨迹和秤曲线](../Reports/dispatch.png)

### 反向任务复测

用 ROS 2 命令行输入“先石头后沙子，各铲两斗放入对应料仓”，模型选择的四条车道 X 依次为 −12.25、−9.75、0.05、−2.55 m。两个并行测试副本运行期间遇到过 Unity 音频线程崩溃和仿真停滞，中断记录均未拼接或计入通过结果。随后单独启动隔离工程并关闭该副本的音频，完整执行一次先石后砂任务。仿真用时 311.78 秒，H04 净增 1,732.43 kg，H03 净增 1,880.67 kg，真值横向跟踪 RMSE 为 0.0178 m，四斗均通过独立验收。两次任务的次车道、运行条件和作业顺序均有差异，耗时不能直接作为某个顺序更优的证据。

两轮完整试验覆盖相同的执行控制链。随后新增了发车前的全部工位组合路线预检，并以两份真实计划分别测试到 ROS 2 桥就绪。Unity 编辑器另行验证了中文界面、Codex 实际生成、读取命令行计划和确认启动。当前仅在仿真验证，未在实车执行。
