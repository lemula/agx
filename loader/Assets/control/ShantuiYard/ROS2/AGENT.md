# 山推装载机的 ROS 2 任务闭环 · P0

[双料场景操作](DISPATCH.md) · [控制工程](README.md) · [传感器](INDOOR.md) · [路径与避障](AVOIDANCE.md)

在 [ShantuiDual](../Scenes/ShantuiDual.unity) 中，操作员核准整单，智能体逐斗查询现场、调用技能并接收实收回执。调度单位是一斗。明确允许自由排序时，模型可以根据两仓的重量重新选择下一斗。原 ShantuiIndoor 三斗演示沿用原控制流程。

## 1. 运行方法

从 Unity 工程根目录运行 `bash Assets/control/ShantuiYard/ROS2/test.sh`。消息类型有更新，须重新构建。确认本机 Codex CLI 已登录。Unity 选择 **Tools → Shantui Yard → Open dual yard**，进入 Game 并点击 Play，保持 **大模型闭环** 开启。

1. 输入“碎石和干砂各两斗，顺序不限”，选择起点，点击 **生成任务预览**。检查来源、料仓、斗数和起点，再点击 **确认并执行**。
2. 观察首斗的卸料和退车。停稳验收后进入 `Review`。界面显示当前技能、选择来源和计划版本。只有剩余队列实际换序时版本才增加。
3. 对照指令可用“先碎石后干砂，各两斗，交替执行”。固定和交替顺序逐斗走同一套服务，控制器只给出一个合法选项。只写“各两斗”也会锁定预览顺序。单料任务按剩余斗数或仓容结束。

启动 Unity 前可设置环境变量 `YARD_AGENT`。交互默认 `codex`，批处理默认 `off`。选择 `rules` 按最低仓重决定下一斗，选择 `off` 使用原预览队列执行。该设置只控制执行期。通过文字新建预览仍需 Codex，也可以读取已有的有效计划。对照实验用同一份核准文件，并为每轮指定不同的 `YARD_OUTPUT`，以免覆盖记录。

## 2. 模块、接口与控制权

```mermaid
flowchart LR
  U[中文任务与预览确认] --> M[Mission 与 SkillSession]
  Y[Unity / AGX] --> F[ROS 2 传感器融合]
  F --> M
  M -->|请求、进度、实收、终态| A[Advisor]
  A -->|查询现场| M
  A -->|可选货舱与称重摘要| L[Codex 或规则]
  L -->|下一货舱| A
  A -->|调用一个技能| M
  M --> P[规划、避障、LPV-MPC、铲装]
  P --> C[Controller]
  C -->|YardCommand| Y
```

| 相对名称 | 类型 | 含义 |
|---|---|---|
| `agent/environment` | [GetEnvironment.srv](src/shantui_interfaces/srv/GetEnvironment.srv) | 读取作业阶段、剩余量、实收、最近回执、可选货舱和生效窗口。另含实时融合状态、两仓秤、障碍物及各舱最近一次雷达剖面与采样 tick。未观测的剖面为空 |
| `agent/call_skill` | [CallSkill.srv](src/shantui_interfaces/srv/CallSkill.srv) | 提交运行号、版本、决策号、快照 tick、技能、来源舱和选择来源。`queued` 表示入队，控制器复核后才发布 `accepted` |
| `task/events` | [SkillEvent.msg](src/shantui_interfaces/msg/SkillEvent.msg) | 可靠发布 `request → query → accepted → progress → receipt` 等事件，以及撤销、容量联锁和终态。按运行号和事件序号对账 |

- [Advisor](src/shantui_agent/shantui_agent/runtime.py) 是独立 ROS 2 客户端节点。收到请求后查询现场，核对最近一次实收与任务版本，在工作线程中调用[选择策略](src/shantui_agent/shantui_agent/decision.py)。模型仅收到可选来源、对应仓号、剩余斗数、仓重和上次实收摘要。原始点云、位姿、图像和项目日志留在本地。
- [SkillServer](src/shantui_yard/shantui_yard/skill_server.py) 提供通信和异步事件记录。[SkillSession](src/shantui_yard/shantui_yard/skills.py) 只负责权限、队列、快照和记账，可以独立测试。[Mission](src/shantui_yard/shantui_yard/mission.py) 驱动作业阶段，保留轨迹、避障、铲装、满仓和停车检查。[Controller](src/shantui_yard/shantui_yard/node.py) 独占车辆命令发布权。
- 仿真中节点共享一个 ROS 2 进程与单线程执行器，控制周期为 10 ms 仿真时间。语言推理及日志写盘独立运行。模型无车速、铰接角速度、电缸行程、工位坐标或解除联锁的接口。Unity 根据实际技能选择切换称重通道，独立检查首舱、物料配额和固定顺序。

### 一斗的生命周期

1. **批准范围**。发车前预检路线，第一斗锁定预览首舱。后续仅在明确授权自由排序、候选可用且剩余量为正时允许换序。选定项移到待执行队列首位，其他项相对次序保持。映射固定为 S01 碎石 → H04、S02 干砂 → H03。
2. **执行技能**。`HAUL_ONE` 覆盖驶入、重新扫描、入铲、称重、运输、靠斗、卸料、退开和验收。子阶段通过事件反馈。独立调用翻斗或跳过验收均不在接口范围。卸料前记录基线，退开静止后取 100 帧，仓重极差须小于 25 kg，净增须达到车载估重的 90%，残留不得超过估重的 5%。一斗只用一次 `receipt` 更新实收和配额。
3. **斗间复核**。在运输姿态停稳进入 `Review`，车速及铰接角速度指令为零，继续处理传感器、急停和过载保护。决策使用请求时冻结的仓重，服务另附最新状态。执行前复核决策键、期限、姿态、双仓秤和容量。重复、旧版、越权或来源不匹配的调用均会拒绝。
4. **选择和降级**。仅一个可选动作时标记 `forced`。多个候选时 `codex` 优先给较轻料仓补料。运行期调用上限 30 秒，模型失败或返回非法内容时按当前允许的第一项降级并标记 `fallback`。超过 4000 个仿真 tick 或真实时间 40 秒仍未完成有效决策时进入故障保护。预览生成失败不会发车。
5. **返场**。完成任务后调用 `RETURN_PARK`，到位并停稳才记 `Complete`。若还有任务且当前仓不再满足一斗余量或净空，容量联锁可直接取消待决请求并返场，停稳后记 `Full`。单仓上限 4500 kg，预留 1350 kg，净空下限 0.26 m。故障停车单独记 `Fault`。

### 在运行中只读查询

从工程根目录打开 Bash，使用与仿真一致的域。若有多个现场，从列表中选择本次进程的命名空间。

```bash
source Assets/control/ShantuiYard/ROS2/env.sh
export ROS_DOMAIN_ID="${YARD_SIM_DOMAIN:-84}" ROS_AUTOMATIC_DISCOVERY_RANGE=LOCALHOST
ros2 service list | grep '/agent/'
ns=$(ros2 service list | sed -n 's|/agent/environment$||p' | head -1)
ros2 service call "$ns/agent/environment" shantui_interfaces/srv/GetEnvironment '{}'
ros2 topic echo "$ns/task/events" shantui_interfaces/msg/SkillEvent
```

### 离线验收

从工程根目录执行。默认输出前缀为 `Library/ShantuiYard/dispatch_run`。独立验收重建原始批准队列，对照每次选择、回执、仓重、物料、控制轨迹和终态。下例要求每个接受的技能都有环境查询，且至少一次真实 Codex 换序。固定任务和未发生换序的合法任务去掉 `--require-replan`。

```bash
run=Library/ShantuiYard/dispatch_run
/usr/bin/python3 -B Assets/control/ShantuiYard/Python/check_agent.py \
  "$run.csv" "$run.plan.json" "$run.agent.jsonl" \
  --require-query --require-replan --output "$run.report.json"
/usr/bin/python3 -B Assets/control/ShantuiYard/Python/plot_agent.py \
  "$run.report.json" "$run.png"
```

批处理复测沿用[现有 Unity 命令](DISPATCH.md#3-复测与结果)，在启动 Unity 时设置 `YARD_AGENT=codex YARD_TRAFFIC=mixed YARD_CAPTURE=1`，传入允许自由排序的已核准双料计划，验收时把 `run` 改成对应的 `YARD_OUTPUT`。加 `--replay` 从采集的原始雷达帧重新计算入铲点和角度。加 `--require-crossings` 核验两种物料首次出舱各自发生横穿冲突、绕行并回归原轨迹。单料和无交通对照不加后一个参数。绘图需 Matplotlib 和中文字体。

## 3. Unity 仿真验证

使用 Unity 2022.3.62f3、AGXUnity 5.5.1 和 ROS 2 Jazzy，在隔离的 ShantuiDual 工程副本中运行带图形设备的批处理。表中质量按验收回执净增求和，时长为仿真时间。查询次数只统计决策窗口内的有效查询。Codex 次数只统计运行期被接受的模型选择。

| 任务 | 核准预览 | 实际交付 | H04 碎石 / H03 干砂（kg） | 查询 / Codex / 调序 | 停稳终态与时长 | 停车误差 |
|---|---|---|---:|---:|---|---:|
| 碎石先行 | 石 → 石 → 砂 → 砂 | 石 → 砂 → 石 → 砂 | 1746.05 / 1874.87 | 5 / 2 / 1 | Complete · 383.25 s | 4.72 cm |
| 干砂先行 | 砂 → 砂 → 石 | 砂 → 石 → 砂 | 897.85 / 1839.54 | 4 / 1 / 1 | Complete · 246.95 s | 4.53 cm |
| 容量联锁 | 干砂 × 8 | 干砂 × 4 | 0.00 / 3625.43 | 4 / 0 / 0 | Full · 288.06 s | 3.32 cm |

![四斗预览与实际服务顺序、仓重回执](../Reports/agent-loop.png)

- **碎石先行**。输入“碎石和干砂各两斗，顺序不限”，Codex CLI 生成初始预览。从 `4,-15.5,26` 出发，传感器种子 1173。首斗 H04 实收 881.46 kg，H03 仍空。Codex 随后改选 S02，计划版本从 0 变为 1。第三斗由模型选择 S01，沿用已更新的顺序。第四斗只有 S02 可选。
- **干砂先行**。以本地工位表构造“干砂两斗和碎石一斗，顺序不限”的核准预览。从 `0.05,-5.58,90` 出发，种子 1174。首斗 H03 实收 908.51 kg 后，Codex 改选 S01。独立 ROS 2 客户端在第二斗出舱时查询到了上斗回执、两舱剖面、当前仓和障碍物。
- **满仓提前返场**。预置“干砂铲8斗”，起点同干砂先行，种子 1173，关闭横穿托盘。第 4 斗后 H03 秤读数 3625.36 kg，超过 3150 kg 续装线。联锁终止余下 4 斗，直接下发返场。单一物料的决策无需模型推理。
- **独立复核**。按 11 次卸料回执及 253 条阶段切换反馈核对 Unity 轨迹，回放每斗入铲前与出铲后的雷达帧。两个双料任务均完成两次移动托盘绕行并回到原轨迹。采样间隔最大 50 ms，按表中顺序，最小采样间距分别为 1.29 m 和 1.30 m。两轮均无接触记录。
- **测试边界**。8 个 ROS 2 包共通过 540 项测试，另有 49 项 Python 验收测试。覆盖延迟推理时的反馈与急停、重放和越权请求、过期决策、无效仓重、回执篡改及满仓联锁。另一次四斗复测在第二斗靠仓时停止推进，最后一条采样在 173.85 s。退出日志涉及 AGX 地形颗粒处理，根因未确认。表中列出相同起点和种子重跑后的完整结果。当前验证限于仿真，未接入实机。

## 4. 后续研究草案 · 可替换铲装后端

以下为后续实验，P0 保持现有导纳铲装。按净重设定任务、断点恢复和残差 SAC 尚未实现。

[Scoop](src/shantui_scoop/shantui_scoop/__init__.py) 继续使用策略的 `reset()`、`observe(m, scoop)` 和 `law(advance, resistance, slip, stalled, filling)`。适配器只向推理器传入白名单测量和固定模式。导纳决定 `engage`，新策略只建议有界进给、举升和翻斗速率残差。`Cut` 仅进给有效，`Fill` 开放三项。退出学习阶段、复位或推理失效时清除残差。

- 控制层保留原限幅、协调退出和伺服约束。`YardCommand.speed` 以 m/s 表示，`rate` 以 rad/s 表示，`lift` 和 `curl` 为以 m 表示的目标行程。
- 新增显式 `fill_backend=admittance|residual_sac`。在本地配置和 ROS 参数合并后拒绝与 OBF 权重、预测器或动作扰动冲突的配置。训练器与在线控制分离。
- 改造前需解除 `fill_law is not None` 与 OBF 专用门限的绑定。过载计数、姿态限制、切入深度上界和可用模式由执行器的公共配置决定。策略对象不得扩展保护容忍度。
- 摄像头、融合、电缸和秤提供决策依据。仿真真值、颗粒统计与注入故障标签只供隔离审计。

## 5. 后续策略合入前的回归检查

- 同一测量回放下，零残差与导纳逐帧输出一致，切换策略不改变保护判据。
- 断开语言服务、延迟或重放消息，控制心跳和联锁仍工作，旧建议不生效。
- 连续三斗保留原脚本回归。目标可变时同步更新 Unity 终态、桥接反馈、感知阶段表和独立验收脚本，不能只改指令文本。
- 复核期间无重复净增，重连后不重复倾倒。故障样例同时检查控制节点、传感桥和 Unity 终止记录。
