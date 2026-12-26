# 山推装载机的任务智能体与铲装策略接口草案

[现有算法与流程](../ALGORITHMS.md) · [控制工程](README.md) · [传感器](INDOOR.md) · [路径与避障](AVOIDANCE.md)

**设计状态**　已在独立场景 [ShantuiDual](DISPATCH.md) 实现启动前指令解析、多斗顺序调度、实时雷达选点、入铲姿态规划、双仓铲运和满仓返场。下文保留后续研究草案，所列 Action、斗间模型决策和残差 SAC 尚未实现。原 [ShantuiIndoor](../Scenes/ShantuiIndoor.unity) 仍由原有状态机执行 S02 干砂至 H03 的三斗任务。

## 1. 控制权

| 所属模块 | 责任 | 边界 |
|---|---|---|
| 拟增 `shantui_agent` 节点 | 规则或多模态模型将操作指令转成目标草案，按事件提出下一斗技能 | 不发布 `command`，不改执行参数和故障锁存，不直接调用设备 |
| `shantui_interfaces` | 增补任务、证据、建议和回执类型 | 保持现有 [YardState](src/shantui_interfaces/msg/YardState.msg) 与 [YardCommand](src/shantui_interfaces/msg/YardCommand.msg) 兼容 |
| `shantui_yard` | 校验目标、管理唯一活动任务、核算实收、选择生效技能、执行联锁 | [Controller](src/shantui_yard/shantui_yard/node.py) 保留车辆指令唯一发布权 |
| `shantui_planning` 与 `shantui_lpv` | 规划路径、动态避障和轨迹跟踪 | 不依赖模型服务或语言文本 |
| `shantui_scoop` | 仅在 `Cut/Fill` 调用本地策略，维持导纳参考、动作掩码和原行程积分 | 不解释指令，不决定目标达成，不改变公共保护 |

仿真采用[室内桥](src/shantui_yard/shantui_yard/indoor_bridge.py)创建的 `/simulation/yard_<pid>` 命名空间。由启动器将名称和域传给外部节点。模型服务和任务通信在控制回调外运行，控制器在 100 Hz 帧边界读取经过校验的不可变快照。仿真与设备连接分别配置，模型进程不持有车辆使能权限。

## 2. 消息与生命周期

以下名称相对所在命名空间。只由执行器生成运行标识、截止时刻、可用动作和回执。所有数值须有限，单位采用 SI。

| 名称与拟增类型 | 必需信息 | 接收规则 |
|---|---|---|
| `task/execute` · `ExecuteTask.action` | 目标含 `schema, run_id, task_id, revision, source, material, destination, goal, on_no_room`。反馈含阶段、已验收斗数、实收 kg。结果含终态和原因 | 沿用启用的物料和对应料仓，指定正整数斗数或设定最低实收量及斗数上限。未核准、歧义和不支持的指令不得启动 |
| `agent/evidence` · `EvidenceFrame` | 任务键、`decision_id, snapshot_tick, expires_tick`、测量来源和有效位、阶段、合格回执摘要、可用技能、只读图像引用 | 关键事件可靠传输，按运行和决策编号隔离。过期图像不可证明当前工位和通行条件 |
| `agent/proposal` · `SkillProposal` | 完整任务与决策键、快照与截止 tick、单一 `skill`、有限原因码、证据编号 | 核对本地签发的有效期与证据，实时复核许可。拒绝重复、跨版本、过期、额外动作参数和未知技能 |
| `task/events` · `TaskEvent` | 任务键、事件序号、tick、事件类型、接受或拒绝原因、必要时含卸料回执 | 可靠传输，重复接收无副作用。重启后先对账再恢复 |

### 启动和斗间决策

1. 任务开始前独立校验指令中的工位、数量、单位、否定和停止条件。物料与站点的最终核验仍由[传感器融合](src/shantui_yard/shantui_yard/fusion.py)在原阶段执行。
2. `EXACT_BUCKETS` 按验收斗数结束。`MIN_RECEIVED_KG` 按合格净增累计结束，允许一整斗超出下限。达到斗数上限仍不足时返回 `LIMIT_UNMET`。`FULL` 和 `FAULT` 单独记录。
3. 在 [Mission](src/shantui_yard/shantui_yard/mission.py) 的 `Tip` 前保存秤基线和唯一 `tip_seq`。`Verify` 原稳定窗口、净增及残留检查全部通过后，按 `(run_id, task_id, tip_seq)` 提交一次。任务改版不得重复入账。`hopper_gain` 是跨帧状态，禁止逐帧求和。
4. 目标、容量和保护由确定性执行器计算。需要下一斗时才在退开、静止、空斗且姿态合格的边界进入拟增 `Review`。当前 [Unity 驱动](../Runtime/YardDriver.cs) 收到 `hold` 或 `done` 会结束运行。非终态等待应设置 `hold=false, done=false`、非空阶段、零车速和零铰接角速度，保持合格的电缸行程和持续反馈。
5. 候选限定 `NEXT_NOMINAL`、`NEXT_TRACTION`、`NEXT_SHALLOW`、`RECHECK`、`REQUEST_OPERATOR`。由执行器映射到已验证配置，下一斗重新选定。复核仅补充测量，不撤销故障或重复记账。超时且证据足够时转确定性规则，否则停止并请求确认。
6. 取消和变更请求在执行器确认的安全边界处理。不得借取消强制跳过满载、越斗沿、卸料或验收阶段。急停独立于任务通道。

## 3. 可替换铲装后端

[Scoop](src/shantui_scoop/shantui_scoop/__init__.py) 继续使用策略的 `reset()`、`observe(m, scoop)` 和 `law(advance, resistance, slip, stalled, filling)`。适配器只向推理器传入白名单测量和固定模式。导纳决定 `engage`，新策略只建议有界进给、举升和翻斗速率残差。`Cut` 仅进给有效，`Fill` 开放三项。退出学习阶段、复位或推理失效时清除残差。

- 控制层保留原限幅、协调退出和伺服约束。`YardCommand.speed` 以 m/s 表示，`rate` 以 rad/s 表示，`lift` 和 `curl` 为以 m 表示的目标行程。
- 新增显式 `fill_backend=admittance|residual_sac`。在本地配置和 ROS 参数合并后拒绝与 OBF 权重、预测器或动作扰动冲突的配置。训练器与在线控制分离。
- 改造前需解除 `fill_law is not None` 与 OBF 专用门限的绑定。过载计数、姿态限制、切入深度上界和可用模式由执行器的公共配置决定。策略对象不得扩展保护容忍度。
- 摄像头、融合、电缸和秤提供决策依据。仿真真值、颗粒统计与注入故障标签只供隔离审计。

## 4. 合入前的回归检查

- 同一测量回放下，零残差与导纳逐帧输出一致，切换策略不改变保护判据。
- 断开语言服务、延迟或重放消息，控制心跳和联锁仍工作，旧建议不生效。
- 连续三斗保留原脚本回归。目标可变时同步更新 Unity 终态、桥接反馈、感知阶段表和独立验收脚本，不能只改指令文本。
- 复核期间无重复净增，重连后不重复倾倒。故障样例同时检查控制节点、传感桥和 Unity 终止记录。
