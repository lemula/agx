# DL300 与 BedTruck 的 Y 形往返试验

在 Unity 编辑模式下打开 [DL300_Paper.unity](DL300_Paper.unity)，或选择 **Tools → LPV-MPC → 3 Open DL300 paper scene**。按 Play 后先静置 1 秒，再执行 40 秒轨迹。Game 视图白线表示规划后轴轨迹，青线表示实测轨迹。左下角显示阶段、瞬时距离和最后的验收结果。试验结束后保持制动，退出 Play 可复位。

选中 Hierarchy 的 **DL300 | Tracking experiment**，在 **Dl300 Trial → Mode** 中选择 LPV、LTI 或 NL。默认 LPV。每次从编辑模式启动，一次跑一种。数据写到 `Library/LpvResults/official_<Mode>.csv`，同名覆盖。使用当前工程的 `Library/LpvPython/bin/python` 或环境变量 `LPV_PYTHON`。换机器时先按[上级说明](../README.md)配置解释器和 AGX 授权。

## 试验边界

- 按论文图 1、图 5 及表 1、表 2 重建相对位置、工况与采样参数。原始车辆标定、接触材料、路径数据和执行器低层参数没有随论文提供。这里是官方模型上的工程复现，数值只用于本场景内的对照。
- 官方预制体来自 `Assets/import/AGX_loader/Wheel Loader DL300.prefab` 和 `Assets/import/AGX_truck/BedTruck.prefab`。只修改场景实例。固定卡车底盘，保留车厢、侧壁、尾门和底板碰撞。停用移动土体及土体转换区域，启用原车厢的 Solid_Box (4) 底板。
- 起始状态相当于装载机已完成铲装。料堆使用静态 AGX 网格。铲斗内预置 8 个直径 0.30 m 的 AGX 刚体球，随铲斗运动和重力自然卸入车厢。未模拟松散土切入、铲起和连续补料。预装料用于确认运输和卸料，不作土方质量标定。
- [执行器](Dl300Trial.cs) 从前后车架读姿态，以官方变速箱、发动机、制动和 WaistHinge 执行速度与铰接角速度指令。转向关节参考体与模型定义相反，驱动时取负号。举升缸保持预制体初始高位。第 18.6～19.4 秒内检查卸料位置和前车架朝向，满足条件后驱动翻斗缸至 0.19 m，第 20.2 秒回收。翻斗使用独立逻辑，MPC 只负责车辆轨迹。
- 坐标为 Unity X、Z，朝 +X 为零，朝 +Z 为 π/2。后轴参考起点 (6.4, 0)，实际增加 0.5 m 横向扰动。第 10 秒倒至约 (−5.48, −1.31)，第 20 秒前进至 (−1, 6.4)，第 30 秒倒至约 (−5.46, −1.10)，第 40 秒返回料堆。换向点由离线优化求解。
- 前后轴到铰接点的距离分别为 1.5215 和 1.6028 m。名义限幅为 ±2 m/s、±0.30 rad/s、±0.40 rad，关节机械限位 ±25°。AGX 每步 0.01 s，MPC 每 0.2 s 求解一次，预测 10 步。前进跟踪前轴，倒车跟踪后轴。权重与方程见[算法说明](../README.md)。三组共用同一轨迹、初始状态和执行器。

## Unity 2022.3.62f3 与 AGX 实测

| 控制器 | 平均距离 | 卡车工位误差 | 返程终点误差 | 平均控制请求耗时 | 车厢留存 |
| --- | ---: | ---: | ---: | ---: | ---: |
| LPV-MPC | 5.18 cm | 6.50 cm | 8.95 cm | 0.727 ms | 8/8 |
| 自适应 LTI-MPC | 7.70 cm | 11.55 cm | 9.03 cm | 0.639 ms | 8/8 |
| 非线性 MPC | 5.30 cm | 6.53 cm | 9.02 cm | 6.026 ms | 8/8 |

同一场景依次在独立的 Unity 工程副本中运行，每组记录一次完整往返。三组均未检测到装载机碰撞卡车或料堆。LPV 与非线性 MPC 的平均距离只差约 1.2 mm。单一工况不足以判定两者普遍的精度优劣。

## 数据与复跑

[相机预览](../Reports/DL300_view.png) · [曲线](../Reports/official.png) · [统计](../Reports/official.json) · [LPV](../Reports/official_LPV.csv) · [LTI](../Reports/official_LTI.csv) · [NL](../Reports/official_NL.csv)

每份 CSV 有 201 行状态，含初始状态。取 0.2～40 s 共 200 次测量，计算后轴到当前行驶段最近离散参考点的欧氏距离。工位误差单独以 10、20、30、40 秒时后轴到对应目标的平面距离计算，不代表制动后静止误差。耗时取前 200 次控制请求的 C# 到 Python 往返时间，含通信，不含初始化、最后一次诊断请求及 AGX 物理步。

验收采用本项目阈值。全程均值低于 0.20 m，四个工位误差均低于 0.25 m，装载机与卡车及料堆的接触计数为 0，最后 5 秒 8 个物料中心持续位于车厢范围内。对照脚本另检查时间、参考轨迹、方向、指令限幅、机械限位和 200 ms 时限。运行时面板只检查均值、两端工位、接触及结束时的留存数量。

在工程根目录执行以下命令重算报告。需要带 NumPy 和 Matplotlib 的 Python。使用下列命令时先通过 Unity 跑完三个模式。省略数据目录可复核已保存的 Reports。

```bash
/usr/bin/python3 -B Assets/control/LPV_MPC/Python/official_report.py Library/LpvResults
```

批处理使用独立工程或关闭已打开该项目的编辑器。设置 `LPV_MODE=LPV`、`LTI` 或 `NL`，用 Unity 2022.3.62f3 的 `-batchmode -nographics -noaudio -projectPath <项目绝对路径> -executeMethod LoaderLpv.OfficialSetup.Run -logFile <日志路径>` 启动。不要加 `-quit`，入口在仿真完成后自动退出。输出可通过 `LPV_OUTPUT` 指定。只有需要重新生成场景时，才在副本里设置 `LPV_BUILD=1`，它会覆盖此场景及其材质和网格。修改离线参数后使用 `Library/LpvPython/bin/python -B Assets/control/LPV_MPC/Python/plan.py official` 更新轨迹，再重建场景以同步白线。
