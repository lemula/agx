# 铰接式装载机 LPV-MPC 复现

**山推电缸车型试验**见 [电缸参数与验证报告](Shantui/README.md)。打开 [Shantui_Paper.unity](Shantui/Shantui_Paper.unity) 后按 Play，默认使用 LPV-MPC。

**官方 AGX 车型试验**见 [DL300 与 BedTruck](Official/README.md)。打开 [DL300_Paper.unity](Official/DL300_Paper.unity) 后按 Play，默认运行带载 LPV-MPC。下文的前两个菜单和小型车参数适用于之前的场景。

复现 Song 等人的 *Autonomous Wheel Loader Trajectory Tracking Control Using LPV-MPC*（arXiv 2203.08944v2）。使用工程现有的 Unity 2022.3.62f3、AGX 车辆和场景。按论文第 2～5 节实现离线非线性规划、在线时变误差模型以及三种跟踪器的二维对照。

## 直接在 Unity 运行

在编辑模式选 **Tools → LPV-MPC**，选择下列一项后会自动进入 Play。每次运行一个往返，结束后车辆制动。退出 Play 可重新选择试验。直接按 Unity 的 Play 会运行场景原有逻辑。

| 菜单 | 场景和行为 |
| --- | --- |
| 1 Run site round trip | 打开 `Assets/Scenes/Excavator_Recovered.unity`，原车在场地中部的空闲区域进行空载倒车、前进、倒车、返回。局部坐标原点为初始后轴，X 朝车头，Y 向左。卸料目标是测试位姿 (1.65 m, 1.65 m, 1.25 rad, 0)，卡车静止。 |
| 2 Run loaded yard cycle | 打开 `Assets/control/loader/Validation/LoaderWorkValidation.unity`，使用原有干料堆、物料箱和同型号铲车。先铲料，再从料堆倒出、前进至箱前、举升卸料、退回并驶向料堆。坐标为 (Unity Z, −Unity X)。 |

菜单只在本次 Play 中接管输入，切换场景时按 Unity 提示处理未保存的更改。现场试验暂时关闭卡车外部控制桥和面板，主相机切到俯视，并在 AGX 初始化前将初始轮心调到轮胎半径加 2 mm 的高度。物料场景暂时停用旧任务和 ROS 监督端点。控制器使用原车的铰接、四轮差速、液压缸和制动接口。

Game 窗口显示阶段、段数及控制量，Scene 的 Gizmos 可看青色实测轨迹。结果默认写到项目 `Library/LpvResults/`，同名试验重跑会覆盖上次输出。已验证的样例保存在 [Reports](Reports)。每个场景有逐点 CSV 和汇总 JSON。求解器启动失败可检查 Console 和汇总中的 fault。

## 算法与参数

- [运动学](Python/model.py) 使用后轴状态 `[xr, yr, θ, γ]` 与有符号后轴速度、铰接角速度 `[vr, ω]`。后车架航向角速度为 `(vr sin γ − Lf ω)/(Lf + Lr cos γ)`。前轴位置由后轴加上两个车架方向向量得到。这样无需混用论文式 (1)、(7)、(8) 中的前后轴速度记号。
- [离线规划](Python/plan.py) 用 CasADi/IPOPT 多重射击求解两个单程，每段先倒后进。以欧拉法离散，每步 0.2 s。固定两端状态和起终、换向时的零输入，确定换向时刻后优化换向位置。代价采用二次型，控制权重 diag(1,1)，控制增量权重 8 diag(1,3)。对后轴施加矩形障碍距离、铰接角和控制范围约束。参数集中在 CASES。离线轨迹在 [Routes](Routes)，每段包含 N+1 个状态和 N 个控制量。
- [在线跟踪](Python/tracking.py) 每 0.2 s 沿名义轨迹计算未来 10 步各自的 A、B。用后轴误差递推，前进时把误差经前轴几何雅可比映射到前轴后计入代价，倒车时直接使用后轴误差。换向处截断预览并用停车状态补齐。Q = 8 diag(4,4,3,2)，Qf = 10 Q，R = diag(0.1,0.5)。消去状态后用 OSQP 解 20 维输入修正量，约束每步速度方向、大小、铰接速率和累计铰接角。执行名义输入加第一步修正。
- [Unity 执行](Runtime/LpvRun.cs) 每 20 个 0.01 s 物理步通过 [私有管道](Runtime/LpvSolver.cs) 发送实测状态给 [常驻求解器](Python/worker.py)。求解超时、接触障碍或工位不达标会制动。场内转运四段使用 LPV-MPC，铲入、举升、箱前直行、卸料由分阶段控制和物料反馈完成。使用 AGX 原生铲斗质量和箱内稳定颗粒净增量判定卸料。
- 车辆 Lf = 0.368711 m，Lr = 0.369919 m，控制范围为 −0.18 至 0.32 m/s、±0.25 rad/s。硬地按原车差速驱动的关节读数跟踪。松散地面按轮轴几何角修正关节零位（约 +0.08083 rad），可用铰接角限制在 [−0.33, 0.40] rad，离线规划进一步留出转向余量。场地单程 130+95 步，铲运单程 145+115 步。铲运的去程起点是完成铲入的位置，回程终点是下一次切入前的对位点。
- 场景中的障碍按静态布置处理。矩形距离约束针对参考点，物理接触和箱沿净空另行检查。变更车辆、工位或障碍位置后需更新 CASES 并重新规划。当前试验范围为单车单轮，未验证移动卡车协同避障或料堆变化后的连续循环。

## 验证结果

![轨迹、跟踪误差与质量](Reports/tracking.png)

| Unity / AGX 工况 | 跟踪段平均误差 | 四段终点最大误差 | P95 求解与通信 | 仿真时长 | 障碍接触 |
| --- | ---: | ---: | ---: | ---: | ---: |
| [空载](Reports/recovered.json) | 1.81 cm | 3.34 cm | 1.34 ms | 93.8 s | 0 |
| [铲运](Reports/yard.json) | 2.30 cm | 3.47 cm | 1.37 ms | 169.0 s | 0 |

铲运回读一轮取料 15.57 kg，箱内稳定净增 15.57 kg，斗内残留和记录的撒落均为零。平均误差为跟踪期间后轴实测位置到当前行驶段最近离散参考点的距离均值。终点误差为各段结束时到指定终点的距离。计时包含 Unity 与 Python 往返，不含 AGX 物理步。

[二维对照](Reports/planar.json) 使用论文的 0.5 m 初始横向偏差、每单程 100 步和同一条参考轨迹。仿真对象用 0.01 s 积分，控制周期 0.2 s。LPV-MPC 平均误差 4.93 cm，非线性 MPC 为 4.81 cm，自适应 LTI-MPC 为 7.26 cm。LTI 基线在每次求解中固定当前工作点的线性化矩阵，非线性基线直接预测非线性状态。三者共用状态权重、输入约束和换向时刻。

论文未给出完整原车几何、场地边界、执行器参数和原始轨迹。二维算例依据图 5 近似设置两段轴距各 1.6 m、最大车速 2 m/s、角速度 0.30 rad/s，铰接角 ±0.40 rad。三种控制器的数值对比限于该二维算例，AGX 两项使用本项目的原车尺寸与 LPV-MPC。误差和计时不能直接等同论文表 3 或图 8。

## 重新生成和校验

本机已配置项目专用解释器。若删除 Library，先在项目根目录执行以下两条命令恢复，或在启动 Unity 前将 LPV_PYTHON 设为已有虚拟环境中解释器的绝对路径。

```bash
uv venv --python /usr/bin/python3 Library/LpvPython
uv pip install --python Library/LpvPython/bin/python -r Assets/control/LPV_MPC/Python/requirements.txt
```

以下命令同样从项目根目录执行。前两项分别重建 Routes 与二维对照报告，第三项独立校验本次 Unity 运行的两份日志。省略 check_runs.py 后的目录可检查随代码提供的报告。绘图使用装有 Matplotlib 和 Noto CJK 字体的系统 Python。

```bash
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
Library/LpvPython/bin/python -B Assets/control/LPV_MPC/Python/plan.py
Library/LpvPython/bin/python -B Assets/control/LPV_MPC/Python/compare.py
Library/LpvPython/bin/python -B Assets/control/LPV_MPC/Python/check_runs.py Library/LpvResults
/usr/bin/python3 -B Assets/control/LPV_MPC/Python/plot.py
```

批处理使用 Unity 的 `-batchmode -nographics -noaudio -projectPath <项目路径> -executeMethod LoaderLpv.LpvExperiment.Site` 或将最后一项改为 `LoaderLpv.LpvExperiment.Yard`。编辑器在任务结束时退出，成功码为 0。可用 LPV_OUTPUT 指定测量输出目录。
