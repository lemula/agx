# 铲车铲运和入箱控制

打开 [LoaderWorkValidation.unity](Validation/LoaderWorkValidation.unity)，进入 Play 后开始自动铲运。Loader Work Yard 对象中的 LoaderYard 保存料堆、物料箱、工位与循环数。面板可暂停或继续当前步骤。退出 Play 后重新进入会恢复初始料堆与空箱。

场景使用现有目标铲车 Prefab 的刚体、轮胎、关节和切削刃。作业控制、导航、计量和 ROS 通信在本目录独立实现，场景实例禁用了原驾驶输入控制器。独立验证场景有 AGX 可变形干料堆和实体料箱。物料由切削刃铲取，经翻斗与重力落入箱中。

## 控制模块

- LoaderMission 按作业顺序执行对位、切入、收斗、倒车、带料转运、箱前举升、停车卸料、退箱与回位。故障和暂停优先于作业动作。
- LoaderActuation 在 AGX 物理步前读取地速、关节与液压缸行程，按铰接运动学分配四轮速度。高位进退保持低速直行，并检查前轮与箱沿、斗口与箱体净空。
- LoaderNavigation 采用后轴参考与前后车架铰接模型。平行工位可用包含终端直线的平滑曲线，普通绕行采用固定行驶方向的 Hybrid A*。局部路径以 2 Hz 搜索横向偏移，跟踪以 10 Hz 对速度、铰接角速度候选做滚动预测。
- LoaderMaterialLedger 读取 AGX 铲斗内质量、地形固体质量及颗粒实际位置和速度。卸料须满足斗内减重与箱内稳定净增量两项条件。每轮记录源区、斗内、箱内、撒落量与质量账差。
- 用 Unity 菜单 **Tools → Loader Work → Build AGX Validation Scene** 可重建场景及本目录相关资产。

地图转换为 `(ROS x, ROS y, ROS z) = (Unity z, -Unity x, Unity y)`。从目标模型轮心与铰接销得到前、后半轴距约 0.369 m。取料对位根据当前料堆高度更新。

原翻斗行程在仿真中留下明显残留。验证场景实例将正向行程上限标定到 0.073 m，卸料目标 0.069 m，并根据斗口包络设置箱沿。实车行程需要独立测定。

## ROS 2 监督接口

独立场景可直接运行。需要 ROS 授权时，在 Loader Work Yard 上勾选 LoaderRosEndpoint 的 Require External Reservation 后进入 Play。回环 UDP 默认端口为 15110（权限）和 15111（反馈）。已占区任务收到的权限心跳停更 0.3 s 后进入制动保持。

```bash
cd "$(git rev-parse --show-toplevel)/loader/Assets/control/loader"
source /opt/ros/jazzy/setup.bash
export ROS_DOMAIN_ID=44
/usr/bin/python3 ROS2/supervisor.py
```

- `/loader/work/state` 发布阶段、载荷、箱内质量、预约和故障。
- `/loader/ground_truth/odometry` 和 `/loader/joint_states` 发布 AGX 回读。独立启动可传 `--ros-args -p publish_clock:=true`。
- `/loader/work/reserve`、`/loader/work/pause` 使用 `std_srvs/srv/SetBool`。由协调方确认相关工位空闲后授权，并在故障或失联时保留可能已占用的区域。
- 协调方复核任务和区域后，在车辆制动静止时调用 `/loader/work/acknowledge_link` 解除断联保持。
- 当前规划和执行运行于 Unity。正式双卡车协同还需把预约接口接入共享区调度，在原场景标定卸料区与收料箱，再验证卡车卸料后的散料转运。

## 批量试验

从 Unity 2022.3.62f3 打开项目副本运行，结果和日志写到 Assets 目录外。AGX 使用单一的批处理步进，物理步长为 0.01 s。

```bash
LOADER_WORK_CYCLES=10 LOADER_WORK_RESULT=/tmp/loader_result.json \
LOADER_WORK_TRACE=/tmp/loader_trace.csv \
Unity -batchmode -nographics -noaudio -projectPath /tmp/loader_work_project \
  -executeMethod LoaderWork.Editor.LoaderBatch.Run -logFile /tmp/loader_work.log

/usr/bin/python3 Tools/evaluate.py /tmp/loader_result.json --cycles 10
```

`LoaderWork.Editor.LoaderFaultChecks.Run` 执行箱满等待、行驶中暂停制动和恢复检查。10 轮试验的物料账目、轨迹和专项测试见 [Unity/AGX 验证报告](Validation/Reports/README.md)。
