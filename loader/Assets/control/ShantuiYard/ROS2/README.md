# 山推电缸装载机的 ROS 2 铲运控制

ShantuiIndoor 默认运行[局部规划和动态绕行](AVOIDANCE.md)，感知、定位与设备适配器见[室内传感器闭环](INDOOR.md)。以下内容介绍通用构建方法和 ShantuiYardDemo 对照场景。

当前任务固定为从 S02 的干砂堆装入 H03，连续 3 斗后收斗退车、降到运输位并停车。控制算法均在 ROS 2 进程中运行。Unity 驱动与控制节点间只有一对测量和指令话题。100 Hz 控制循环内部组合四个算法库，避免为每个步骤引入进程、转发队列和额外的时钟。

## 本机验证环境

使用 Ubuntu 24.04、ROS 2 Jazzy、Python 3.12、Unity 2022.3.62f3、AGXUnity 5.5.1 和 AGX Dynamics 2.41.1.2。编辑器需要本地 AGX 安装和有效授权。以下命令从 `loader/Assets/control/ShantuiYard/ROS2` 执行。

```bash
bash test.sh
source env.sh
ros2 pkg list | grep '^shantui_'
```

`test.sh` 包含编译和测试。只编译时执行 `bash build.sh`。首次 Play 如果找不到编译结果会触发构建。**每次修改 ROS 源码后、进入 Play 前重新构建**，防止旧的安装目录继续被加载。构建产物保存在隐藏目录，Git 不追踪它们。测试需要本机 DDS 可用，使用虚拟设备和独立的仿真命名空间。

本工作区已配置 OSQP。`env.sh` 用系统 Python 运行 ROS，并优先采用发行版 NumPy 和 SciPy，随后从 `LPV_PYTHON` 指向的 Python 环境补充 OSQP。默认查找 Unity 项目下的 `Library/LpvPython/bin/python`。新环境需安装 Jazzy、colcon、ament、标准 ROS 接口生成器、pytest、NumPy 和 SciPy。也可在上述基础上为此工程单独安装 OSQP。

```bash
/usr/bin/python3 -m venv --system-site-packages ../../../../Library/LpvPython
../../../../Library/LpvPython/bin/python -m pip install -r requirements.txt
bash test.sh
```

## 代码与替换点

| ROS 2 功能包 | 作用 | 实验入口 |
| --- | --- | --- |
| [shantui_interfaces](src/shantui_interfaces/msg) | 测量、命令和状态的类型定义 | 改驱动时保持消息契约 |
| [shantui_perception](src/shantui_perception/shantui_perception/__init__.py) | 五列坡脚检测、滑移及缸力滤波、静态估重 | `SandSensor`、`toe_range`、`estimate_kg` |
| [shantui_planning](src/shantui_planning/shantui_planning/__init__.py) | 生成铰接车的分段 V 形路径、直线速度预览 | `plan` 和 `lane` |
| [shantui_lpv](src/shantui_lpv/shantui_lpv/__init__.py) | 按实测进度投影，滚动求解速度和铰接角速度 | `Tracker.start/step/straight` |
| [shantui_scoop](src/shantui_scoop/shantui_scoop/__init__.py) | 探料、切入、提臂、卷斗、退出、称重 | `Scoop(travel, law=..., sensor=..., max_advance=...)` |
| [shantui_yard](src/shantui_yard/shantui_yard) | 作业编排、卸料、联锁、唯一指令发布和仿真适配 | `Mission(tracker=..., route=..., scoop=...)` |

[任务状态机](src/shantui_yard/shantui_yard/mission.py) 在铲装和运输阶段切换同一个底层车辆控制出口。可以用工厂函数传入不同铲装律，或者以独立的 `Tracker` 替换跟踪控制器。要实验替代实现，只需在 [Controller](src/shantui_yard/shantui_yard/node.py) 构造 `Mission` 时传入对应参数。所有模块以米、秒、弧度、牛顿、千克为单位。

LPV-MPC 使用[共享模型和求解器](../../LPV_MPC/Python)。构建时将 `model.py` 和 `tracking.py` 安装到算法包，避免运行机依赖 Unity 的目录结构。独立部署时同步这两个文件，确保 `LinearMPC` 支持 `yaw_weight`。替代跟踪器需在 `straight` 中接收 `precision=True` 以区分靠斗和入砂。见[末段控制与复测](AVOIDANCE.md)。重新编译时可以通过 CMake 指定源文件目录。

```bash
bash build.sh -DLPV_SOURCE=/absolute/path/to/LPV_MPC/Python
```

## 仿真与设备接口

- [Unity 驱动](../Runtime/YardDriver.cs) 读取传感器，通过本地标准输入输出与 [bridge.py](src/shantui_yard/shantui_yard/bridge.py) 同步。桥接节点发布 `state`，控制节点订阅并通过 `command` 返回相同序号的命令。仿真命名空间为 `/simulation/yard_<进程号>`，默认域 84。话题在同一 ROS 进程中经过 DDS，控制节点不访问 Unity API。仿真步长 10 ms，按物理步锁步等待，不能用仿真耗时推断实机实时性。
- 查看仿真话题时，在执行过 `source env.sh` 的终端中运行 `ROS_DOMAIN_ID=84 ros2 topic list --no-daemon`。相同域内同时运行多个副本时以进程号区分。
- 独立设备入口为 `ros2 run shantui_yard controller`。默认 **未使能**，只输出保持指令。独立节点不启动 Unity 或标准输入输出适配器。实机驱动和用来复现传感器数据的测试节点都能实现以下两条话题，使用 reliable、keep last 1。
- [YardState](src/shantui_interfaces/msg/YardState.msg) 在 `/shantui/state` 上以 100 Hz 提供同一采样时刻的后轴定位、轮速、腰角、行程、左右缸差、载荷、刃高、斗底高度和伸距。地图坐标为 `(x, y) = (Unity X, Unity Z)`，航向由 +x 轴逆时针为正，腰角为前架航向减后架航向。速度前进为正。五列坡脚距离相对斗刃，负值表示该列无效。仿真使用理想定位、向下射线、工作装置几何、支承反力和低速颗粒料面估计。实体驱动要提供经过时间同步、坐标变换和标定的对应信号。
- [YardCommand](src/shantui_interfaces/msg/YardCommand.msg) 在 `/shantui/command` 上输出有符号后轴速度、铰接角速度和两组电缸目标行程。时间戳和序号对应输入，`hold` 优先于全部运动设定。低位接近时先发出 `request_scan`，下一步要求有效的坡脚距离。实机侧应连续缓存新鲜测量。标志 `valid` 应当汇总各传感器新鲜度和质量，`clear` 是独立通行许可，`enabled` 是车辆的使能反馈，`stop` 是停车请求。
- 独立模式要求反馈序号连续、采样间隔 5–15 ms、消息年龄不超过 50 ms，超前不得多于 2 ms。超过 100 ms 无反馈时发布保持命令。运行故障锁存，需要人工复核后重新启动。通信超时不能代替驱动器本身的断链制动和硬件急停。

## 实车接入边界

本次验证涵盖固定地图、空旷通道、已知舱号和料斗编号。仿真中的后轴位姿、缸力、障碍通行许可及料斗编号均为简化输入，料位估计利用斗内低速颗粒高度。尚无真实 CAN 协议、传感器驱动、障碍识别与定位系统。现场必须另行测定轴距、铰接正方向、车轮等效半径、限速制动特性、电缸零位和负载曲线，标定空斗去皮、满载量程、固定料斗坐标和卸料净空。当前去皮基于仿真启动时的空料斗，实机应使用独立标定的料斗净重，不能自动把已有物料清零。

实车驱动需要独立核查命令时效、方向和使能，拒绝过期或越界命令，并在通信失联时自行保持制动。建议先进行传感器回放、无动力联调及硬件在环测试，再在隔离试验区验证低速空载和小载荷工况。当前结果不代表实机验收通过。
