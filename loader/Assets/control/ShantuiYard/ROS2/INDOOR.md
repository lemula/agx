# 山推室内铲运的传感器闭环

下文介绍原有四墙定位。新增的六轴 IMU、滚动点云、反光地标、EKF + AMCL 和 FAST-LIO2 + NDT 见[定位实验说明](LOCALIZATION.md)。

新场景使用 [ShantuiIndoor.unity](../Scenes/ShantuiIndoor.unity)。旧场景 `ShantuiYardDemo` 保留为直接反馈对照组。两个场景共用干砂、铲斗、称重支座、走行驱动、轨迹规划、LPV-MPC 和任务状态机。

## 环境与运行

在 Ubuntu 24.04 上使用 ROS 2 Jazzy、系统 Python 3.12、NumPy、OpenCV 4.6（含 ArUco）、sensor_msgs、nav_msgs 和 [原有 OSQP 环境](README.md)。需要本地 Unity 2022.3.62f3、AGX 授权和可用的图形上下文。进入 `Assets/control/ShantuiYard/ROS2`，用 Bash 运行下列命令。

```bash
bash test.sh
source env.sh
ros2 pkg executables shantui_yard
```

在 Unity 选择 **Tools → Shantui Yard → Open indoor perception**，切到 Game，点击 Play。左侧显示控制阶段、估重、成功斗数和停车按钮。右侧显示车载图像、激光匹配内点数、残差、当前标牌、估计位置和料斗净空。视角切换不影响传感器。STOP 和故障均锁存停车。再次运行前退出 Play。修改 ROS 2 源代码后需重新执行 `bash build.sh`。

场景已保存，通常无需重建。**Rebuild indoor perception** 会从对照场景重新生成室内场景和 `Materials/Hall` 下的资源，覆盖其中的手工修改。默认[动态避障试验](AVOIDANCE.md)写入 `Library/ShantuiYard/avoidance.csv`。取消 Cross Traffic 后使用 `indoor.csv`。直接反馈对照场景使用 `haul.csv`。

## 消息与分工

[IndoorRig](../Runtime/IndoorRig.cs) 在 AGX 每 10 ms 物理步前采样。[仿真桥接](src/shantui_yard/shantui_yard/indoor_bridge.py) 将本地管道中的数据解码，发布到 ROS 2。车载传感器话题经 DDS 送到 [Fusion](src/shantui_yard/shantui_yard/fusion.py)，经时间戳检查后，结合本周期的电缸、轮速和料斗秤读数生成 `state`。任务节点订阅它，并通过 `command` 返回同序号命令。三个节点运行在同一个 ROS 2 进程内，仿真按物理步等待，不用墙钟超时来模拟车辆运动。控制和感知均不依赖 Unity 类。

| 相对话题 | ROS 2 类型 | 速率及坐标 |
| --- | --- | --- |
| `scan` | sensor_msgs/LaserScan | 10 Hz，车顶水平扫描，720 点，0° 向前，逆时针递增 0.5°，最远 90 m，无回波记为 0 |
| `points` | sensor_msgs/PointCloud2 | 10 Hz，15 个下倾角、360 个方位，34 m 内首回波。工位复核时加扫前方 ±40°，161 × 105 条光线 |
| `imu` | sensor_msgs/Imu | 100 Hz，只使用偏航角速度，未测的姿态与线加速度标记为不可用 |
| `camera/image_raw` | sensor_msgs/Image | 2.5 Hz，另在两个工位按需触发，480 × 320 RGB8，竖直视场 68°，俯角 12°。管道使用 JPEG 传输 |
| `hopper/depth` | sensor_msgs/Image | 4 Hz 加事件触发，62 × 82，32FC1 米。相机高度 7.50 m，正交视场 3.10 × 4.10 m |
| `localization` | nav_msgs/Odometry | 100 Hz，地图坐标系中的后轴位姿和前向速度 |
| `state`、`command` | shantui_interfaces/YardState、YardCommand | 100 Hz，沿用 [测量与指令定义](README.md) |

仿真域默认 84，仅本机发现，每个运行副本在 `/simulation/yard_<进程号>` 下。另开终端在本目录执行以下命令查看话题。

```bash
source env.sh
export ROS_DOMAIN_ID=84 ROS_AUTOMATIC_DISCOVERY_RANGE=LOCALHOST
ros2 topic list --no-daemon
```

- 地图采用 Unity 的 (X,Z)，航向从 +X 向 +Z 为正。局部点云以车后轴的地面投影为原点，前、左、上为正。虚拟雷达与前视相机使用水平补偿，安装在后车架，转向时铲斗包络单独按铰接角变换。测距噪声为三个独立均匀变量叠加，标准差约 4 mm，固定种子便于复现。
- [定位](src/shantui_perception/shantui_perception/localization.py) 从已知起步区的粗估 (0, −5.5, π/2) 开始，用后轮速度和陀螺仪预测。水平回波按到四面已测墙线的距离迭代匹配，抑制立柱和室内杂物，用相邻两帧沿程差修正持续轮滑。激光墙面匹配少于 150 个有效点、任一朝向少于 40 点、残差高于 16 mm 或扫描超时时停车。矩形厂房存在方向对称性，本实现要求在指定起步区启动。
- [视觉](src/shantui_perception/shantui_perception/vision.py) 识别渲染图中的 ArUco DICT_4X4_50。2 对应 S02，13 对应 H03，14 用于错牌测试。S02 的两条外侧车道相距中心 2.55 m，车辆在运动中采样时，标牌中心的水平偏移约为 129 像素。仅进料扫描帧按图像中心左右各 145 像素检查，靠斗维持 125 像素。必须在当前帧读到唯一正确标牌。进料前还检查图像下部的砂色比例及 [激光点云](src/shantui_perception/shantui_perception/cloud.py) 中至少三个连续斜坡剖面。五个剖面是对实测点云的分带拟合，每带沿坡面外推至地坪后扣除斗刃伸距，输出保留原有五列接口。缺失、坡面过陡或图像冲突时拒绝驶入。
- 每斗在 EnterDock 末段开始预举，同时检查高位障碍。进入 Dock 继续举升前必须重新读出 H03，拟合受料口迎车壁面并复核宽度、高度、偏角、距离和横向偏移。标牌与点云必须同帧。图像识别失败或实测距离偏离 5.8 m 超过 0.22 m、中心偏差超过 0.20 m 均禁止继续靠斗和卸料。定位控制仍跟踪固定工位的对接路径。
- [顶视深度](../Runtime/Overhead.shader) 由图形设备直接渲染相机空间深度。取深度的 0.5 百分位相对斗沿换算净空。进斗、翻斗和退斗时铲斗遮住视场，短时保留进入前的有效测量，最多 18 s。退车时按退距降低动臂，斗刃退出后强制触发新深度帧才能继续降至运输位。传感器断流、严重遮挡、净空不足或称重超限均拦截相应动作。
- 障碍检测按后车架、铰接前车架和上部机构分别检查点云。余量包含 0.24 m 固定缓冲、0.20 s 延时行程及按 0.9 m/s² 假设减速度计算的停车距离。只在对应作业阶段允许已知砂坡包络和已对准的料斗壁。近场故障直接发出保持指令。另由[局部规划器](AVOIDANCE.md)利用障碍跟踪结果提前预测冲突、绕行并回归原路线。尚无人员分类。

## 独立设备入口

[设备适配器](src/shantui_yard/shantui_yard/perception_node.py) 与 Unity 共用感知算法。使用两个已加载 `env.sh` 的独立终端，先在隔离的回放环境启动节点。

```bash
ros2 run shantui_yard perception
ros2 run shantui_yard controller --ros-args -p indoor:=true
```

独立模式的命名空间是 `/shantui`，控制节点默认未使能。传感器和设备驱动需统一时钟、标定单位和坐标，使用 reliable、keep last 1。每 10 ms 为一个采样周期，序号从 0 开始。驱动在发送本周期同步的 IMU、到期的雷达和相机帧之后，最后发布 `feedback`（YardState）。这是严格同步的输入契约，跨设备部署需另配采集同步与缓存，不保证不同发布者的 DDS 消息自然按序到达。

每个话题的时间戳须严格递增。设备驱动负责把原始数据预处理至下列格式。适配器检查坐标系名称、格式和布局，不做自动转换。若收到不匹配的帧，后续反馈会标记为无效并要求停车。

| 话题 | header.frame_id | 设备发送格式 |
| --- | --- | --- |
| `scan` | `lidar_level` | 从 0 开始的 720 个距离值，角度步长 π/360 |
| `points` | `rear_ground` | 单行小端 XYZ，三个连续 float32，每点 12 字节，无行填充 |
| `imu` | `imu_link` | Z 轴角速度有效，单位 rad/s |
| `camera/image_raw` | `front_optical` | 480 × 320，rgb8，每行 1440 字节 |
| `hopper/depth` | `hopper_optical` | 62 × 82，小端 32FC1，每行 248 字节，单位 m |

适配器只读取轮速、铰接角、电缸行程和力、刃高、斗底高度、伸距、料斗秤、传感器质量和外部使能/停车许可。会忽略反馈中传入的全局位姿、速度、料位、坡脚和目标编号。硬件需按上一条命令的阶段触发扫描。进入 Scan 和首次 Raise 的下一周期需要图像与密集点云，进入 LowerClear 的下一周期需要顶视深度。设备侧必须独立处理急停、失联制动和陈旧指令。实机尚需完成硬件时钟和传感器外参标定、轮滑和载荷标定、电缸运动学与 CAN 接入，先做无动力联调及硬件在环测试。

## 仿真边界

车载测距通过 Unity Physics 的射线首回波实现，包含可变形地形、静态建筑、料斗和测试障碍物。AGX 专用车身和游离颗粒未逐个加入激光碰撞层，激光未模拟所有自遮挡、粉尘和运动畸变。相机可见模型与颗粒。机构刃高、斗底高度和伸距仍由仿真机构几何提供。舱位和路线已知，地图来自厂房设计，料堆的实际坡脚和料斗几何由传感器复核。点云无法可靠分辨落在容许砂坡内部的小物体，砂色规则也不适合区分近似砂种。全部数据均是仿真结果，不代表实机精度或安全认证。
