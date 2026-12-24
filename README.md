# 工程机械自动作业仿真

Unity 工程位于 [loader](loader)。项目包含山推电缸装载机干砂铲取、装载机轨迹跟踪、双卡车运输、挖掘机物理模型和仿真验证记录。

## 获取工程

先安装 Git LFS，使原始 AGX 模型和大型 Unity 网格能随代码一起下载。

```bash
git lfs install
git clone https://github.com/lemula/agx.git
cd agx
git lfs pull
git lfs fsck
```

1. 按 [AGXUnity 说明](loader/Assets/AGXUnity/README.md) 在本机配置匹配的 AGX Dynamics 和有效授权。项目中的 [版本信息](loader/Assets/AGXUnity/package.json) 为 AGXUnity 5.5.1、AGX Dynamics 2.41.1.2，原开发平台为 Ubuntu 24.04。仓库保留 Unity 绑定源码，商业运行库及许可证需自行安装。
2. 在 Unity Hub 中添加克隆目录下的 `loader/`，用 Unity 2022.3.62f3 打开。等待依赖解析、资源导入和脚本编译完成。
3. 在 **Tools → Shantui Yard → Open indoor perception** 打开室内铲运场景，按[环境说明](loader/Assets/control/ShantuiYard/ROS2/INDOOR.md)构建 ROS 2 工作区。切换到 Game 后点击 Play。只做单舱试验可选 **Open dry sand trial**，其默认直线跟踪无需 Python。

## 模块入口

| 任务 | 说明 |
| --- | --- |
| 山推室内铲运 | [行驶与动臂协同演示](loader/Assets/control/ShantuiYard/Reports/Media~/coordination.mp4) · [三斗演示与对照试验](loader/Assets/control/ShantuiYard/README.md) · [靠斗误差对比](loader/Assets/control/ShantuiYard/Reports/docking.png) · [局部规划、AGX 避障与复测](loader/Assets/control/ShantuiYard/ROS2/AVOIDANCE.md) · [激光、视觉与 ROS 2 接口](loader/Assets/control/ShantuiYard/ROS2/INDOOR.md) |
| LPV-MPC | [轨迹规划与跟踪](loader/Assets/control/LPV_MPC/README.md) |
| Deep Koopman MPC | [控制器](loader/Assets/control/kooman_mpc/README.md) · [数据与训练](loader/Assets/control/kooman_mpc/Training.md) |
| 铲装与转运 | [入箱控制](loader/Assets/control/loader/README.md) |
| 双车运输 | [ROS 2 与 Unity](loader/Assets/control/truck/README.md) |
| 挖掘机 | [物理配置](loader/Assets/import/excavator/Physics/README.md) |

第三方代码及官方车型的许可说明随各自目录保留。Unity 缓存、IDE 配置、恢复场景、原始运行日志和本机授权文件不随仓库发布。
