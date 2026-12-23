# loader 的 AGX 物理配置

目标：`Assets/import/loader/loader.prefab`。参考：`Assets/import/AGX_loader/Wheel Loader DL300.prefab` 及其 Physics、材料资源。

保留原有 20 个动态刚体的全部质量、质心、惯量，以及原有物体的位置、旋转和缩放。总质量约 1215.33 kg，没有套用 DL300 的整车质量。

## 使用

打开 `Assets/import/loader/Physics/LoaderPhysicsValidation.unity`，点击 Play，可以独立操作目标模型；原地形示例场景里的 loader 实例也会继承此配置。

| 操作 | 按键 |
| --- | --- |
| 前进 / 后退 | W / S |
| 左转 / 右转 | A / D |
| 举升 / 降低 | ↑ / ↓ |
| 翻斗 | ← / → |
| 制动 | 空格 |

`LoaderPhysicsController.KeyboardInput=false` 后，可以通过 `Drive`、`Steer`、`Elevate`、`Tilt`（均为 -1 至 1）和 `Brake` 控制。驱动在 AGX 的 `PreStepForward` 回调中更新；松开动作输入后，液压缸保持当前位姿。

原地形示例中的 DL300 参考车也使用同一组按键；独立验证场景只包含目标车。

## 已配置

- 四个 `OneBodyTire`。半径 0.178854 m、宽度 0.132033 m，采用圆柱接触形状；原轮胎网格保留显示并关闭网格碰撞，避免胎纹三角网格造成接触抖动。新增接触形状不参与质量重算。
- 四轮 AGX 速度驱动及制动，最高目标车速 1.5 m/s；单轮驱动力矩初值 300 N·m，制动力矩 600 N·m。
- 中央转向 `Hinge4` 限位 ±25°。两只转向液压缸被动随动，避免同时驱动封闭机构。
- 双举升缸 `Prismatic35/37`，行程坐标范围 [-0.10, 0.02] m，保持/驱动力上限 15000 N。
- 翻斗缸 `Prismatic33`，行程坐标范围 [-0.04, 0.04] m，保持/驱动力上限 12000 N。
- 新增 `BoomBaseHinge`，连接动臂和前车架。主销位置由原网格轴孔及工作区的 URDF 核对，轴向使用导入机构的精确轴向。
- 修正 `Hinge23`：它与 `Hinge25` 同轴，应连接铲斗和动臂；源文件把它连到小连杆，导致小连杆同时被两个不同位置的销约束，阻止翻斗。
- 铲斗 `DeformableTerrainShovel`，按实际全宽斗口设置顶边与切削边，排除中部安装耳。连续切削刃，未启用斗齿。铲斗参数按目标与 DL300 的斗宽比例缩放。
- 独立的前/后轮胎、铲斗、地面和接触材料；轮地摩擦系数沿用参考场景的 1.0，恢复系数 0。为当前地形及粒子材料登记接触对。
- 每个运行实例使用独立的内部碰撞组，关闭机构内部相互碰撞，保留与环境及其他实例的碰撞。

这里采用 AGX 约束驱动来模拟执行器；行程、驱动力和车速是按当前模型设置并经过数值验证的仿真初值，可继续按实机数据标定。未新增发动机、变速箱或液压压力/流量回路。

## 验证记录

通过 Unity MCP 在 Unity 2022.3.62f3 中执行，报告位于项目根目录 `PhysicsSetupBackups/`：

- `validation_motion.json`：7.7 秒的静止、前进、制动、转向、举升、翻斗、保持测试。前进约 0.498 m，举升高度变化约 0.0487 m，翻斗角度变化约 9.95°。
- `validation_limits.json`：累计 17.2 秒的转向及液压缸限位测试，位置在允许误差范围内。
- `validation_terrain.json`：原地形场景运行约 2.04 秒，20 个刚体、26 个关节、4 个轮胎和铲斗均成功初始化，静止速度稳定。
- `validation_summary.json`：10 项动作、保持、限位、关节对齐及地形初始化断言全部通过。测试末次 Console 错误和警告均为 0，目标实例缺失脚本数为 0。

动作测试期间使用 0.01 s 的手动步进，原地形场景沿用原有 0.02 s 步长。独立验证场景已恢复为键盘输入及 FixedUpdate 自动步进。尚未对实际土堆装载量、挖掘阻力或实机动力性能进行标定。

## 重建与备份

编辑器菜单 `Tools/Loader Physics/Configure Imported Loader` 重新配置 Prefab，并把接触材料登记到当前场景。`Tools/Loader Physics/Create Validation Scene` 重建独立操作场景。配置保存于 Unity Prefab；若从 `loader.agx` 重新生成 Prefab，请再运行配置菜单恢复物理设置。

首次修改前的 Prefab、地形场景及示例 MachineResetter 源码备份保存在 `PhysicsSetupBackups/`。为启用 MCP 已嵌入本机的 MCP for Unity 10.3.0 包，并添加项目启动脚本 `Assets/Editor/LoaderMcpStartup.cs`。示例 `MachineResetter` 中四种重配置类型的命名空间已从 `agxModel` 修正为当前 SDK 的 `agxUtil`，消除了原先的编译错误。
