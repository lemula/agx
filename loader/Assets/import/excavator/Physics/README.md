# CAT365 挖掘机物理

项目模型为 `Assets/import/excavator/卡特365_v3.prefab`。物理配置参考 CAT365 1.1.1 包的履带、摩擦模型和铲斗参数，按项目 CAD 尺寸重新配置。场景中的挖掘机继承这个预制体。

- 两条 AGX 履带各 52 节、宽 0.10 m，每侧有独立刚体的驱动轮、导向轮、两个托链轮和两个支重轮。
- 回转和大小臂、铲斗用原有铰链及液压滑动关节。每对液压缸采用单侧主动、另一侧随动，松开指令后保持位置。主缸运动范围以导入姿态为零点，动臂 ±47 mm、斗杆 ±55 mm、铲斗 ±30 mm。范围为仿真标定值。
- 铲斗的上口、切削刃和斗齿方向按当前 CAD 网格标定。AGX 原生铲斗提供入土变形和斗内质量反馈。

## 使用

在 `Excavator.unity` 中进入 Play。正式场景按平台作业配置，底盘固定。控制脚本 `ExcavatorPhysics.SetCommand(left, right, swing, boom, stick, bucket)` 接收 −1 到 1 的指令。

手动查看机械臂动作时，在挖掘机根对象的 `Excavator Physics` 组件勾选 `Keyboard Input`。Game 视图获得焦点后，按住左 Alt，使用 E/Q 回转、R/F 动臂、T/G 斗杆、Y/H 铲斗。松键停住执行器。独立场地中可开启 `Enable Travel` 测试 W/S 行走和 A/D 差速转向。原型在反复换向时仍有滑移及跑偏，协同场景采用固定底盘模式。

## 验证

以正式场景副本、0.02 s AGX 步长验证了两条履带初始化、底盘固定、回转和三组液压执行器动作，以及停住后的保持。铲斗内 AGX 土壤质量读数由 0.688 kg 增至 2.571 kg。原始数据见 [platform_validation.json](platform_validation.json)。
