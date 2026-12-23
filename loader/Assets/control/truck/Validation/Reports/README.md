# 卡车控制验证索引（2026-11-15）

代码位于 `Assets/control/truck`；正式场景为 `Assets/Scenes/Excavator.unity`，已保存松散干料自动循环配置。

**双车各 10 轮运输功能完成；严格验收未全部通过。唯一未达标项为近距离瞬生障碍工况的保守净空。**

| 验证 | 结果 | 证据 |
|---|---|---|
| 双车各 10 轮、20 次卸料、停车精度、跟踪、无碰撞、质量账目 | 通过 | [完整报告](Acceptance/validation_report.md) |
| 10 cm 保守净空目标 | 未通过：最小 9.17 cm | [原始验收](Acceptance/acceptance.json) |
| 正式场景实时双车各 1 轮 | 通过 | [实时报告](Realtime/validation_report.md) |
| 17 项 AGX 执行器检查 | 通过 | [执行器结果](Acceptance/adapter_checks.json) |
| 暂停恢复、位姿停更、网关重启 | 通过 | [故障注入](Acceptance/fault_checks.json) |
| 临时物理障碍停车与恢复 | 通过；净空单独评测 | [障碍测试](Acceptance/obstacle_check.json) |
| 7 项设备握手场景 | 通过 | [握手测试](Acceptance/equipment_checks.json) |
| 10 项算法回归 | 通过 | [测试代码](../../ROS2/src/truck_navigation/test/test_core.py)，原始运行日志仅保留在本地 |

近距障碍于 966.78 s 瞬间生成，下一观测中保守净空仅 10.86 cm；车辆在 966.90 s 首次测得速度低于 0.02 m/s，但制动期间该保守下界降至 9.17 cm。接触次数为零，移除后继续原任务。该边界工况不能用于声明始终保持 10 cm 净空。

正常实时工况最小保守净空为 9.98 cm，采用已记录的 2 mm 数值容差。报告保留完整原始数值，未将失败项改为通过。

装载和卸料区清理使用明确启用的夹具操作真实 AGX 土层/土粒；挖掘机和装载机自主技能、LLM 工艺生成及 CP-SAT 调度尚未实现。

[正式场景配置](scene_configuration.json) · [运行画面](Diagnostics/realtime_demo.png) · [启动说明](../../README.md)
