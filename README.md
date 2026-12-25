# DexMani Real

DexMani Real 用于在 xArm7 机械臂和 XHand 灵巧手（右手）上开展灵巧操作研究，支持 VR 遥操作示教、训练集构建、策略部署和轨迹回放。

[实验脚本速查](scripts/README.md) · [设备配置](dexmani_real/configs/presets/devices.yaml) · [实验参数](dexmani_real/configs/presets/defaults.yaml) · [项目依赖](pyproject.toml)

## 实验流程

| 步骤 | 操作 |
| --- | --- |
| [准备工位](scripts/README.md#设备与标定) | 检查灵巧手和相机，按任务需要标定 VR 朝向、相机外参和桌面。 |
| [采集示教](scripts/README.md#采集示教) | 用 VR 控制机械臂和灵巧手，每轮示教保存为一份 Raw 录制。 |
| [检查录制](scripts/README.md#查看与回放) | 查看结束原因和轨迹，离线预检可回放的片段。 |
| [构建训练集](scripts/README.md#导出训练集) | 将合格录制导出为 Zarr，交给独立项目 `dexmani_policy` 训练。 |
| [部署与纠正](scripts/README.md#策略部署与接管) | 预检并运行策略。在 DAgger 模式下可人工接管，采集纠正动作供下一轮训练使用。 |

## 数据约定

Raw 保存传感器观测、控制命令和设备回执。Zarr 将动作前的观测与通过回执检查的目标配对。在线推理和离线导出共用同一套观测对齐和特征计算方法。

导出时按整轮验收。未通过验收的录制整轮排除，原因写入报告，原始数据保留。对于合格的 DAgger 录制，每次人工接管形成独立的训练片段。
