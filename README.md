# DexMani Real

DexMani Real 用于 xArm7 机械臂和 XHand 灵巧右手的 VR 示教与策略部署。示教时，机械臂跟随手腕的相对运动，灵巧手跟随手形。

[真机实验指南](scripts/README.md) · [设备参数](dexmani_real/configs/presets/devices.yaml) · [实验配置](dexmani_real/configs/presets/defaults.yaml)

## 从示教到部署

1. [准备设备](scripts/README.md#采集前)并[录制示教](scripts/README.md#录制示教)。每轮原始记录（Raw）默认包含 RGB-D、臂手状态、控制目标和触觉。
2. [查看与回放](scripts/README.md#查看与回放)。检查抓取过程、指尖接触和设备告警，按需回放连续片段。
3. [导出训练集](scripts/README.md#导出训练集)。从同一批 Raw 按观测类型分别导出 Zarr 训练集。
4. [训练策略](scripts/README.md#真机数据训练)。在 `dexmani_policy` 中用 RGB 训练 DP，或用场景点云训练 DP3。
5. [部署与接管](scripts/README.md#部署与接管)。先离线试跑模型，再上机执行。通过 DAgger 录制的人工纠正动作可用于下一轮训练。

自定义同步策略可从 [Python 入口](scripts/README.md#python-入口)接入。函数策略、采集、查看和导出均无需安装 `dexmani_policy`。当前策略不使用触觉或手部电流，可单独[查看和分析触觉数据](scripts/README.md#按触点配对导出)。

本版只读写[当前数据格式](scripts/README.md#数据布局与时间对齐)。请重新采集 Raw，按需生成 HOI 标注，重新导出 Zarr 并训练检查点。
