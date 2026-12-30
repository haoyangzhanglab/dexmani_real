# DexMani Real 代码风格

适用于 `dexmani_real/` 和 `scripts/` 下的 Python 与 YAML。另见[协作与安全](AGENTS.md)、[实验指南](scripts/README.md)和[工具配置](pyproject.toml)。

**运动安全、实验正确和结果可复现优先。** 让常用操作从调用处就能读懂，同一规则只维护一处。按实际需求扩展接口，按测量结果优化性能。

## 1. 按职责组织代码

| 要改什么 | 代码放在哪里 |
| --- | --- |
| 实验流程 | 脚本解析参数。[会话](dexmani_real/experiments/session.py)管理资源，[单轮控制](dexmani_real/experiments/rollout/episode.py)决定何时采集、接管和停止。 |
| 设备与遥操作 | 在[驱动](dexmani_real/robots/)中转换 SDK 单位和关节顺序，在[重定向](dexmani_real/teleop/retargeting/)中将腕部和手指运动映射为目标。 |
| 新观测 | 在[规格](dexmani_real/observations/spec.py)中声明依赖。[对齐](dexmani_real/observations/alignment.py)负责选样，[特征](dexmani_real/observations/features.py)负责计算，在线与离线共用。 |
| 策略与动作 | 策略生成候选动作，[调度器](dexmani_real/policies/action_chunking.py)选择本拍动作，[控制层](dexmani_real/robots/xarm7_xhand.py)统一检查约束、提交并跟踪回执。 |
| 录制与导出 | [Raw](dexmani_real/datasets/raw/)保留原始样本、指令和回执。[导出](dexmani_real/datasets/training/)按监督来源选连续片段，训练时再切窗口。 |

局部计算优先用函数，避免只转发参数的包装层。明确谁更新和重置跨拍状态，谁持有和释放资源。

共享实现前核对单位、时序和失败处理。例如手部电流和关节角共用反馈流，但电流取不晚于参考时刻的最近读数，关节角可插值。

## 2. 写清物理量和时序

| 对象 | 写法 |
| --- | --- |
| 物理量 | 参考 [ROS REP-103](https://github.com/ros-infrastructure/rep/blob/master/rep-0103.rst)，几何计算优先用米、弧度和右手坐标系。易混淆时标明单位，如 `angle_deg`、`dt_s`、`period_ns`。 |
| 坐标变换 | 用 `目标系_from_来源系` 表示方向，如 `T_color_from_depth`。Raw 保存彩色相机到基座的外参，策略使用逆变换。 |
| 旋转 | 写明表示方法和分量顺序。[Pose](dexmani_real/geometry/pose.py) 的四元数用 WXYZ，`action_ee` 的 6D 旋转依次取旋转矩阵的前两列。 |
| 数组 | 标明轴顺序、形状、类型和单位。例如 Zarr 的 [`action`](dexmani_real/actions.py) 为 `float32`，形状为 `[T, 19]`，每拍依次为 7 个臂关节角和 12 个手部关节角，单位为弧度。 |
| 索引 | 区分设备样本序号 `sequence`、控制拍 `slot` 和预测窗口内的 `action_index`。区间统一写成 `[start, stop)`。 |

**只用当拍可见的样本。** [冻结观测](dexmani_real/observations/snapshot.py)时先读各路最新序号，再记 `cutoff_ns`。插值右端可晚于参考时刻，但必须在冻结窗口内。用主机单调时钟计算时间差，区分采样或接收时间与发布时间 `available_ns`。复用旧帧时保留原时间戳。

**区分请求、目标、回执和反馈。** 训练标签取通过回执检查的提交目标，到位以实测反馈为准。完整提交后才推进动作游标和更新 IK 参考。部分提交时记录已下发项与未确认项，避免重复下发。

## 3. Python 写法与性能

- **命名**遵循 [PEP 8](https://peps.python.org/pep-0008/#naming-conventions)。模块、函数和变量用 `snake_case`，类用 `PascalCase`，常量用 `UPPER_SNAKE_CASE`。公式内可用 `q0`、`q1` 等短名。
- **排版**用 4 个空格缩进，目标行宽 132 列。导入顺序为标准库、第三方库、项目模块，组间不空行。项目内用绝对导入，可选依赖按需加载。
- **接口**只接收用到的数据，易混参数用关键字。公共接口和共享状态优先标注类型，沿用 Python 3.10 写法，如 `np.ndarray | None`。用简短中文注释解释约束和取舍。
- **校验**放在外部输入和设备边界。已验证且未变化的数据直接使用。耗时计算或等待结束后，在提交前复核反馈时效和控制权。接管或交还策略时作废旧预测。
- **异常**只在能处理的层级捕获。报错带上设备、拍号或失败阶段，保留关键实验指标，避免逐拍打印。
- **控制循环**只读本拍所需字段，避免重复解码和阻塞写盘。离线导出按批处理。跨线程传递数组时，若缓冲区可能在消费前被覆盖，先复制快照。

## 4. 配置与实验复现

- YAML 用 2 个空格缩进。实验默认值放在 [defaults.yaml](dexmani_real/configs/presets/defaults.yaml)，设备参数放在 [devices.yaml](dexmani_real/configs/presets/devices.yaml)，类型和跨字段约束放在 [real.py](dexmani_real/configs/real.py)。
- 只把实验需要调整的量做成配置。用 `--config` 一次覆盖差异。RTC 需要显式指定 `mode`、`prefetch_steps` 和 `rtc_guidance_cap`，见 [RTC 示例](dexmani_real/configs/presets/rtc.yaml)。
- 脚本复用 [ConfigParser](dexmani_real/ui/cli.py)，让 `--help` 和 `--print-config` 在连接设备前返回。
- 参考 [LeRobot](https://huggingface.co/docs/lerobot/en/lerobot-dataset-v3)，用元数据描述[字段和轮次边界](scripts/README.md#数据布局与时间对齐)。保留数据来源、生效配置、标定和预处理参数。随机采样时记录种子。

## 5. 按改动范围验证

重构时保持接口、数据布局、运算顺序和动作时序不变。用 `yapf --diff` 加文件路径预览排版，只处理本次改动。在仓库根目录按需运行以下命令。

```bash
ruff check dexmani_real scripts
mypy
python scripts/collect_teleop.py pnp_apple_banana --print-config
```

| 改动 | 用相同输入和配置核对 |
| --- | --- |
| 观测与几何 | 比较在线和离线的来源帧、时间戳、坐标系、形状、精度和数值。 |
| 录制与导出 | 对照提交回执与动作标签，确认窗口不跨轮，专家段未混入策略动作。 |
| 推理与接管 | 核对窗口首尾、接管时的在途预测和交还后的首个动作。 |
| 运动与设备 | 核对反馈过期、取消、部分提交和回执丢失时的停止与清理行为。 |
| 性能优化 | 先对照输出。在线比较每拍耗时分布和超时次数，离线比较吞吐量和峰值内存。 |

策略离线预检用 `--check`，回放预检省略 `--execute`。**`--record none` 只关闭录制，仍会控制真机。** 交付时分开说明离线结果、真机观察和未验证条件。
