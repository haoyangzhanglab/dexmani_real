# DexMani Real 代码风格

阅读一次控制循环时，应能看出机器人当时能看到哪些观测、控制器请求了什么、设备确认了什么，以及训练数据最终保存了什么。

本规范适用于 `dexmani_real/` 和 `scripts/` 下的 Python 与 YAML。排版和静态检查以 [pyproject.toml](pyproject.toml) 为准，实验与安全原则见 [AGENTS.md](AGENTS.md)。

## 1. 按实验环节组织代码

| 要回答的问题 | 从哪里读起 |
| --- | --- |
| 一轮实验怎样开始、接管和结束？ | [实验会话](dexmani_real/experiments/session.py)与[单轮控制](dexmani_real/experiments/rollout/episode.py) |
| VR 动作怎样映射到臂和手？ | [手腕映射](dexmani_real/teleop/retargeting/wrist.py)与[手形重定向](dexmani_real/teleop/retargeting/xhand.py) |
| 策略需要哪些观测，怎样对齐和计算？ | [观测规格](dexmani_real/observations/spec.py)、[时间对齐](dexmani_real/observations/alignment.py)与[特征计算](dexmani_real/observations/features.py) |
| 哪个预测动作可以在当前拍执行？ | [动作窗口](dexmani_real/policies/action_chunking.py)与[策略执行](dexmani_real/experiments/rollout/policy.py) |
| 末端目标怎样变成关节指令，提交结果由谁记录？ | [微分逆运动学](dexmani_real/kinematics/differential_ik.py)、[臂手控制](dexmani_real/robots/xarm7_xhand.py)与[提交记录](dexmani_real/robots/commands.py) |
| 哪些录制行可以成为训练样本？ | [Raw 指令记录](dexmani_real/datasets/raw/command_log.py)、[整轮验收](dexmani_real/datasets/training/quality.py)与[样本构建](dexmani_real/datasets/training/samples.py) |

把实验决策放在调用设备或算法的上层。例如，是否交还策略由单轮控制决定，设备接口只处理目标、回执和故障。

短小且只服务于当前计算的函数放在调用方附近。提取公共逻辑前，先核对输入、单位和时间语义。[在线推理](dexmani_real/policies/inputs.py)从共享内存读历史，[离线导出](dexmani_real/datasets/training/samples.py)从 Raw 读历史，两者共用 `align_observation` 决定取哪些样本。

## 2. 命名体现物理含义

模块、函数和变量用 `snake_case`，类用 `PascalCase`，模块级常量用 `UPPER_SNAKE_CASE`。函数名优先表达动作，如 `capture_tick`、`decode_action`。前导 `_` 用于模块或类的内部实现。

| 场景 | 约定 | 项目示例 |
| --- | --- | --- |
| 局部计算 | 沿用公式中的短记号，跨函数时补足含义 | `q0`、`q1`、`dt_s` |
| 物理量 | 容易混淆时标明单位，尤其注意度与弧度、秒与纳秒 | `distance_m`、`angle_deg`、`period_ns`、`control_hz` |
| 坐标变换 | 用 `目标系_from_来源系` 表示方向 | `T_color_from_depth`、`base_from_color` |
| 序号与索引 | 区分样本序号、控制拍和动作在预测窗口中的位置 | `sequence`、`slot`、`action_index` |
| 动作与反馈 | 分开命名请求、目标、提交记录和实测状态 | `ActionRequest`、`RobotCommand`、`CommandSubmission`、`RobotState` |

数组跨模块或改变表示时，写清形状、单位和坐标系。以 xArm7 和 XHand 连续 `T` 拍的[动作标签](dexmani_real/actions.py)为例。

- `action` 的形状为 `[T, 19]`，依次为 7 个臂关节角和 12 个手指关节角，单位为弧度。
- `action_ee` 的形状为 `[T, 21]`，依次为基座系末端位置（米）、旋转矩阵前两列和 12 个手指关节角（弧度）。从 [Pose](dexmani_real/geometry/pose.py) 转换时注意其四元数顺序为 WXYZ。

[相机外参](dexmani_real/observations/features.py)的方向可以直接从变量名和公式核对。

```python
# Raw 保存 color → base，策略使用逆变换 base → color 的 [R | t]。
rotation = base_from_color[:3, :3].T
translation = -rotation @ base_from_color[:3, 3]
values["camera_extrinsic"] = np.column_stack((rotation, translation)).astype(np.float32).ravel()
```

## 3. 让 Python 实现顺着数据流展开

### 排版、参数与类型

- 使用 4 个空格缩进，目标行宽 132 列。顶层定义之间、类内方法之间各空一行。函数内部按计算阶段留空行，紧密相关的公式放在一起。
- 函数只接收实际使用的数据。输入按位置传递，容易混淆的选项用关键字。长调用在括号内按含义换行，避免用整份配置或 `**kwargs` 隐藏依赖。
- 模块接口、共享状态和容易误解的返回值优先标注类型。使用 Python 3.10 写法，如 `list[int]`、`np.ndarray | None`。返回值需要按名称访问时，可沿用项目中的 `NamedTuple` 或 `dataclass`。

[离线对齐](dexmani_real/datasets/training/samples.py)把控制拍、观测规格和读取函数放在一起，另列物体跟踪帧和历史反馈检查。

```python
aligned = align_observation(
    ticks[tick], spec, read_range,
    hoi_sequence=hoi_seq,
    check_joint=check_history,
)
```

### 导入与注释

- 导入默认集中在文件顶部，依次排列标准库、第三方库和项目模块，组间不空行。项目内使用从 `dexmani_real` 开始的绝对导入。
- 仅供类型检查的依赖放在 `if TYPE_CHECKING:` 下。可选依赖或导入时会初始化设备、模型的库，在对应功能入口加载。例如[网格采样](dexmani_real/geometry/sampling.py)只在生成模板时导入 `trimesh`。
- 注释和文档字符串沿用项目的简短中文写法。解释容易误改的原因，省略从代码就能看出的步骤。例如[手腕转角](dexmani_real/teleop/retargeting/wrist.py)取四元数内积的绝对值，因为 `q` 和 `-q` 表示同一姿态。

### 时间、状态与异常

- [冻结观测](dexmani_real/observations/snapshot.py)时，先记录各路最新可见的序号，再取 `cutoff_ns`。保留样本来源时间和发布时间 `available_ns`，重复读取同一帧时沿用原时间戳。
- 在读取外部数据、提交设备目标等边界检查约束。已验证且未变化的内部数据可直接使用。耗时计算后，反馈可能过期、控制权可能切换，提交前仍需复核。
- 捕获当前层能够处理的异常。区分[操作取消、回执未确认和设备故障](dexmani_real/robots/errors.py)。臂已提交而手部写入未确认时，保留已发生的提交及失败阶段。

[策略执行](dexmani_real/experiments/rollout/policy.py)把依赖提交结果的状态更新放在同一分支，便于检查跳过本拍时哪些状态保持不变。

```python
# 只有完整提交的动作才能更新执行游标和下一次 IK 的参考。
if submission is not None:
    trial.clock.commit(selected)
    trial.activate("POLICY")
    trial.ik_reference = ik_step.commit(submission) if ik_step is not None else None
```

## 4. 配置与脚本便于复现实验

YAML 使用 2 个空格缩进，按实验环节分组。默认实验参数放在 [defaults.yaml](dexmani_real/configs/presets/defaults.yaml)，设备参数放在 [devices.yaml](dexmani_real/configs/presets/devices.yaml)。在 [real.py](dexmani_real/configs/real.py) 中定义类型和参数间的约束，脚本直接使用解析后的配置。

单次实验用 `--config` 只覆盖需要改变的项。例如切换到 RTC 时，[配置加载器](dexmani_real/configs/real.py)先补齐 [RTC 默认值](dexmani_real/configs/presets/rtc.yaml)，再应用显式设置。

```yaml
execution:
  mode: rtc
```

读取实验配置的脚本复用 [ConfigParser](dexmani_real/ui/cli.py)。让 `--help` 和 `--print-config` 在连接设备前返回。日常操作和完整命令示例放在[真机实验指南](scripts/README.md)。

## 5. 按改动范围验证

仅整理可读性时，保持配置值、字段名、数组布局、数值精度、采样顺序和动作时序不变。在仓库根目录按需检查导入、类型和配置。用 `yapf --diff` 加文件路径预览排版变化，只处理本次修改涉及的部分。

```bash
ruff check dexmani_real scripts
mypy
python scripts/collect_teleop.py pnp_apple_banana --print-config
```

| 改动范围 | 优先核对 |
| --- | --- |
| 观测与几何 | 用同一组冻结观测对照在线输入和离线样本，检查来源帧、坐标方向、形状和数值 |
| 录制与导出 | 核对请求、已提交目标、设备回执和实测关节角，确认专家片段没有混入策略动作 |
| 推理与接管 | 核对动作窗口首尾、接管时的在途预测，以及交还策略后的第一步 |
| 运动与设备 | 覆盖反馈过期、取消、部分提交和回执丢失，检查停止处置及记录是否一致 |

涉及真机运动的修改，按风险安排验证。报告时分开说明离线对照结果、真机观察和仍未验证的条件。
