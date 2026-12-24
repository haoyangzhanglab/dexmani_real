# DexMani Real

DexMani Real 用 VR 右手控制 xArm7 和 XHand，把示教录成带设备回执的 Raw v2，再从中提取连续的训练片段。训练好的策略可以回到同一工位运行。操作者能在执行途中接管，纠正动作后把控制权交还给策略。

本仓库负责采集、数据转换、部署和回放。训练和检查点加载由 `dexmani_policy` 提供。

## 从手上的材料开始

| 我现在有 | 想完成的事 | 入口 |
| --- | --- | --- |
| 一份源码 | 安装所需依赖，查看本次运行参数 | [环境与配置](docs/environment.md) |
| 一套工位 | 核对设备，标定相机、桌面和 VR 朝向 | [工位标定](docs/workcell.md) |
| 一个要演示的任务 | 录下一轮操作，中途暂停或重新建锚 | [操作台](docs/operation.md) |
| 一条 `episode_*` 录制 | 找出缺失回执和连续区间，判断能否回放 | [录制审查与回放](docs/recordings.md) |
| 一批人工示范 | 选择监督来源、导出字段和留出集 | [训练集制作](docs/export.md) |
| 一份策略检查点 | 核对输入，运行策略并收集人工纠正 | [策略部署](docs/deployment.md) |
| 物体网格或参考图 | 生成固定点序模板，标注或在线跟踪物体 | [物体跟踪](docs/objects.md) |
| 一个对不上的训练样本 | 从 Zarr 行号追到控制拍、设备回执和观测时间 | [数据与时序](docs/data-model.md) |

## 第一次运行

在仓库根目录、已激活的 Python 3.10 环境中执行。下面只安装基础包和预览导出参数，无需机器人、GPU 或录制。

```bash
python -m pip install -e .
python scripts/export_zarr.py --preset dp3 --print-config
```

在输出的 `session.fields` 中查找 `joint_state`、`action` 和 `point_cloud`。换成 `--preset dp`，图像字段 `rgb` 会取代场景点云。所有脚本都支持 `--help` 和 `--print-config`。

## 已有录制时，先跑通最短路径

将 `EP` 改为一条正常结束、包含臂手反馈和人工动作的已发布 Raw 目录。以下命令离线执行，目标 Zarr 目录须尚未创建。

```bash
EP=episodes/move_block/episode_20261224_140000
python scripts/visualize_episode.py "$EP" --info
python scripts/export_zarr.py "$EP" --fields joint_state action --output datasets/first.zarr
```

第一条命令列出回放候选段和回执缺失原因，第二条报告实际写入的段数与帧数。两者可以不同。重发上一目标可以维持回放连续性，导出动作标签时会剔除这一拍。[六拍示例](docs/data-model.md)展示了如何从训练数据反查原始命令。

## 接入真机前

**先核对[工位和硬件急停](docs/workcell.md)，再运行设备命令。** `--no-record` 只关闭录制，`--no-hand` 只禁用灵巧手。点动、回位和 `replay_episode.py --execute` 都可能直接引起运动。键盘 `Esc` 只发出软件急停请求。

示教与策略会话中的 XHand 过流默认只告警。末端工作空间检查没有覆盖整臂、手指、桌面和周边物体的碰撞。操作前明确由谁监护、何时中止，以及物体失去支撑时的处置方式。

## 从源码追一拍

1. [单轮控制循环](dexmani_real/experiments/episode.py)记录这一拍的时间与可见样本，按控制权进入[策略执行](dexmani_real/experiments/rollout/policy.py)或[人工跟随](dexmani_real/experiments/rollout/dagger.py)。
2. [臂手控制](dexmani_real/robots/xarm7_xhand.py)检查目标、反馈与时限，分别提交给设备。[录制器](dexmani_real/datasets/raw/recorder.py)把请求、目标和回执写入 Raw。
3. [离线导出](dexmani_real/datasets/training/export.py)和[在线策略输入](dexmani_real/policies/inputs.py)共用[观测对齐](dexmani_real/observations/alignment.py)与[特征计算](dexmani_real/observations/features.py)。修改输入字段时，从这里核对两条路径。
