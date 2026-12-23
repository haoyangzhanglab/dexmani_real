"""策略评估与 DAgger 采集的命令行入口。"""

import argparse
from pathlib import Path

from dexmani_real.configs.deploy import DEFAULT_MAX_DURATION_S, DEFAULT_NUM_EPISODES, resolve_budget
from dexmani_real.paths import VR_TRANSFORM_PATH

POLICY_SECTIONS = (
    "execution",
    "arm",
    "hand",
    "motion",
    "camera",
    "pointcloud",
    "hand_num_points",
    "hoi_tracking",
    "environment",
)


def duration_budget(raw: str) -> float | None:
    return None if raw.lower() == "none" else float(raw)


def main(argv: list[str] | None = None, *, dagger: bool = False) -> int:
    description = (
        "按 V 接管或交还，保存整轮 Raw。训练仅导出独立的人工纠正段。"
        if dagger
        else "评估策略，默认保存运行配置和逐轮结果。用 --trace 记录预测与提交，--record-raw 录制轨迹。"
    )
    parser = argparse.ArgumentParser(description=description)
    add = parser.add_argument
    add("policy", nargs="?", metavar="POLICY", help="可信检查点或含 checkpoints/latest.pt 的目录，加载时可能执行代码")
    add("--config", type=Path, help="导出 CONFIG 的可信 Python 实验配置")
    add("--num-episodes", type=int, default=DEFAULT_NUM_EPISODES, help="控制轮数，含丢弃轮次（默认 %(default)s）")
    add(
        "--max-duration",
        dest="max_duration_s",
        type=duration_budget,
        metavar="SECONDS|none",
        default=DEFAULT_MAX_DURATION_S,
        help="单轮秒数，含暂停（默认 %(default)g，none 不限时）",
    )
    inspect = parser.add_mutually_exclusive_group()
    inspect.add_argument("--print-config", action="store_true", help="只打印声明的配置，不加载模型或硬件")
    inspect.add_argument("--check", action="store_true", help="加载策略并检查部署配置，不连接设备或执行动作")

    add_data = parser.add_argument_group("数据与标定").add_argument
    add_data(
        "--record-rgbd",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Raw 是否录制 RGB-D，模型需要的视觉输入不变",
    )
    add_data("--trace", action="store_true", help="记录预测序列、实际提交的动作下标和时间")
    add_data("--output", dest="output_root", type=Path, metavar="DIR", help="输出目录，默认 ./rollouts")
    add_data("--camera-calibration", dest="camera_calibration_path", type=Path, metavar="JSON", help="相机外参")
    add_data("--task-dir", type=Path, metavar="DIR", help="HOI 策略所需的任务资产目录")
    if dagger:
        add_data(
            "--vr-transform",
            dest="dagger_vr_transform",
            type=Path,
            default=VR_TRANSFORM_PATH,
            metavar="JSON",
            help="VR 朝向标定",
        )
    else:
        add_data("--record-raw", action="store_true", help="按原生频率录制整轮 Raw")

    add_inference = parser.add_argument_group("推理").add_argument
    add_inference("--weights", choices=("ema", "raw"), help="覆盖 checkpoint 的权重选择")
    add_inference("--action-steps", type=int, metavar="N", help="每段最多执行的步数，优先于 execution.action_steps")
    add_inference("--inference-steps", type=int, metavar="N", help="覆盖 checkpoint 的推理步数")
    add_inference("--sampler", choices=("ddim", "ddpm"), help="扩散采样器")
    add_inference("--timestep-spacing", choices=("leading", "trailing"), help="扩散采样时间网格")
    add_inference("--inference-init", choices=("zeros", "gaussian"), help="SAT 推理初值")
    add_inference("--compile-mode", choices=("default", "reduce-overhead"), help="编译动作网络，默认不编译")
    add_inference("--seed", type=int, default=0, help="每轮固定的初始种子，轮内恢复不重置（默认 %(default)s）")
    add_inference("--device", default="cuda:0", help="推理设备（默认 %(default)s）")

    args = parser.parse_args(argv)
    if args.policy is None and not args.print_config:
        parser.error("POLICY is required unless --print-config is used")

    from dexmani_real.configs.real import load_config, print_config

    try:
        options = vars(args)
        runtime = load_config(options.pop("config"))
        check = options.pop("check")
        if options.pop("print_config"):
            resolve_budget(args.num_episodes, args.max_duration_s)
            sections = POLICY_SECTIONS + (("teleop", "vr", "hand_retargeting") if dagger else ())
            print_config(runtime, options, sections)
            return 0

        from dexmani_real.experiments.policy_session import PolicySession

        session = PolicySession(runtime, **options)
        if check:
            from hydra.errors import InstantiationException

            try:
                session.check_policy()
            except InstantiationException as exc:
                parser.error(str(exc.__cause__ or exc))
            return 0
    except KeyError as exc:
        parser.error(f"缺少必需字段或标定条目 {exc}")
    except (ImportError, OSError, SyntaxError, TypeError, ValueError, NotImplementedError) as exc:
        parser.error(str(exc))

    from dexmani_real.runtime.lifecycle import run_session_cli

    return run_session_cli(session.run)
