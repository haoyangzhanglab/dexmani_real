"""策略评估与 DAgger 采集的命令行入口。"""

import argparse
from pathlib import Path
from pprint import pprint

from dexmani_real.config.calibration_data import VR_TRANSFORM_PATH
from dexmani_real.config.deployment import DEFAULT_MAX_DURATION_S, DEFAULT_NUM_EPISODES, resolve_budget

POLICY_SECTIONS = (
    "execution",
    "arm",
    "hand",
    "motion",
    "camera",
    "pointcloud",
    "hand_pointcloud",
    "hoi_tracking",
    "environment",
)


def duration_budget(raw: str) -> float | None:
    return None if raw.lower() == "none" else float(raw)


def main(argv: list[str] | None = None, *, dagger: bool = False) -> int:
    description = (
        "按 V 请求人工接管，只录制人工干预段。"
        if dagger
        else "评估策略，默认只输出到终端。用 --output 保存结果或 --record-raw 录制轨迹。"
    )
    parser = argparse.ArgumentParser(description=description)
    parser.add_argument(
        "policy", nargs="?", metavar="POLICY", help="可信检查点或含 checkpoints/latest.pt 的目录，加载时可能执行代码"
    )
    parser.add_argument("--config", type=Path, help="导出 CONFIG 的可信 Python 实验配置")
    parser.add_argument(
        "--num-episodes", type=int, default=DEFAULT_NUM_EPISODES, help="控制轮数，含丢弃轮次（默认 %(default)s）"
    )
    parser.add_argument(
        "--max-duration",
        dest="max_duration_s",
        type=duration_budget,
        metavar="SECONDS|none",
        default=DEFAULT_MAX_DURATION_S,
        help="单轮秒数，含暂停（默认 %(default)g，none 不限时）",
    )
    parser.add_argument("--print-config", action="store_true", help="只打印声明的配置，不加载模型或硬件")

    data = parser.add_argument_group("数据与标定")
    data.add_argument("--output", dest="output_root", type=Path, metavar="DIR", help="输出目录，录制默认 ./rollouts")
    data.add_argument(
        "--camera-calibration", dest="camera_calibration_path", type=Path, metavar="JSON", help="相机外参"
    )
    data.add_argument("--task-dir", type=Path, metavar="DIR", help="HOI 策略所需的任务资产目录")
    if dagger:
        data.add_argument(
            "--vr-transform",
            dest="dagger_vr_transform",
            type=Path,
            default=VR_TRANSFORM_PATH,
            metavar="JSON",
            help="VR 朝向标定 JSON",
        )
    else:
        data.add_argument("--record-raw", action="store_true", help="录制 Raw，每段从首次完整提交臂手目标开始")

    inference = parser.add_argument_group("推理")
    inference.add_argument("--weights", choices=("ema", "raw"), help="覆盖 checkpoint 的权重选择")
    inference.add_argument("--inference-steps", type=int, metavar="N", help="覆盖 checkpoint 的推理步数")
    inference.add_argument("--seed", type=int, default=0, help="每次重置策略时恢复的种子（默认 %(default)s）")
    inference.add_argument("--device", default="cuda:0", help="推理设备（默认 %(default)s）")

    args = parser.parse_args(argv)
    if args.seed < 0:
        parser.error("--seed must be non-negative")
    if args.inference_steps is not None and args.inference_steps < 1:
        parser.error("--inference-steps must be positive")
    if args.policy is None and not args.print_config:
        parser.error("POLICY is required unless --print-config is used")

    from dexmani_real.config.real import load_config

    try:
        options = vars(args)
        runtime = load_config(options.pop("config"))
        if options.pop("print_config"):
            resolve_budget(args.num_episodes, args.max_duration_s)
            sections = POLICY_SECTIONS + (("teleop", "vr", "hand_retargeting") if dagger else ())
            pprint({name: getattr(runtime, name) for name in sections}, sort_dicts=False)
            return 0

        from dexmani_real.deployment.session import PolicySession

        session = PolicySession(runtime, **options)
    except (OSError, SyntaxError, TypeError, ValueError) as exc:
        parser.error(str(exc))

    from dexmani_real.runtime.lifecycle import run_session_cli

    return run_session_cli(session.run)
