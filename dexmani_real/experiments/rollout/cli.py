"""策略评估与 DAgger 采集的命令行入口。"""

import argparse
from pathlib import Path

from dexmani_real.configs.real import load_session_config
from dexmani_real.paths import VR_TRANSFORM_PATH
from dexmani_real.ui import cli


def duration_budget(raw: str) -> float | None:
    return None if raw.lower() == "none" else float(raw)


def main(argv: list[str] | None = None, *, dagger: bool = False) -> int:
    parser = _build_parser(dagger=dagger)
    options = vars(parser.parse_args(argv))
    preview, check = options.pop("print_config"), options.pop("check")
    if options["policy"] is None and not preview:
        parser.error("POLICY is required unless --print-config is used")

    try:
        runtime = load_session_config(options)
        if preview:
            runtime.execution.validate()
            sections: tuple[str, ...] = ("run", "execution", *cli.ROBOT_SECTIONS)
            sections += ("camera", "pointcloud", "hand_num_points", "hoi_tracking")
            if dagger:
                sections += cli.TELEOP_SECTIONS
            cli.print_config(runtime, options, sections)
            return 0

        from dexmani_real.experiments.rollout.session import RolloutSession

        session = RolloutSession(runtime, **options)
        if check:
            from hydra.errors import InstantiationException

            try:
                session.check_policy()
            except InstantiationException as exc:
                parser.error(str(exc.__cause__ or exc))
            return 0
    except KeyError as exc:
        parser.error(f"缺少必需字段或标定条目 {exc}")
    except (ImportError, OSError, TypeError, ValueError, NotImplementedError) as exc:
        parser.error(str(exc))

    return cli.run_session_cli(session.run)


def _build_parser(*, dagger: bool) -> argparse.ArgumentParser:
    description = (
        "按 V 接管或交还，保存整轮 Raw。训练仅导出独立的人工纠正段。"
        if dagger
        else "评估策略，默认保存运行配置和逐轮结果。用 --record-raw 录制观测、动作和设备回执。"
    )
    parser = cli.experiment_parser(description, check_help="加载策略并检查部署配置，不连接设备或执行动作")
    add = parser.add_argument
    add("policy", nargs="?", metavar="POLICY", help="可信检查点或含 checkpoints/latest.pt 的目录，加载时可能执行代码")
    add("--num-episodes", type=int, default=argparse.SUPPRESS, help="控制轮数，含丢弃轮次，覆盖 run.num_episodes")
    add(
        "--max-duration",
        dest="max_duration_s",
        type=duration_budget,
        metavar="SECONDS|none",
        default=argparse.SUPPRESS,
        help="单轮秒数，含暂停（覆盖 run.max_duration_s，none 不限时）",
    )

    add_data = parser.add_argument_group("数据与标定").add_argument
    add_data("--record-rgbd", action=argparse.BooleanOptionalAction, default=True, help="只影响 Raw 的 RGB-D 录制")
    add_data("--output", dest="output_root", type=Path, metavar="DIR", help="输出目录，默认 ./rollouts")
    add_data("--camera-calibration", dest="camera_calibration_path", type=Path, metavar="JSON", help="相机外参")
    add_data("--task-dir", type=Path, metavar="DIR", help="HOI 策略所需的任务资产目录")
    if dagger:
        add_data(
            "--vr-transform", dest="dagger_vr_transform", type=Path, default=VR_TRANSFORM_PATH, help="VR 朝向标定 JSON"
        )
    else:
        add_data("--record-raw", action="store_true", help="按原生频率录制整轮 Raw")

    add_inference = parser.add_argument_group("推理").add_argument
    add_inference("--weights", choices=("ema", "raw"), help="覆盖 checkpoint 的权重选择")
    add_inference(
        "--action-steps", type=int, default=argparse.SUPPRESS, help="每段执行步数上限，覆盖 execution.action_steps"
    )
    add_inference("--inference-steps", type=int, metavar="N", help="覆盖 checkpoint 的推理步数")
    add_inference("--sampler", choices=("ddim", "ddpm"), help="扩散采样器")
    add_inference("--timestep-spacing", choices=("leading", "trailing"), help="扩散采样时间网格")
    add_inference("--inference-init", choices=("zeros", "gaussian"), help="SAT 推理初值")
    add_inference("--compile-mode", choices=("default", "reduce-overhead"), help="编译动作网络，默认不编译")
    add_inference("--seed", type=int, default=argparse.SUPPRESS, help="每轮初始种子，覆盖 run.seed")
    add_inference("--device", default=argparse.SUPPRESS, help="推理设备，覆盖 run.device")

    return parser
