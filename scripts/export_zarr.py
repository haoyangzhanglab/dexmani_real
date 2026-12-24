"""按连续段导出 Zarr。拒收字段不合要求的 Raw，存储读写失败时终止导出。"""

import argparse
import os
from collections.abc import Sequence
from pathlib import Path

from dexmani_real.datasets.training.selection import FEATURE_FIELDS, FIELD_PRESETS, SUPERVISION_SOURCES, resolve_fields
from dexmani_real.ui import cli
from dexmani_real.utils.log import configure_logging


def default_output_path(input_root: Path) -> Path:
    input_root = input_root.expanduser()
    supplied_path = Path(os.path.abspath(input_root))
    task_dir = supplied_path.parent if (input_root / "data.h5").is_file() else supplied_path
    if not task_dir.name:
        raise ValueError("input_root must name one task directory, e.g. episodes/pick_place_toy")
    return Path("datasets") / f"{task_dir.name}.zarr"


def main(argv: Sequence[str] | None = None) -> int:
    parser = _build_parser()
    runtime, args = cli.parse_experiment(parser, argv)
    root, sessions = args.input_root, args.sessions
    if not args.print_config and root is None and not sessions:
        parser.error("需要基础示范目录或 --session NAME DIR")
    reviewed = {}
    for source, stop in args.reviewed_prefixes or ():
        if source in reviewed:
            parser.error("同一来源只能指定一个复核区间")
        try:
            reviewed[source] = int(stop)
        except ValueError:
            parser.error("STOP 必须为整数")
        if reviewed[source] < 1:
            parser.error("STOP 必须为正整数")
    options = {key: value for key, value in vars(args).items() if key not in ("config", "print_config")}
    options["reviewed_prefixes"] = reviewed
    try:
        if args.print_config:
            fields = resolve_fields(
                args.fields, preset=args.preset, repaired_hoi=args.repaired_hoi, reviewed_prefixes=reviewed
            )
            options["fields"] = fields.names
            cli.print_config(runtime, options, fields.observations.validate(runtime))
            return 0
        output = options.pop("output") or default_output_path(root or Path(sessions[0][1]))
        from dexmani_real.datasets.training.export import export_zarr

        configure_logging()
        export_zarr(output_path=output, runtime=runtime, **options)
    except FileExistsError as exc:
        parser.error(f"输出路径已存在，请使用新路径 {exc}")
    except (FileNotFoundError, ValueError) as exc:
        parser.error(str(exc))
    return 0


def _build_parser() -> argparse.ArgumentParser:
    parser = cli.experiment_parser(__doc__)
    add = parser.add_argument
    add("input_root", nargs="?", type=Path, help="基础示范目录或单条 Raw。只导出命名会话时可省略。")
    add(
        "--session",
        dest="sessions",
        action="append",
        nargs=2,
        default=[],
        metavar=("NAME", "DIR"),
        help="按顺序追加命名会话，可重复指定。会话内的来源 ID 为 NAME/episode_*。",
    )
    add("--output", type=Path, help="默认 datasets/<任务目录名>.zarr，单条 Raw 取父目录名")
    add("--holdout", type=Path, help="固定留出集 Zarr，按录制身份排除全部相关片段")
    add(
        "--supervision", choices=SUPERVISION_SOURCES, default="human", help="动作标签取自人工或策略的新动作，默认 human"
    )
    add(
        "--reviewed-prefix",
        dest="reviewed_prefixes",
        action="append",
        nargs=2,
        metavar=("SOURCE_ID", "STOP"),
        help="中断录制只允许使用人工复核过的 [0, STOP) 行，含纯观测导出，可重复",
    )
    add("--strict-missing", action="store_true", help="必需观测缺失时拒收整份 Raw，默认切段")
    add("--repaired-hoi", action="store_true", help="单独导出开启离线回补的 HOI 数据")
    field = parser.add_mutually_exclusive_group().add_argument
    field("--preset", choices=FIELD_PRESETS, help="默认 dp3。flowmatch 的 RGB 跟随场景云。cordvip 需要物体跟踪结果。")
    field(
        "--fields",
        nargs="+",
        choices=FEATURE_FIELDS,
        metavar="FIELD",
        help=f"HOI 配图请同时选 object_pointcloud 和 rgb，省略 point_cloud。可选 {', '.join(FEATURE_FIELDS)}。",
    )
    select = parser.add_mutually_exclusive_group().add_argument
    select("--include", action="append", metavar="SOURCE_ID", help="仅导出指定来源，可重复。任一来源不合格即中止。")
    select("--exclude", action="append", default=[], metavar="SOURCE_ID", help="按完整来源 ID 排除示教，可重复。")
    return parser


if __name__ == "__main__":
    raise SystemExit(main())
