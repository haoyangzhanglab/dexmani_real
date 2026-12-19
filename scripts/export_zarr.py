"""按连续段导出 Zarr。拒收字段不合要求的 Raw，存储读写失败时终止导出。"""

import argparse
import os
from collections.abc import Sequence
from pathlib import Path

from dexmani_real.configs.real import load_config
from dexmani_real.dataprocess import SUPERVISION_SOURCES
from dexmani_real.dataprocess.export_zarr import FIELD_PRESETS, export_zarr
from dexmani_real.perception.features import FEATURE_FIELDS
from dexmani_real.utils.log import configure_logging


def default_output_path(input_root: Path) -> Path:
    input_root = input_root.expanduser()
    supplied_path = Path(os.path.abspath(input_root))
    task_dir = supplied_path.parent if (input_root / "data.h5").is_file() else supplied_path
    if not task_dir.name:
        raise ValueError("input_root must name one task directory, e.g. episodes/pick_place_toy")
    return Path("datasets") / f"{task_dir.name}.zarr"


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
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
    add("--config", type=Path, help="导出 CONFIG 的可信 Python 实验配置。")
    add(
        "--supervision",
        choices=SUPERVISION_SOURCES,
        default="human",
        help="含动作时选择标签来源，human 默认选人工新动作，policy 选自主新动作。",
    )
    add("--allow-interrupted", action="store_true", help="经人工检查后，允许从中断或未核实的轮次选取合格新动作。")
    add("--split-missing", action="store_true", help="按所选触觉、HOI 或视觉来源的缺失和过期切段。默认拒收整条示教。")
    fields = parser.add_mutually_exclusive_group()
    fields.add_argument(
        "--preset",
        choices=FIELD_PRESETS,
        help="默认 dp3。flowmatch 和 all 的 RGB 跟随场景云。cordvip 和 all 需要 HOI 标注。",
    )
    fields.add_argument(
        "--fields",
        nargs="+",
        choices=FEATURE_FIELDS,
        metavar="FIELD",
        help=f"HOI 配图请同时选 object_pointcloud 和 rgb，省略 point_cloud。可选 {', '.join(FEATURE_FIELDS)}。",
    )
    selection = parser.add_mutually_exclusive_group()
    selection.add_argument(
        "--include",
        action="append",
        metavar="SOURCE_ID",
        help="仅导出指定的完整来源 ID，可重复。任一来源不合格即中止。",
    )
    selection.add_argument(
        "--exclude", action="append", default=[], metavar="SOURCE_ID", help="按完整来源 ID 排除示教，可重复指定。"
    )
    options = vars(parser.parse_args(argv))
    root, sessions = options["input_root"], options["sessions"]
    if root is None and not sessions:
        parser.error("需要基础示范目录或 --session NAME DIR")
    configure_logging()
    output = options.pop("output") or default_output_path(root or Path(sessions[0][1]))
    runtime = load_config(options.pop("config"))
    export_zarr(output_path=output, runtime=runtime, **options)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
