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
    add("--holdout", type=Path, help="固定留出集 Zarr，按录制身份排除全部相关片段")
    add("--config", type=Path, help="导出 CONFIG 的可信 Python 实验配置。")
    add(
        "--supervision",
        choices=SUPERVISION_SOURCES,
        default="human",
        help="含动作时选择标签来源，human 默认选人工新动作，policy 选自主新动作。",
    )
    add(
        "--reviewed-prefix",
        dest="reviewed_prefixes",
        action="append",
        nargs=2,
        metavar=("SOURCE_ID", "STOP"),
        help="中断录制只允许使用人工复核过的 [0, STOP) 行，含纯观测导出，可重复",
    )
    add("--min-window-frames", type=int, metavar="N", help="统计段内连续 N 帧的窗口数，不过滤短段")
    add("--strict-missing", action="store_true", help="必需观测缺失时拒收整份 Raw，默认切段")
    add("--repaired-hoi", action="store_true", help="单独导出开启离线回补的 HOI 数据")
    fields = parser.add_mutually_exclusive_group()
    fields.add_argument(
        "--preset", choices=FIELD_PRESETS, help="默认 dp3。flowmatch 的 RGB 跟随场景云。cordvip 需要物体跟踪结果。"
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
    prefixes = options["reviewed_prefixes"] or ()
    if len({name for name, _ in prefixes}) != len(prefixes):
        parser.error("同一来源只能指定一个复核区间")
    try:
        options["reviewed_prefixes"] = {name: int(stop) for name, stop in prefixes}
    except ValueError:
        parser.error("STOP 必须为整数")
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
