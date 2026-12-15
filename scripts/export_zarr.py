"""按连续段导出 Zarr。输入损坏时跳过整条 Raw，继续处理其余示教。"""

import argparse
import os
from collections.abc import Sequence
from pathlib import Path

from dexmani_real.config.real import load_config
from dexmani_real.data.export import export_zarr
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
    add("input_root", type=Path, help="包含 episode_* 的任务目录或单条 Raw 目录。")
    add("--output", type=Path, help="默认 datasets/<任务目录名>.zarr，单条 Raw 取父目录名")
    add("--config", type=Path, help="导出 CONFIG 的可信 Python 实验配置。")
    add(
        "--fields",
        nargs="+",
        choices=FEATURE_FIELDS,
        metavar="FIELD",
        help=f"可选 {', '.join(FEATURE_FIELDS)}。默认全选。任一 Raw 缺少 hoi.h5 时默认跳过 object_pointcloud。",
    )
    add("--exclude", action="append", default=[], metavar="EPISODE", help="按目录名排除示教，可重复指定")
    args = parser.parse_args(argv)
    configure_logging()
    output_path = args.output or default_output_path(args.input_root)
    runtime = load_config(args.config)
    export_zarr(args.input_root, output_path, runtime, fields=args.fields, exclude=args.exclude)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
