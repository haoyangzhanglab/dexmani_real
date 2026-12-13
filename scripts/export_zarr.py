"""
将 Raw episode 导出为 Canonical Zarr。
python scripts/export_zarr.py episodes/pick_place_toy
python scripts/export_zarr.py episodes/pick_place_toy --fields point_cloud action_ee joint_state
"""

from __future__ import annotations

import argparse
import os
from collections.abc import Sequence
from pathlib import Path

from dexmani_real.calibration.table_plane import load_table_plane
from dexmani_real.config.real import load_config
from dexmani_real.data.export import FIELD_INPUTS, ExportConfig, export_zarr
from dexmani_real.utils.log import configure_logging


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="按连续段导出 Zarr。输入损坏时跳过整条 Raw，继续处理其余示教。")
    parser.add_argument("input_root", type=Path, help="包含 episode_* 的任务目录或单条 Raw 目录。")
    parser.add_argument(
        "--output", type=Path,
        help="新输出路径，默认 datasets/<任务目录名>.zarr，单条 Raw 取父目录名。task_name 来自 Raw。",
    )
    parser.add_argument("--config", type=Path, help="导出 CONFIG 的可信 Python 实验配置。")
    parser.add_argument(
        "--fields", nargs="+", choices=FIELD_INPUTS, metavar="FIELD",
        help=(
            f"可选字段包括 {', '.join(FIELD_INPUTS)}。 默认全部导出，任一所选 Raw 缺少 hoi.h5 时"
            "默认跳过 object_pointcloud。 动作要求段首有完整提交，段内沿用最近目标。"
            "关节状态与正向运动学使用实测关节角。 RGB 与深度使用固定内参的针孔图像。"
        ),
    )
    parser.add_argument(
        "--exclude", action="append", default=[], metavar="EPISODE",
        help="按目录名排除整条示教，可重复指定。名称不存在时报错。",
    )
    return parser.parse_args(argv)


def default_output_path(input_root: Path) -> Path:
    input_root = input_root.expanduser()
    supplied_path = Path(os.path.abspath(input_root))
    task_dir = supplied_path.parent if (input_root / "data.h5").is_file() else supplied_path
    output_stem = task_dir.name
    if not output_stem:
        raise ValueError("input_root must name one task directory, e.g. episodes/pick_place_toy")
    return Path("datasets") / f"{output_stem}.zarr"


def main(argv: Sequence[str] | None = None) -> int:
    args = parse_args(argv)
    configure_logging()
    output_path = args.output or default_output_path(args.input_root)
    runtime = load_config(args.config)
    plane = None
    if runtime.pointcloud.remove_table and (args.fields is None or "point_cloud" in args.fields):
        plane = load_table_plane(runtime.environment.table_plane_path)
    processing = ExportConfig(
        pointcloud=runtime.pointcloud, hand_pointcloud=runtime.hand_pointcloud, table_plane_abcd=plane,
    )
    export_zarr(args.input_root, output_path, processing=processing, fields=args.fields, exclude=args.exclude)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
