"""
将 Raw episode 导出为 Canonical Zarr。
python scripts/export_zarr.py episodes/pick_place_toy
python scripts/export_zarr.py episodes/pick_place_toy --fields point_cloud action_ee joint_state
"""

from __future__ import annotations

import argparse
import logging
import os
import sys
from collections.abc import Sequence
from pathlib import Path

from tqdm import tqdm

from dexmani_real.config.real import load_config
from dexmani_real.data.export import (
    FIELD_INPUTS,
    ExportConfig,
    export_zarr,
)
from dexmani_real.utils.table_plane import load_table_plane


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Export published Raw episodes of one task to canonical Zarr. "
            "Export native segments; reject damaged whole Raw and continue."
        )
    )
    parser.add_argument(
        "input_root",
        type=Path,
        metavar="INPUT_ROOT",
        help="One Raw task directory containing episode_* subdirectories, or one episode directory.",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=None,
        help=(
            "Alternative canonical Zarr output path for this task "
            "(default: datasets/<supplied-task-directory>.zarr, using the parent for a single episode). "
            "Stored task_name metadata comes from Raw meta.task_label. "
            "The destination must be new; a new target inside the input directory is allowed."
        ),
    )
    parser.add_argument(
        "--config",
        type=Path,
        default=None,
        help="Trusted Python experiment file exporting CONFIG: RealConfig.",
    )
    parser.add_argument(
        "--fields", nargs="+", choices=tuple(FIELD_INPUTS),
        help=(
            "Defaults to all Raw-derived fields, plus object_pointcloud if every selected episode "
            "has hoi.h5. RGB/depth use the fixed-K pinhole grid. "
            "action and action_ee hold fully submitted joint targets within each segment and fill "
            "leading rows from the segment's first joint feedback. Joint observations and their FK "
            "geometry use measured joints from each Raw row. HOI clouds use annotations for those rows."
        ),
    )
    parser.add_argument(
        "--exclude",
        action="append",
        default=[],
        metavar="EPISODE",
        help="Exclude a whole episode by directory name; may be repeated. Unknown names are rejected.",
    )
    return parser


def default_output_path(input_root: Path) -> Path:
    input_root = input_root.expanduser()
    supplied_path = Path(os.path.abspath(input_root))
    task_dir = supplied_path.parent if (input_root / "data.h5").is_file() else supplied_path
    output_stem = task_dir.name
    if not output_stem:
        raise ValueError("input_root must name one task directory, e.g. episodes/pick_place_toy")
    return Path("datasets") / f"{output_stem}.zarr"


def load_processing_config(path: Path | None, fields) -> ExportConfig:
    """Load processing values; read the current table plane only for table removal."""
    runtime = load_config(path)
    plane = (
        load_table_plane(runtime.environment.table_plane_path)
        if (fields is None or "point_cloud" in fields) and runtime.pointcloud.remove_table else None
    )
    return ExportConfig(
        pointcloud=runtime.pointcloud,
        hand_pointcloud=runtime.hand_pointcloud,
        table_plane_abcd=plane,
    )


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    output_path = (
        args.output if args.output is not None else default_output_path(args.input_root)
    )
    processing = load_processing_config(args.config, args.fields)
    from dexmani_real.utils.log import configure_logging

    configure_logging()
    progress = tqdm(desc="Raw to canonical Zarr", unit="episode", file=sys.stderr)

    def update_progress(completed, total):
        progress.total = total
        progress.update(completed - progress.n)

    result = None
    try:
        result = export_zarr(
            args.input_root,
            output_path,
            processing=processing,
            fields=args.fields,
            exclude=tuple(args.exclude),
            progress_callback=update_progress,
        )
    finally:
        try:
            progress.close()
            if result is not None:
                print(
                    f"{result['path']}: {result['source_count']} sources, "
                    f"{result['episode_count']} segments, {result['total_frames']} frames\n"
                    f"Rejected {len(result['rejected_episodes'])}; "
                    f"explicitly excluded {len(result['excluded_episodes'])}.",
                    file=sys.stderr, flush=True,
                )
        except (OSError, ValueError):
            logging.getLogger("dexmani_real.export_zarr").warning(
                "Could not finish terminal output for %s", output_path, exc_info=True,
            )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
