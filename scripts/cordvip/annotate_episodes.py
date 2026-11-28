"""
离线跟踪已发布 Raw，短暂缺帧时保持最近一次完整场景。
python scripts/cordvip/annotate_episodes.py \
  episodes/pnp_apple_banana/episode_20261120_193502 \
  --task-dir assets/pointcloud_template/object/pnp_apple_banana
"""

import argparse
import math
from collections.abc import Iterable
from dataclasses import asdict
from pathlib import Path

from dexmani_real.config.deployment import ExecutionConfig
from dexmani_real.config.perception import HOITrackingConfig
from dexmani_real.config.real import load_config
from dexmani_real.data.hoi import write_hoi
from dexmani_real.data.raw import (
    CAMERA_TIMING_DTYPE,
    CAMERA_TIMING_FIELDS,
    RawDataError,
    RawReader,
    discover_episode_dirs,
    open_hoi_file,
)
from dexmani_real.perception.annotation import annotate_episode
from dexmani_real.perception.hoi import (
    load_task_template,
    load_tracking_inputs,
    prepare_tracking_config,
)

ROOT = Path(__file__).resolve().parents[2]


def annotate_episodes(
    episodes: Iterable[str | Path],
    task: str | Path,
    *,
    tracking_config: HOITrackingConfig,
    overwrite: bool = False,
    repair_gaps: bool = False,
    hoi_max_age_s: float = ExecutionConfig().hoi_max_age_s,
) -> None:
    if type(hoi_max_age_s) not in (int, float) or not math.isfinite(hoi_max_age_s) or hoi_max_age_s <= 0:
        raise ValueError("hoi_max_age_s requires a finite positive value")
    task = Path(task).expanduser().resolve()
    template = load_task_template(task)
    tracker = None

    for episode in episodes:
        with RawReader(episode) as reader:
            output = reader.path / "hoi.h5"
            if output.exists() and not overwrite:
                with open_hoi_file(reader, expected_template=template):
                    print(f"跳过已有 HOI：{reader.path}")
                continue
            if reader.num_frames == 0:
                raise RawDataError("空 Episode")
            timing = reader.read_timing(source_clocks=("camera_ns",))
            segment_starts = reader.segment_starts
            camera = reader.read_camera()
            base_from_camera = camera.T_xarm_base_from_color
            if base_from_camera is None:
                raise RawDataError(f"Raw {reader.path}: HOI 必须有记录的相机外参")
            depth = reader["depth"]
            if tracker is None:
                mesh_paths, prompts = load_tracking_inputs(task, template["object_names"].tolist())
                from cordvip_geometry import SceneTracker

                config = prepare_tracking_config(tracking_config, ROOT, prompts)
                tracker = SceneTracker(mesh_paths, workspace=ROOT, config=config)
            poses, quality, valid, provenance = annotate_episode(
                reader, tracker, template, prompts, timing, camera=camera, depth=depth,
                segment_starts=segment_starts, hoi_max_age_s=hoi_max_age_s, repair_gaps=repair_gaps,
            )

        output = write_hoi(
            output,
            template,
            poses,
            base_from_camera,
            camera_timing=timing[list(CAMERA_TIMING_FIELDS)].astype(CAMERA_TIMING_DTYPE),
            quality=quality,
            object_valid=valid,
            tracking_config=asdict(config) | provenance,
            overwrite=overwrite,
        )
        print(f"{output} 已写入 {len(poses)} 帧")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument(
        "input_root",
        metavar="INPUT_ROOT",
        type=Path,
        help="一个 Episode，或直接包含 episode_* 子目录的数据目录；相对 cwd，支持 ~",
    )
    parser.add_argument("--task-dir", type=Path, required=True, help="任务资产目录；相对 cwd，支持 ~")
    parser.add_argument("--config", type=Path, help="导出 CONFIG: RealConfig 的可信 Python 配置")
    parser.add_argument("--overwrite", action="store_true", help="显式重算并原子替换已有 hoi.h5")
    parser.add_argument("--repair-gaps", action="store_true", help="离线回补有同段观测锚点的短位姿缺口")
    args = parser.parse_args(argv)
    config = load_config(args.config)
    annotate_episodes(
        discover_episode_dirs(args.input_root),
        args.task_dir,
        overwrite=args.overwrite,
        repair_gaps=args.repair_gaps,
        tracking_config=config.hoi_tracking,
        hoi_max_age_s=config.execution.hoi_max_age_s,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
