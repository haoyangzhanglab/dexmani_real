"""离线跟踪已发布 Raw，短暂缺帧时保持最近一次完整场景。"""

import argparse
from collections.abc import Iterable
from dataclasses import asdict
from pathlib import Path

from dexmani_real import PROJECT_DIR
from dexmani_real.config import positive_seconds
from dexmani_real.config.deployment import ExecutionConfig
from dexmani_real.config.perception import HOITrackingConfig
from dexmani_real.config.real import load_config
from dexmani_real.data.hoi_annotations import write_hoi
from dexmani_real.data.reader import RawReader, discover_episode_dirs
from dexmani_real.data.schema import RawDataError
from dexmani_real.perception.annotation import annotate_episode
from dexmani_real.perception.hoi import (
    check_tracker_inputs,
    load_task_template,
    load_tracking_inputs,
    resolve_tracking_config,
)


def _rgbd_frames(reader, timing, camera, depth):
    """逐控制行解码，重复来源只占一行，不再次构建跟踪帧。"""
    from cordvip_geometry import RGBDFrame

    for row, rgb in enumerate(reader.iter_rgb_frames(timing, skip_repeats=True)):
        if rgb is None:
            yield None
            continue
        yield RGBDFrame.from_camera(
            camera,
            {"rgb": rgb, "depth": depth[row], "timestamp_ns": timing["camera_ns"][row]},
            source_sequence=timing["camera_sequence"][row],
        )


def annotate_episodes(
    episodes: Iterable[str | Path],
    task: str | Path,
    *,
    tracking_config: HOITrackingConfig,
    overwrite: bool = False,
    repair_gaps: bool = False,
    hoi_max_age_s: float = ExecutionConfig().hoi_max_age_s,
) -> None:
    positive_seconds("hoi_max_age_s", hoi_max_age_s)
    task = Path(task).expanduser().resolve()
    template = load_task_template(task)
    config = resolve_tracking_config(tracking_config)
    settings = asdict(config)
    tracker = None

    for episode in episodes:
        with RawReader(episode) as reader:
            output = reader.path / "hoi.h5"
            if output.exists() and not overwrite:
                saved = reader.read_hoi(expected_template=template).tracking
                previous = saved["tracking_config"]
                changes = sorted(
                    key
                    for key in previous.keys() | settings.keys()
                    if key not in previous or key not in settings or previous[key] != settings[key]
                )
                if saved["hold_max_age_s"] != hoi_max_age_s:
                    changes.append("hold_max_age_s")
                if saved["repair_gaps"] != repair_gaps:
                    changes.append("repair_gaps")
                if changes:
                    raise RawDataError(f"{output}: HOI 设置不一致 {', '.join(changes)}，确认重算后使用 --overwrite")
                print(f"跳过已有 HOI：{reader.path}")
                continue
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

                check_tracker_inputs(config, prompts)
                tracker = SceneTracker(mesh_paths, workspace=PROJECT_DIR, config=config)
            print(f"标注 {reader.path}")
            frames = _rgbd_frames(reader, timing, camera, depth)
            poses, valid, provenance = annotate_episode(
                frames, tracker, prompts, timing, segment_starts, hoi_max_age_s=hoi_max_age_s, repair_gaps=repair_gaps
            )

        write_hoi(
            output,
            template,
            poses,
            base_from_camera,
            timing=timing,
            segment_starts=segment_starts,
            object_valid=valid,
            tracking_config=settings | provenance,
            overwrite=overwrite,
        )
        print(f"{output} 已写入 {len(poses)} 帧，完整场景 {valid.all(axis=1).sum()} 帧")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("input_root", metavar="INPUT_ROOT", type=Path, help="单条示教或包含 episode_* 的目录，支持 ~")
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
