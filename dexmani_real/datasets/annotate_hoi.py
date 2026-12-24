"""按 Raw 的原始帧序号跟踪，每轮独立保存可追溯的物体位姿。"""

from __future__ import annotations

from collections.abc import Iterable
from pathlib import Path
from typing import TYPE_CHECKING

from dexmani_real.datasets.raw.hoi_annotations import write_hoi
from dexmani_real.datasets.raw.reader import RawEpisodeReader
from dexmani_real.datasets.raw.schema import RawDataError
from dexmani_real.geometry.camera import DepthProjector
from dexmani_real.object_tracking.annotation import annotate_episode
from dexmani_real.object_tracking.task import HOITrackingTask, tracking_frame
from dexmani_real.observations.alignment import rgbd_in_sync
from dexmani_real.utils.validation import positive_number

if TYPE_CHECKING:
    from dexmani_real.configs.real import RealConfig


def annotate_episodes(
    episodes: Iterable[str | Path],
    task: str | Path,
    runtime: RealConfig,
    *,
    overwrite: bool = False,
    repair_gaps: bool = False,
) -> None:
    hoi_max_age_s = positive_number("hoi_max_age_s", runtime.execution.hoi_max_age_s)
    repair_window_s = positive_number("hoi_repair_window_s", runtime.hoi_repair_window_s) if repair_gaps else None
    tracking = HOITrackingTask(task, runtime.hoi_tracking)
    expected = tracking.settings(hoi_max_age_s, repair_window_s=repair_window_s)
    tracker = None

    for episode in episodes:
        with RawEpisodeReader(episode) as reader:
            output = reader.path / "hoi.h5"
            timing = reader.stream("camera")
            if output.exists() and not overwrite:
                saved = reader.read_hoi(expected_template=tracking.template).tracking
                changes = [key for key, value in expected.items() if saved[key] != value]
                if changes:
                    raise RawDataError(f"{output}: HOI 设置不一致 {', '.join(changes)}，确认重算后使用 --overwrite")
                print(f"跳过已有 HOI：{reader.path}")
                continue
            segment_starts = reader.camera_segment_starts
            camera = reader.calibrated_camera
            projector = DepthProjector(camera)
            synced = rgbd_in_sync(timing, round(1e9 / reader.camera_fps))
            rows = reader.iter_camera_frames(needed=synced)
            if tracker is None:
                tracking.check_resources()
                tracker = tracking.create_tracker()
            print(f"标注 {reader.path}")
            frames = (
                tracking_frame(projector, row, source_sequence=row["sequence_id"]) if row else None for row in rows
            )
            poses, valid, provenance = annotate_episode(
                frames,
                tracker,
                tracking.prompts,
                timing,
                segment_starts,
                hoi_max_age_s=hoi_max_age_s,
                repair_window_s=repair_window_s,
            )

        write_hoi(
            output,
            tracking.template,
            poses,
            camera,
            timing=timing,
            segment_starts=segment_starts,
            object_valid=valid,
            tracking_config=expected["tracking_config"] | provenance,
            overwrite=overwrite,
        )
        print(f"{output} 已写入 {len(poses)} 帧，完整场景 {valid.all(axis=1).sum()} 帧")
