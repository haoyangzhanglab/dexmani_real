from pathlib import Path

from dexmani_real.datasets.raw.hoi_annotations import write_hoi
from dexmani_real.datasets.raw.reader import RawEpisodeReader
from dexmani_real.datasets.raw.recorder import discover_episode_dirs
from dexmani_real.datasets.raw.schema import RawDataError
from dexmani_real.geometry.camera import DepthProjector
from dexmani_real.object_tracking.annotation import annotate_episode
from dexmani_real.object_tracking.task import HOITrackingTask, tracking_frame
from dexmani_real.observations.alignment import rgbd_in_sync
from dexmani_real.ui.cli import ConfigParser


def annotate_episodes(runtime, input_root, task_dir, overwrite, repair_gaps):
    episodes = discover_episode_dirs(input_root)
    tracking = HOITrackingTask(task_dir, runtime.hoi_tracking)
    window = runtime.hoi_repair_window_s if repair_gaps else None
    timing_options = {"hoi_max_age_s": runtime.execution.hoi_max_age_s, "repair_window_s": window}
    expected = tracking.settings(**timing_options)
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
            projector = DepthProjector(reader.calibrated_camera)
            synced = rgbd_in_sync(timing, round(1e9 / reader.camera_fps))
            rows = reader.iter_camera_frames(needed=synced)
            if tracker is None:
                tracking.check_resources()
                tracker = tracking.create_tracker()
            print(f"标注 {reader.path}")
            frames = (
                tracking_frame(projector, row, source_sequence=row["sequence_id"]) if row else None for row in rows
            )
            starts = reader.camera_segment_starts
            result = annotate_episode(frames, tracker, tracking.prompts, timing, starts, **timing_options)
            write_hoi(reader, tracking.template, result, expected["tracking_config"], overwrite=overwrite)
        print(f"{output} 已写入 {len(timing)} 帧")


if __name__ == "__main__":
    parser = ConfigParser("离线标注录制中的物体轨迹")
    parser.add_argument("input_root", type=Path)
    parser.add_argument("task_dir", type=Path, help="含 task.json 的任务目录")
    parser.add_argument("--overwrite", action="store_true", help="替换已有结果")
    parser.add_argument("--repair-gaps", action="store_true")
    with parser.options() as (cfg, opts):
        annotate_episodes(cfg, **opts)
