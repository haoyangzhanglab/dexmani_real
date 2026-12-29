from pathlib import Path
import numpy as np
from dexmani_real.datasets.raw.hoi_annotations import write_hoi
from dexmani_real.datasets.raw.reader import RawEpisodeReader, discover_episode_dirs
from dexmani_real.datasets.raw.schema import RawDataError
from dexmani_real.geometry.projection import DepthProjector
from dexmani_real.object_tracking.task import HOITrackingTask
from dexmani_real.observations.alignment import rgbd_in_sync
from dexmani_real.ui.cli import ConfigParser

def annotate_episodes(runtime, input_root, task_dir, overwrite):
    episodes = discover_episode_dirs(input_root)
    task = HOITrackingTask(task_dir, runtime)
    tracker = None

    for episode in episodes:
        with RawEpisodeReader(episode) as reader:
            output = reader.path / "hoi.h5"
            if output.exists() and not overwrite:
                saved = reader.read_hoi()
                if saved.tracking_config != task.tracking_config or not saved.matches_template(task.template):
                    raise RawDataError(f"{output}: HOI 模板或跟踪设置不一致，确认重算后使用 --overwrite")
                print(f"跳过已有 HOI：{reader.path}")
                continue

            camera_timing = reader.stream("camera")
            projector = DepthProjector(reader.calibrated_camera)
            synced = rgbd_in_sync(camera_timing, round(1e9 / reader.camera_fps))
            frames = reader.iter_camera_frames(needed=synced)

            if tracker is None:
                task.check_resources()
                tracker = task.create_tracker()

            print(f"标注 {reader.path}")
            # 跳过的帧仍占原行，保证标注与 Raw 相机序列一一对应。
            poses = np.full((len(camera_timing), len(task.prompts), 4, 4), np.nan, np.float32)
            object_valid = np.zeros(poses.shape[:2], bool)
            frame_poses = None

            for frame_idx, frame in enumerate(frames):
                if frame is None:
                    continue
                frame_poses = task.track_frame(
                    tracker, projector, frame,
                    source_sequence=frame["sequence_id"],
                    initialize=frame_poses is None,
                )
                for obj_idx, name in enumerate(task.prompts):
                    if name in frame_poses:
                        poses[frame_idx, obj_idx] = frame_poses[name]
                        object_valid[frame_idx, obj_idx] = True

            write_hoi(reader, task, poses, object_valid, overwrite=overwrite)
        print(f"{output} 已写入 {len(camera_timing)} 帧")

if __name__ == "__main__":
    parser = ConfigParser("离线标注录制中的物体轨迹")
    parser.add_argument("input_root", type=Path)
    parser.add_argument("task_dir", type=Path, help="含 task.json 的任务目录")
    parser.add_argument("--overwrite", action="store_true", help="替换已有结果")
    cfg, opts = parser.options()
    annotate_episodes(cfg, **opts)
