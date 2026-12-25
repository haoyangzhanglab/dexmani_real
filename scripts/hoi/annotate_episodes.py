from pathlib import Path
import numpy as np
from dexmani_real.datasets.raw.hoi_annotations import write_hoi
from dexmani_real.datasets.raw.reader import RawEpisodeReader, discover_episode_dirs
from dexmani_real.datasets.raw.schema import RawDataError
from dexmani_real.geometry.camera import DepthProjector
from dexmani_real.object_tracking.task import HOITrackingTask, tracking_frame
from dexmani_real.observations.alignment import rgbd_in_sync
from dexmani_real.observations.features import object_processing
from dexmani_real.ui.cli import ConfigParser

def annotate_episodes(runtime, input_root, task_dir, overwrite):
    episodes = discover_episode_dirs(input_root)
    task = HOITrackingTask(task_dir, runtime)
    expected = object_processing(task.template, task.tracking_config)
    tracker = None
    for episode in episodes:
        with RawEpisodeReader(episode) as reader:
            output = reader.path / "hoi.h5"
            timing = reader.stream("camera")
            if output.exists() and not overwrite:
                saved = reader.read_hoi()
                if object_processing(saved.template, saved.tracking_config) != expected:
                    raise RawDataError(f"{output}: HOI 模板或跟踪设置不一致，确认重算后使用 --overwrite")
                print(f"跳过已有 HOI：{reader.path}")
                continue
            projector = DepthProjector(reader.calibrated_camera)
            synced = rgbd_in_sync(timing, round(1e9 / reader.camera_fps))
            rows = reader.iter_camera_frames(needed=synced)
            if tracker is None:
                task.check_resources()
                tracker = task.create_tracker()
            print(f"标注 {reader.path}")
            poses = np.full((len(timing), len(task.prompts), 4, 4), np.nan, np.float32)
            valid = np.zeros(poses.shape[:2], bool)
            scene = None
            for index, row in enumerate(rows):
                if row is None:
                    continue
                frame = tracking_frame(projector, row, source_sequence=row["sequence_id"])
                scene = tracker.initialize(frame, task.prompts) if scene is None else tracker.track(frame)
                for obj, name in enumerate(task.prompts):
                    if name in scene.poses:
                        poses[index, obj], valid[index, obj] = scene.poses[name], True
            write_hoi(reader, task, poses, valid, overwrite=overwrite)
        print(f"{output} 已写入 {len(timing)} 帧")

if __name__ == "__main__":
    parser = ConfigParser("离线标注录制中的物体轨迹")
    parser.add_argument("input_root", type=Path)
    parser.add_argument("task_dir", type=Path, help="含 task.json 的任务目录")
    parser.add_argument("--overwrite", action="store_true", help="替换已有结果")
    with parser.options() as (cfg, opts):
        annotate_episodes(cfg, **opts)
