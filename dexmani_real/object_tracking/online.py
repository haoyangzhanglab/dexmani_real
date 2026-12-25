import time
from dexmani_real.geometry.camera import CameraSnapshot, DepthProjector
from dexmani_real.object_tracking.task import HOITrackingTask, tracking_frame, transform_task_points
from dexmani_real.observations.alignment import rgbd_in_sync

def run_hoi_worker(shared, camera: CameraSnapshot, task: HOITrackingTask, fps: int) -> None:
    projector = DepthProjector(camera)
    period = round(1e9 / fps)
    names = task.template["object_names"].tolist()
    request_sequence = last_sequence = 0
    command = None
    tracker = task.create_tracker()
    shared.hoi_ready.value = True
    while shared.is_running.value:
        if (seq := shared.hoi_request.latest_sequence) != request_sequence:
            command = shared.hoi_request.read_sequence(seq)
            request_sequence, last_sequence, initialize = seq, command["after_sequence"], True
        if command is None or not command["active"]:
            time.sleep(0.005)
            continue
        sequence = shared.camera.latest_sequence
        if sequence <= last_sequence:
            time.sleep(0.001)
            continue
        last_sequence = sequence
        data = shared.camera.read_sequence(sequence)
        if data["timestamp_ns"] <= command["after_ns"] or not rgbd_in_sync(data, period):
            continue
        frame = tracking_frame(projector, data, source_sequence=last_sequence)
        scene = tracker.initialize(frame, task.prompts) if initialize else tracker.track(frame)
        initialize = False
        if len(scene.poses) != len(names):
            continue  # 保留同一请求的有效发布，由读取端按其原始时间戳判断时效。
        points = transform_task_points(task.template, [scene.poses[name] for name in names], camera.T_xarm_base_from_color)
        # 在途旧结果保留原请求标记，由读取端统一隔离已结束的 episode。
        shared.cloud.write(sequence_id=last_sequence, timestamp_ns=data["timestamp_ns"], request_sequence=request_sequence,
                           object_pointcloud=points)
