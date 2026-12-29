import time
from dexmani_real.geometry.camera import CameraSnapshot
from dexmani_real.geometry.projection import DepthProjector
from dexmani_real.object_tracking.task import HOITrackingTask
from dexmani_real.observations.alignment import rgbd_in_sync
from dexmani_real.observations.object_template import transform_task_points

def run_hoi_worker(shared, camera: CameraSnapshot, task: HOITrackingTask, fps: int) -> None:
    projector = DepthProjector(camera)
    period_ns = round(1e9 / fps)

    request_seq = last_frame_seq = 0
    request = None
    tracker = task.create_tracker()
    shared.hoi_ready.value = True

    while shared.is_running.value:
        latest_seq = shared.hoi_request.latest_sequence
        if latest_seq != request_seq:
            request = shared.hoi_request.read_sequence(latest_seq)
            request_seq = latest_seq
            last_frame_seq = request["after_sequence"]
            initialize = True

        if request is None or not request["active"]:
            time.sleep(0.005)
            continue

        frame_seq = shared.camera.latest_sequence
        if frame_seq <= last_frame_seq:
            time.sleep(0.001)
            continue

        last_frame_seq = frame_seq
        frame = shared.camera.read_sequence(frame_seq)
        # 新帧组可能复用请求前的 RGB 或深度帧，还要核对较早一路的接收时间。
        if frame["timestamp_ns"] <= request["after_ns"] or not rgbd_in_sync(frame, period_ns):
            continue

        poses = task.track_frame(
            tracker, projector, frame,
            source_sequence=last_frame_seq,
            initialize=initialize,
        )
        initialize = False
        if len(poses) != len(task.prompts):
            # 部分跟踪失败时保留上次完整结果，由读取端按原时间戳判断时效。
            continue

        camera_from_objects = [poses[name] for name in task.prompts]
        points_base = transform_task_points(task.template, camera_from_objects, camera.T_xarm_base_from_color)

        # 计算期间可能已切换轮次。保留原请求序号，供读取端剔除旧结果。
        shared.cloud.write(
            sequence_id=last_frame_seq,
            timestamp_ns=frame["timestamp_ns"],
            request_sequence=request_seq,
            object_pointcloud=points_base,
        )
