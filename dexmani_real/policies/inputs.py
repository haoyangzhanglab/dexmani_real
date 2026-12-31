import time
from concurrent.futures import Future, ThreadPoolExecutor
from pathlib import Path
import numpy as np
from dexmani_real.calibration.io import load_pointcloud_plane
from dexmani_real.geometry.camera import CameraSnapshot
from dexmani_real.object_tracking.task import HOITrackingTask
from dexmani_real.observations.alignment import AlignedObservation, ObservationUnavailable, align_observation
from dexmani_real.observations.features import ObservationFeatures, camera_features, object_processing
from dexmani_real.observations.snapshot import Observation, record_control_state
from dexmani_real.observations.spec import ObservationSpec
from dexmani_real.policies.inference import MODEL_SHUTDOWN_TIMEOUT_S, wait_for_task
from dexmani_real.utils import reject_if, require, require_value

class PolicyInputs:
    def __init__(self, info, runtime, *, task_dir: str | Path | None = None):
        self.info = info
        training = info.data_processing
        alignment = None if training is None else training["alignment"]
        self.spec = ObservationSpec(info.observation_shapes, runtime, alignment=alignment)
        self.features = ObservationFeatures(self.spec)
        self.table_plane = load_pointcloud_plane(runtime) if self.spec.scene else None
        self.processing = self.features.processing_metadata(
            self.table_plane,
            rgb_shape=runtime.camera.image_shape,
        )
        if self.spec.camera_clock:
            self.processing["alignment"]["image_max_age_s"] = self.spec.image_max_age_s

        self.hoi = None
        if self.spec.hoi:
            if task_dir is None:
                raise ValueError("HOI policy requires --task-dir")
            self.hoi = HOITrackingTask(task_dir, runtime)
            self.processing["object_pointcloud"].update(object_processing(self.hoi))

        if training is not None:
            for field, processing in self.processing.items():
                require(training.get(field) == processing, f"{field}: 训练与实际预处理不一致")
        if self.hoi:
            self.hoi.check_resources()

        self.camera_parameters: dict[str, np.ndarray] = {}
        self.scene_worker: ThreadPoolExecutor | None = None
        self.scene_task: Future | None = None
        self.scene_key: tuple[int, int] | None = None

    def configure_camera(self, camera: CameraSnapshot) -> None:
        if self.spec.needs_images:
            self.features.configure_camera(camera, self.table_plane)
        if self.spec.scene:
            self.scene_worker = ThreadPoolExecutor(max_workers=1, thread_name_prefix="scene")
        self._rgb: dict[int, np.ndarray] = {}
        self.camera_parameters = camera_features(self.spec.fields, camera)

    def close(self):
        if self.scene_worker is not None:
            self.scene_worker.shutdown(wait=False)
            if self.scene_task is not None:
                self.scene_task.result(timeout=MODEL_SHUTDOWN_TIMEOUT_S)

    def _scene(self, camera, key, deadline_ns, service):
        reject_if(time.monotonic_ns() >= deadline_ns, "scene_timeout", ObservationUnavailable)

        # 同一控制权下的同一帧可复用计算结果，迟到的旧任务只回收。
        if key != self.scene_key:
            if self.scene_task is not None:
                require(self.scene_task.done(), "scene_busy", ObservationUnavailable)
                self.scene_task.result()

            assert self.scene_worker is not None
            frame = camera.read_sequence(key[1], fields=("rgb", "depth"))
            self.scene_task = self.scene_worker.submit(self.features.image, frame)
            self.scene_key = key

        task = self.scene_task
        assert task is not None
        status = wait_for_task(task, service, deadline_ns)
        if status != "done":
            self.scene_key = None
            raise ObservationUnavailable(f"scene_{status}")
        return require_value(task.result(), "pointcloud_invalid", ObservationUnavailable)

    def get_observation(
        self, hoi, robot, streams,
        *,
        tick, payload,
        service, deadline_ns=None,
    ) -> Observation:
        """模型使用时间对齐的历史，控制端另取本拍的实测反馈。"""

        def read_range(name, start, stop):
            return streams[name].read_range(start, stop, fields=self.spec.history_fields[name])

        control = robot.read_state()
        record_control_state(control, tick)
        cloud = hoi.read_cloud(int(tick["cloud_sequence"]), payload=payload) if hoi else None

        aligned = missing = None
        try:
            aligned = align_observation(
                tick, self.spec, read_range,
                hoi_sequence=cloud["sequence_id"] if cloud else None,
                payload=payload,
            )
            for name in ("reference_ns", "source_ns", "image_sequence"):
                tick[name] = getattr(aligned, name)

            if payload:
                if self.spec.scene:
                    scene_key = int(tick["generation"]), aligned.image_sequence
                    scene_deadline_ns = (
                        aligned.expires_ns if deadline_ns is None else min(deadline_ns, aligned.expires_ns)
                    )
                    aligned.values.update(self._scene(streams["camera"], scene_key, scene_deadline_ns, service))
                elif self.spec.rgb:
                    aligned.values.update(
                        streams["camera"].read_sequence(aligned.image_sequence, fields=("rgb", "color_frame_number"))
                    )
                if cloud is not None:
                    aligned.values["object_pointcloud"] = cloud["object_pointcloud"]
        except ObservationUnavailable as exc:
            missing = str(exc)

        return Observation(
            control.arm, control.hand, int(tick["control_ns"]),
            aligned=aligned,
            missing=missing,
        )

    def stack_history(self, rows: tuple[AlignedObservation, ...]) -> dict[str, np.ndarray]:
        spec = self.spec
        arrays = self.features.measured({
            key: np.stack([row.values[key] for row in rows])
            for key in spec.measured_inputs
        })

        # 只对真实观测做 FK。其余模态先补首帧引用，避免整段图像堆叠后再复制。
        padding = self.info.n_obs_steps - len(rows)
        if padding:
            indices = [0] * padding + list(range(len(rows)))
            arrays = {key: values[indices] for key, values in arrays.items()}
            rows = (rows[0],) * padding + rows

        if spec.rgb and not spec.scene:
            # 不同帧组可以复用同一张彩色图，只缓存当前窗口用到的校正结果。
            rgb_by_frame = {}
            images = []
            for row in rows:
                frame_id = int(row.values["color_frame_number"])
                if frame_id not in rgb_by_frame:
                    rgb_by_frame[frame_id] = (
                        self._rgb[frame_id] if frame_id in self._rgb else self.features.image(row.values)["rgb"]
                    )
                images.append(rgb_by_frame[frame_id])

            self._rgb = rgb_by_frame
            arrays["rgb"] = np.stack(images)

        for key, value in self.camera_parameters.items():
            arrays[key] = value[None].repeat(len(rows), axis=0)
        return {
            key: arrays[key] if key in arrays else np.stack([row.values[key] for row in rows])
            for key in spec.fields
        }
