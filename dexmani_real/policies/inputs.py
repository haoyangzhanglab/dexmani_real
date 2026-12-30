import time
from concurrent.futures import Future, ThreadPoolExecutor
from pathlib import Path
import numpy as np
from dexmani_real.calibration.io import load_pointcloud_plane
from dexmani_real.geometry.camera import CameraSnapshot
from dexmani_real.object_tracking.task import HOITrackingTask
from dexmani_real.observations.alignment import AlignedObservation, ObservationUnavailable, align_observation
from dexmani_real.observations.features import ObservationFeatures, camera_features, object_processing
from dexmani_real.observations.snapshot import Observation, read_control_state
from dexmani_real.observations.spec import ObservationSpec
from dexmani_real.observations.streams import CAMERA_TIMESTAMPS
from dexmani_real.policies.inference import MODEL_SHUTDOWN_TIMEOUT_S, wait_for_task
from dexmani_real.utils import reject_if, require, require_value

class PolicyInputs:
    def __init__(self, info, runtime, *, task_dir: str | Path | None = None):
        self.info = info
        self.spec = ObservationSpec(info.observation_shapes, runtime, alignment=info.data_processing["alignment"])
        self.features = ObservationFeatures(self.spec)
        self.table_plane = load_pointcloud_plane(runtime) if self.spec.scene else None
        self.processing = self.features.processing_metadata(
            self.table_plane,
            rgb_shape=runtime.camera.image_shape,
        )

        self.hoi = None
        if self.spec.hoi:
            if task_dir is None:
                raise ValueError("HOI policy requires --task-dir")
            self.hoi = HOITrackingTask(task_dir, runtime)
            self.processing["object_pointcloud"].update(object_processing(self.hoi))

        for field, processing in self.processing.items():
            require(info.data_processing[field] == processing, f"{field}: 训练与实际预处理不一致")
        if self.hoi:
            self.hoi.check_resources()

        self.camera_parameters: dict[str, np.ndarray] = {}
        self.scene_worker: ThreadPoolExecutor | None = None
        self.scene_task: Future | None = None
        self.scene_key: tuple[int, int] | None = None

        hand_fields = ("timestamp_ns", "qpos") if "hand_qpos" in self.spec.joint_inputs else ("timestamp_ns",)
        clock = self.spec.camera_clock
        camera_fields = CAMERA_TIMESTAMPS if clock == "timestamp_ns" else (clock,)
        arm_fields = ("timestamp_ns",) if "arm" in self.spec.clock_only else None
        self.history_fields = {"arm": arm_fields, "hand": hand_fields, "camera": camera_fields}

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
        *, tick, payload, service, deadline_ns=None,
    ):
        """模型使用时间对齐的历史，控制端另取本拍的实测反馈。"""

        def read_range(name, start, stop):
            return streams[name].read_range(start, stop, fields=self.history_fields[name])

        control = read_control_state(robot, tick)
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

            if payload and self.spec.scene:
                scene_key = int(tick["generation"]), aligned.image_sequence
                scene_by_ns = aligned.expires_ns if deadline_ns is None else min(deadline_ns, aligned.expires_ns)
                aligned.values.update(self._scene(streams["camera"], scene_key, scene_by_ns, service))
            elif payload and self.spec.rgb:
                aligned.values.update(
                    streams["camera"].read_sequence(aligned.image_sequence, fields=("rgb",))
                )

            if payload and cloud is not None:
                aligned.values["object_pointcloud"] = cloud["object_pointcloud"]
        except ObservationUnavailable as exc:
            missing = str(exc)

        return Observation(control.arm, control.hand, int(tick["control_ns"]), aligned=aligned, missing=missing)

    def stack_history(self, rows: tuple[AlignedObservation, ...]) -> dict[str, np.ndarray]:
        spec = self.spec
        arrays = self.features.measured({
            key: np.stack([row.values[key] for row in rows])
            for key in spec.joint_inputs
        })

        # 只对真实观测做 FK。其余模态先补首帧引用，避免整段图像堆叠后再复制。
        padding = self.info.n_obs_steps - len(rows)
        if padding:
            indices = [0] * padding + list(range(len(rows)))
            arrays = {key: values[indices] for key, values in arrays.items()}
            rows = (rows[0],) * padding + rows

        if spec.rgb and not spec.scene:
            # 多个控制拍可能对齐到同一帧，只校正一次。
            frames = {row.image_sequence: row.values for row in rows}
            cached_rgb = self._rgb
            self._rgb = {
                seq: cached_rgb[seq] if seq in cached_rgb else self.features.image(frame)["rgb"]
                for seq, frame in frames.items()
            }
            arrays["rgb"] = np.stack([self._rgb[row.image_sequence] for row in rows])

        for key, value in self.camera_parameters.items():
            arrays[key] = value[None].repeat(len(rows), axis=0)
        return {
            key: arrays[key] if key in arrays else np.stack([row.values[key] for row in rows])
            for key in spec.fields
        }
