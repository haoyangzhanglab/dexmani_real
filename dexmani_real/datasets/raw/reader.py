import json
from collections.abc import Iterable
from contextlib import ExitStack
from functools import cached_property
from pathlib import Path
import h5py
import numpy as np
from numpy.lib.recfunctions import structured_to_unstructured
from dexmani_real.actions import ACTION_SEMANTICS
from dexmani_real.calibration.io import normalize_table_plane
from dexmani_real.datasets.raw import command_log, rgbd, schema
from dexmani_real.datasets.raw.hoi_annotations import HOIAnnotations, load_hoi
from dexmani_real.datasets.raw.schema import RawDataError, require_raw
from dexmani_real.geometry.camera import CAMERA_SNAPSHOT, CameraSnapshot
from dexmani_real.kinematics import robot_model
from dexmani_real.observations.snapshot import TICK_DTYPE
from dexmani_real.robots.xhand import feedback
from dexmani_real.robots.xhand.tactile_calibration import TactileCalibration
from dexmani_real.utils import require, require_value, sampling_period_ns
from dexmani_real.utils.shared_memory import sample_dtype

def published_raw_path(requested: Path) -> Path:
    resolved = requested.resolve()
    require_raw(
        not any(p.name.startswith(schema.STAGING_PREFIX) for p in (requested, resolved)),
        f"unpublished Raw: {requested}",
    )
    return resolved

def discover_episode_dirs(input_root: str | Path) -> tuple[Path, ...]:
    requested = Path(input_root).expanduser()
    if (requested / "data.h5").is_file() or (requested / "episode.json").is_file():
        episode = published_raw_path(requested)
        return (requested.absolute() if requested.is_symlink() else episode,)

    root = requested.resolve()
    require(root.is_dir(), root, NotADirectoryError)
    episodes = tuple(sorted(p for p in root.iterdir() if p.name.startswith("episode_") and p.is_dir()))
    require(episodes, f"no episode directories found in {root}", FileNotFoundError)
    return episodes

def _records(group: h5py.Group, name: str, dtype: np.dtype) -> h5py.Dataset:
    data = group[name]
    require_raw(
        isinstance(data, h5py.Dataset) and data.ndim == 1 and data.dtype == dtype,
        f"{name}: invalid record layout",
    )
    return data

class RawEpisodeReader(ExitStack):
    def __init__(self, episode_path: str | Path, *, tactile: Iterable[str] | None = ()):
        super().__init__()
        self.path = published_raw_path(Path(episode_path).expanduser())

        # 只有所有字段验收通过，文件句柄才交给 reader 管理。
        with schema.raw_input(), ExitStack() as cleanup:
            data = cleanup.enter_context(h5py.File(self.path / "data.h5", "r"))
            self.meta = data["meta"].attrs

            self.recorded_streams = json.loads(self.meta["recorded_streams"])
            self.tactile_channels = json.loads(self.meta["tactile_channels"])
            for entries in (self.recorded_streams, self.tactile_channels):
                require_raw(
                    isinstance(entries, list) and all(isinstance(name, str) for name in entries),
                    "invalid recording manifest",
                )

            self.ticks = _records(data, "control/ticks", TICK_DTYPE)[:]
            self.commands = _records(data, "control/commands", schema.COMMAND_DTYPE)[:]
            self.events = _records(data, "control/events", schema.EVENT_DTYPE)[:]

            self.num_ticks = len(self.ticks)
            require_raw(self.num_ticks, "empty control log")
            control_ns, cutoff_ns = self.ticks["control_ns"], self.ticks["cutoff_ns"]
            require_raw(schema.positive_increasing(control_ns), "invalid control clock")
            require_raw(
                (control_ns <= cutoff_ns).all() and (cutoff_ns[:-1] <= control_ns[1:]).all(),
                "invalid tick cutoff",
            )

            self.task_label = self.meta["task_label"]
            self.episode_id = self.meta["episode_id"]
            schema.validate_task_label(self.task_label)
            require_raw(isinstance(self.episode_id, str) and self.episode_id, "invalid episode_id")
            self.control_hz = schema.numeric_metadata_scalar(self.meta, "control_hz")
            require_raw(
                all(self.meta.get(key) == value for key, value in ACTION_SEMANTICS.items()),
                "invalid action semantics",
            )

            self.period_ns = sampling_period_ns(self.control_hz)
            self.actions, self.boundaries = command_log.index_commands(
                self.ticks, self.commands, self.period_ns,
            )

            self.parameters = json.loads(self.meta["effective_parameters"])
            self.datasets = data["streams"]
            require_raw(
                isinstance(self.datasets, h5py.Group) and isinstance(self.parameters, dict),
                "invalid streams or parameters",
            )

            streams = set(self.recorded_streams)
            hand_enabled = self.meta["hand_enabled"]
            require_raw(isinstance(hand_enabled, (bool, np.bool_)) and hand_enabled, "Raw requires XHand")
            require_raw({"arm", "hand", "overcurrent"} <= streams, "missing robot streams")

            self._camera = CAMERA_SNAPSHOT.validate_json(self.meta["camera_snapshot"])
            require_raw(
                ("camera" in streams)
                == ("camera" in self.datasets)
                == ("depth" in self.datasets)
                == (self._camera is not None),
                "camera snapshot and recorded RGB-D streams disagree",
            )
            if self._camera is not None:
                self._camera.require_depth()

            recorded = tuple(self.tactile_channels)
            require_raw(recorded in ((), feedback.TACTILE_CHANNELS), "invalid tactile channels")
            self.stream_dtypes = schema.stream_dtypes(recorded)

            # 先校验完整布局，再投影到本次需要的手部字段。
            self._hand_datasets = {
                name: _records(self.datasets, name, self.stream_dtypes[name])
                for name in ("hand", "overcurrent")
            }
            require_raw(isinstance(self.parameters["hand_device_info"], dict), "invalid hand_device_info")
            require_raw(self.meta["hand_current_unit"] == "mA", "hand current unit")

            # None 读取完整触觉，空集合可跳过大块触觉数据。
            requested = set(recorded if tactile is None else tactile)
            require_raw(
                requested.issubset(recorded),
                "requested tactile channel was not recorded",
            )
            if len(requested) < len(recorded):
                columns = sample_dtype(feedback.hand_state_dtype(requested)).names
                self._hand_datasets["hand"] = self._hand_datasets["hand"].fields(columns)

            self.calibration = None
            if requested:
                require_raw(self.meta["hand_tactile_unit"] == "sdk_count", "tactile unit")
                require_raw(
                    self.meta["hand_tactile_finger_order"] == schema.TACTILE_FINGER_ORDER,
                    "finger order",
                )

                self.calibration = TactileCalibration.from_metadata(
                    self.parameters["tactile_calibration"], requested,
                    contact_limits=self.parameter("hand", "tactile_contact_limits"),
                    residual_limits=self.parameter("hand", "tactile_residual_limits"),
                )

            self._streams: dict[str, np.ndarray] = {}
            self.callback(cleanup.pop_all().close)

    def parameter(self, section: str, key: str):
        values = self.parameters.get(section)
        require_raw(
            isinstance(values, dict) and key in values,
            f"missing effective_parameters.{section}.{key}",
        )
        return values[key]

    def checked_targets(self, rows, arm_limits, hand_limits) -> np.ndarray:
        """训练和回放共用限位检查，错误位置始终用 Raw 拍号。"""
        lower, upper = np.column_stack((arm_limits, hand_limits))
        targets = structured_to_unstructured(self.actions[["arm_target", "hand_target"]], copy=False)[rows]
        valid = (lower <= targets) & (targets <= upper)
        if not valid.all():
            sample, joint = divmod(valid.argmin(), valid.shape[1])
            tick = int(rows[sample])
            name = robot_model.ARM_HAND_JOINT_NAMES[joint]
            device = "arm" if joint < robot_model.ARM_DOF else "hand"
            raise RawDataError(f"Raw row {tick}: {name} outside limits", tick=tick, device=device)
        return targets

    @schema.raw_input()
    def label_targets(self, rows) -> np.ndarray:
        """训练标签遵循采集时的限位，不能替换成导出机器的当前配置。"""
        arm = self.parameter("arm", "joint_limit_lower"), self.parameter("arm", "joint_limit_upper")
        hand = self.parameter("hand", "qpos_min_rad"), self.parameter("hand", "qpos_max_rad")
        robot_model.validate_joint_limits("arm", arm)
        robot_model.validate_joint_limits("hand", hand)
        return self.checked_targets(rows, arm, hand)

    @cached_property
    def camera_fps(self) -> int:
        fps = self.parameter("camera", "fps")
        require_raw(type(fps) is int and fps > 0, "camera.fps must be a positive integer")
        return fps

    @cached_property
    @schema.raw_input()
    def source_metadata(self) -> dict:
        collection = self.meta["collection_source"]
        require_raw(collection in schema.CONTROL_SOURCES, "invalid collection_source")

        result = json.loads((self.path / "episode.json").read_text(encoding="utf-8"))
        require_raw(result["episode_id"] == self.episode_id, "episode.json mismatch")
        failures = result["submission_failures"]
        require_raw(isinstance(result["error_stages"], list) and isinstance(failures, list), "invalid report")
        for event in failures:
            require_raw(type(event["tick"]) is int, "invalid submission failure tick")

        return {
            "collection_source": collection,
            "termination_reason": result["termination_reason"],
            "termination_details": result["termination_details"],
            "error_stages": result["error_stages"],
            "overcurrent_count": result["overcurrent_count"],
            "failure_tick": min((max(0, event["tick"]) for event in failures), default=None),
        }

    def stream(self, name: str) -> np.ndarray:
        if name in self._streams:
            return self._streams[name]

        with schema.raw_input():
            require_raw(name in self.recorded_streams, f"missing recorded {name} stream")
            dataset = self._hand_datasets.get(name)
            if dataset is None:
                dataset = _records(self.datasets, name, self.stream_dtypes[name])
            if name == "cloud":
                # 点云按需读取，不随帧表缓存。
                dataset = dataset.fields([key for key in dataset.dtype.names if key != "object_pointcloud"])

            rows = dataset[:]
            schema.validate_timing(name, rows, self.ticks)
            if name in robot_model.JOINT_NAMES:
                schema.validate_joint_feedback(name, rows, self.ticks, self.meta)
                if name == "hand" and self.calibration:
                    # 清零前的关节历史可用于插值，触觉缓存只在本轮偏置生效后连续。
                    start = rows["timestamp_ns"].searchsorted(self.calibration.valid_from_ns)
                    schema.validate_tactile_feedback(rows[start:], self.calibration.bias_sdk)
            elif name == "camera":
                rgbd.validate_camera_clocks(rows)
            elif name == "cloud":
                schema.validate_cloud_source(rows, self.stream("camera"))

        self._streams[name] = rows
        return rows

    def read_range(self, name, start, stop):
        """按冻结序号读取 [start, stop)，文件可能从环形缓冲中间开始。"""
        data = self.stream(name)
        first_seq = int(data["sequence"][0])
        return data[max(0, start - first_seq):stop - first_seq]

    def latest(self, name, rows):
        """按控制拍冻结的序号取样。物体点云只从 HDF5 读取选中的行。"""
        stream = self.stream(name)
        stream_rows = self.ticks[name + "_sequence"][rows] - stream["sequence"][0]
        if name != "cloud":
            return stream[stream_rows]

        # h5py 要求索引递增，反向索引恢复重复帧和行顺序。
        unique, inverse = np.unique(stream_rows, return_inverse=True)
        with schema.raw_input():
            selected = self.datasets[name][unique]
        return selected[inverse.reshape(stream_rows.shape)]

    @cached_property
    @schema.raw_input()
    def rejection(self) -> np.ndarray:
        reasons = command_log.rejection_reasons(
            self.ticks, self.commands, self.actions,
            period_ns=self.period_ns,
        )
        finite = np.isfinite(self.actions["arm_target"]).all(axis=1)
        finite &= np.isfinite(self.actions["hand_target"]).all(axis=1)
        schema.reject_first((reasons == b"") & ~finite, "nonfinite confirmed targets", "control")

        for name in ("arm", "hand"):
            command_log.reject_feedback(
                reasons, self.ticks, self.actions,
                name=name,
                stream=self.stream(name),
                max_age_s=self.parameter(name, "feedback_max_age_s"),
            )
        return reasons

    @cached_property
    def interruption_reason(self) -> str | None:
        source = self.source_metadata
        reason, detail = source["termination_reason"], source["termination_details"]
        if reason not in schema.NORMAL_ENDINGS:
            return (
                f"{reason} ({detail})" if detail and detail != reason
                else str(reason or "unknown termination")
            )
        if source["failure_tick"] is not None:
            return f"submission_failure at tick {source['failure_tick']}"
        if source["error_stages"]:
            return f"episode_error {source['error_stages']}"
        return None

    @cached_property
    def replay_ranges(self) -> list[list[int]]:
        if self.interruption_reason:
            return []
        return self.boundaries.row_ranges(self.rejection == b"")

    @cached_property
    @schema.raw_input()
    def table_plane(self) -> tuple[float, float, float, float]:
        """去桌面只能使用当次采集的标定，不能回退到当前机器上的平面。"""
        plane = self.parameters.get("table_plane_abcd")
        require_raw(plane is not None, "missing recorded table calibration")
        return normalize_table_plane(plane)

    @property
    def camera(self) -> CameraSnapshot:
        return require_value(self._camera, "missing recorded camera", RawDataError)

    @cached_property
    def calibrated_camera(self) -> CameraSnapshot:
        require_raw(self.camera.T_xarm_base_from_color is not None, "point clouds need extrinsics")
        return self.camera

    def hoi_camera_sequences(self, annotations: HOIAnnotations | None) -> np.ndarray:
        """按控制拍还原实时点云或离线标注引用的相机序号。0 表示没有完整场景。"""
        name = "cloud" if annotations is None else "camera"
        stream = self.stream(name)
        stream_rows = self.ticks[name + "_sequence"] - stream["sequence"][0]
        if annotations is None:
            return stream["sequence_id"][stream_rows]

        # 在线跟踪只发布完整场景。对齐时再检查原帧时效和段界。
        complete_seq = np.where(annotations.complete, stream["sequence"], 0)
        np.maximum.accumulate(complete_seq, out=complete_seq)
        return complete_seq[stream_rows]

    @schema.raw_input()
    def read_hoi(self) -> HOIAnnotations:
        path = self.path / "hoi.h5"
        require_raw(path.is_file(), f"missing HOI annotations: {path}")
        return load_hoi(path, self.stream("camera"), self.calibrated_camera)

    @schema.raw_input()
    def iter_camera_frames(self, *, needed: np.ndarray, needs_rgb: bool = True, needs_depth: bool = True):
        """仅迭代选中的 (Raw 相机行号, 帧)，行号与 HOI 标注对应。"""
        timing = self.stream("camera")
        color = self.camera.color
        depth = None
        if needs_depth:
            depth = self.datasets["depth"]
            intrinsics = self.camera.require_depth().intrinsics
            shape = (len(timing), *intrinsics.image_shape)
            require_raw(
                isinstance(depth, h5py.Dataset) and depth.shape == shape and depth.dtype == np.uint16,
                "invalid depth",
            )

        frames = rgbd.decode_frames(
            self.path / "rgb.mp4", timing, color.image_shape,
            depth=depth,
            needed=needed,
            needs_rgb=needs_rgb,
        )
        self.callback(frames.close)
        return frames
