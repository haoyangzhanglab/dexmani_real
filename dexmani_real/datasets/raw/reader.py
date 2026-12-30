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

        with schema.raw_input(), ExitStack() as cleanup:
            data = cleanup.enter_context(h5py.File(self.path / "data.h5", "r"))
            self.meta = data["meta"].attrs
            self.recorded_streams = json.loads(self.meta["recorded_streams"])
            self.tactile_channels = json.loads(self.meta["tactile_channels"])
            for names in (self.recorded_streams, self.tactile_channels):
                require_raw(
                    isinstance(names, list) and all(isinstance(s, str) for s in names),
                    "invalid recording manifest",
                )

            hand_enabled = self.meta["hand_enabled"]
            require_raw(isinstance(hand_enabled, (bool, np.bool_)), "hand_enabled must be a boolean")
            self.hand_enabled = bool(hand_enabled)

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
                all(self.meta.get(k) == v for k, v in ACTION_SEMANTICS.items()),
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
            names = set(self.recorded_streams)
            require_raw("arm" in names and ("hand" in names) == self.hand_enabled, "invalid robot streams")

            self._camera = CAMERA_SNAPSHOT.validate_json(self.meta["camera_snapshot"])
            require_raw(
                ("camera" in names)
                == ("camera" in self.datasets)
                == ("depth" in self.datasets)
                == (self._camera is not None),
                "camera snapshot and recorded RGB-D streams disagree",
            )
            if self._camera is not None:
                self._camera.require_depth()

            recorded_channels = tuple(self.tactile_channels)
            require_raw(
                not recorded_channels or (self.hand_enabled and recorded_channels == feedback.TACTILE_CHANNELS),
                "invalid tactile channels",
            )
            self.stream_dtypes = schema.stream_dtypes(recorded_channels)

            # 打开时确认手部反馈和过流记录的布局，实际读取时复用已校验的数据集。
            self._hand_datasets = {}
            if self.hand_enabled:
                require_raw("overcurrent" in names, "missing overcurrent stream")
                for name in ("hand", "overcurrent"):
                    self._hand_datasets[name] = _records(self.datasets, name, self.stream_dtypes[name])
                require_raw(isinstance(self.parameters["hand_device_info"], dict), "invalid hand_device_info")
                require_raw(self.meta["hand_current_unit"] == "mA", "hand current unit")

            # 查看器选择全部已录制通道，导出和回放只校验所需列。
            requested_channels = set(recorded_channels if tactile is None else tactile)
            require_raw(
                requested_channels.issubset(recorded_channels),
                "requested tactile channel was not recorded",
            )
            if len(requested_channels) < len(recorded_channels):
                columns = sample_dtype(feedback.hand_state_dtype(requested_channels)).names
                self._hand_datasets["hand"] = self._hand_datasets["hand"].fields(columns)

            self.calibration = None
            if requested_channels:
                require_raw(self.meta["hand_tactile_unit"] == "sdk_count", "tactile unit")
                require_raw(
                    self.meta["hand_tactile_finger_order"] == schema.TACTILE_FINGER_ORDER,
                    "finger order",
                )
                self.calibration = TactileCalibration.from_metadata(
                    self.parameters["tactile_calibration"], requested_channels,
                    contact_limits=self.parameter("hand", "tactile_contact_limits"),
                    residual_limits=self.parameter("hand", "tactile_residual_limits"),
                )

            self._streams: dict[str, np.ndarray] = {}
            self.callback(cleanup.pop_all().close)

    def parameter(self, section: str, key: str):
        values = self.parameters.get(section)
        require_raw(isinstance(values, dict) and key in values, f"missing effective_parameters.{section}.{key}")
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
        require_raw(self.hand_enabled, "action labels require XHand")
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

        fields = (
            "episode_id", "termination_reason", "error_stages",
            "overcurrent_count", "hand_hold", "termination_details",
        )
        source = {key: result[key] for key in fields}
        source.update(
            raw_ticks=self.num_ticks,
            collection_source=collection,
            recorded_streams=self.recorded_streams,
            tactile_channels=self.tactile_channels,
            failure_tick=min((max(0, failure["tick"]) for failure in failures), default=None),
        )
        return source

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
            hand_enabled=self.hand_enabled,
            period_ns=self.period_ns,
        )

        finite = np.isfinite(self.actions["arm_target"]).all(axis=1)
        if self.hand_enabled:
            finite &= np.isfinite(self.actions["hand_target"]).all(axis=1)
        schema.reject_first((reasons == b"") & ~finite, "nonfinite confirmed targets", "control")
        for name in ("arm", "hand") if self.hand_enabled else ("arm",):
            command_log.reject_feedback(
                reasons, self.ticks, self.actions,
                name, self.stream(name), self.parameter(name, "feedback_max_age_s"),
            )
        return reasons

    def policy_latencies_ns(self) -> tuple[np.ndarray, int]:
        """返回匹配窗口的首次确认延迟和有确认记录的窗口总数。"""
        ticks, actions = self.ticks, self.actions
        confirmed_ticks = np.flatnonzero((actions["source"] == b"policy") & (self.rejection == b""))
        request_slots, first = np.unique(actions["request_slot"][confirmed_ticks], return_index=True)
        submit_ticks = confirmed_ticks[first]

        # slot 在一轮内单调递增，异步窗口首次提交的 action_index 可以非零。
        request_ticks = ticks["slot"].searchsorted(request_slots)
        causal = request_ticks <= submit_ticks
        request_ticks, submit_ticks = request_ticks[causal], submit_ticks[causal]
        matched = (
            (ticks["slot"][request_ticks] == request_slots[causal])
            & (ticks["reference_ns"][request_ticks] > 0)
        )

        # HOLD 发起的预测可在 POLICY 提交，请求和提交须属于同一段观测历史。
        history_starts = self.events["tick"][self.events["name"] == b"policy_history_start"]
        history = history_starts.searchsorted(request_ticks, "right")
        matched &= (history > 0) & (history == history_starts.searchsorted(submit_ticks, "right"))

        matched_ticks = submit_ticks[matched]
        ack_ns = np.maximum(
            actions["servo_returned_ns"][matched_ticks], actions["hand_confirmed_ns"][matched_ticks],
        )
        return ack_ns - ticks["cutoff_ns"][request_ticks[matched]], len(request_slots)

    @cached_property
    def replay_issue(self) -> str | None:
        if issue := schema.interruption_reason(self.source_metadata):
            return issue
        return None if self.hand_enabled else "replay requires recorded XHand targets"

    @cached_property
    def replay_ranges(self) -> list[list[int]]:
        """回放额外排除匹配到过流告警的动作。"""
        if self.replay_issue:
            return []
        valid = self.rejection == b""
        affected = command_log.overcurrent_mask(
            self.ticks,
            self.actions,
            self.stream("hand"),
            self.stream("overcurrent"),
            self.boundaries,
        )
        return self.boundaries.row_ranges(valid & ~affected)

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
            shape = (len(timing), intrinsics.height, intrinsics.width)
            require_raw(
                isinstance(depth, h5py.Dataset) and depth.shape == shape and depth.dtype == np.uint16,
                "invalid depth",
            )

        frames = rgbd.decode_frames(
            self.path / "rgb.mp4", timing, (color.height, color.width),
            depth, needed, needs_rgb=needs_rgb,
        )
        self.callback(frames.close)
        return frames
