import json
from collections.abc import Iterable
from contextlib import ExitStack
from functools import cached_property
from pathlib import Path
from typing import get_args

import h5py
import numpy as np

from dexmani_real import SCHEMA_VERSION
from dexmani_real.actions import ACTION_SEMANTICS
from dexmani_real.datasets.raw import actions, rgbd, schema
from dexmani_real.datasets.raw.hoi_annotations import HOIAnnotations, load_hoi
from dexmani_real.datasets.raw.recorder import published_raw_path
from dexmani_real.datasets.raw.schema import RawDataError, require_raw, termination_reason
from dexmani_real.geometry import camera as camera_geometry
from dexmani_real.geometry.calibration import normalize_table_plane
from dexmani_real.observations.snapshot import TICK_DTYPE
from dexmani_real.robots.xhand import feedback
from dexmani_real.utils import reject_if, require, sampling_period_ns


def _records(group: h5py.Group, name: str, dtype: np.dtype | None = None) -> h5py.Dataset:
    data = group[name]
    if not isinstance(data, h5py.Dataset) or data.ndim != 1 or not data.dtype.names:
        raise RawDataError(f"{data.name}: expected a one-dimensional record dataset")
    require_raw(dtype is None or data.dtype == dtype, f"{name}: invalid record layout")
    return data


class RawEpisodeReader(ExitStack):
    def __init__(self, episode_path: str | Path, *, tactile: Iterable[str] = ()):
        super().__init__()
        self.path = published_raw_path(Path(episode_path).expanduser())
        self.rgb_path = self.path / "rgb.mp4"
        channels = tuple(tactile)
        require(set(channels) <= set(feedback.TACTILE_CHANNELS), f"unknown tactile channels: {channels}")
        self._tactile = feedback.tactile_columns(channels)
        with schema.raw_input(), ExitStack() as cleanup:
            cleanup.callback(self.close)
            data = self.enter_context(h5py.File(self.path / "data.h5", "r"))
            self.meta = data["meta"].attrs
            if self.meta.get("schema_version") != SCHEMA_VERSION:
                raise RawDataError(f"{self.path}: expected Raw v{SCHEMA_VERSION}")
            self.termination_reason = termination_reason(self.meta.get("termination_reason"), self.path)
            hand_enabled = self.meta["hand_enabled"]
            require_raw(isinstance(hand_enabled, (bool, np.bool_)), "hand_enabled must be a boolean")
            self.hand_enabled, self.camera_enabled = bool(hand_enabled), "camera_color_width" in self.meta
            self.ticks = _records(data, "control/ticks", TICK_DTYPE)[:]
            self.commands = _records(data, "control/commands", schema.COMMAND_DTYPE)[:]
            self.events = _records(data, "control/events", schema.EVENT_DTYPE)
            self.num_ticks = len(self.ticks)
            require_raw(self.num_ticks, "empty control log")
            control, cutoff = self.ticks["control_ns"], self.ticks["cutoff_ns"]
            require_raw(control[0] > 0 and (np.diff(control) > 0).all(), "invalid control clock")
            require_raw((control <= cutoff).all() and (cutoff[:-1] <= control[1:]).all(), "invalid tick cutoff")
            self.task_label, self.episode_id = self.meta["task_label"], self.meta["episode_id"]
            schema.validate_task_label(self.task_label)
            require_raw(isinstance(self.episode_id, str) and self.episode_id, "invalid episode_id")
            self.control_hz = schema.numeric_metadata_scalar(self.meta, "control_hz")
            self.period_ns = sampling_period_ns(self.control_hz)
            self.parameters = schema.json_metadata(self.meta, "effective_parameters")
            self.datasets = data["streams"]
            if not isinstance(self.datasets, h5py.Group) or not isinstance(self.parameters, dict):
                raise RawDataError("invalid streams or effective_parameters")
            self._streams: dict[str, np.ndarray] = {}
            cleanup.pop_all()

    def parameter(self, section: str, key: str):
        values = self.parameters.get(section)
        require_raw(isinstance(values, dict) and key in values, f"missing effective_parameters.{section}.{key}")
        return values[key]

    @cached_property
    @schema.raw_input()
    def arm_feedback_hz(self) -> float:
        hz = self.parameter("arm", "feedback_hz")
        sampling_period_ns(hz, name="arm.feedback_hz")
        return hz

    @cached_property
    @schema.raw_input()
    def camera_fps(self) -> int:
        fps = self.parameter("camera_config", "fps")
        sampling_period_ns(fps, name="camera_config.fps")
        require_raw(int(fps) == fps, "camera_config.fps must be an integer")
        return int(fps)

    @schema.raw_input()
    def source_metadata(self) -> dict:
        collection = self.meta["collection_source"]
        require_raw(collection in get_args(schema.CollectionSource), "invalid collection_source")
        result = json.loads((self.path / "episode.json").read_text(encoding="utf-8"))
        require_raw(isinstance(result, dict) and result["episode_id"] == self.episode_id, "episode.json mismatch")
        failures = result["submission_failures"]
        require_raw(isinstance(result["error_stages"], list) and isinstance(failures, list), "invalid report")
        for event in failures:
            require_raw(isinstance(event, dict) and type(event.get("tick")) is int, "invalid submission failure tick")
        keys = ("episode_id", "error_stages", "termination_details", "hand_hold")
        source = {k: result.get(k) for k in keys}
        source.update(
            raw_ticks=self.num_ticks, collection_source=collection, termination_reason=self.termination_reason
        )
        source["final_termination_reason"] = termination_reason(result["termination_reason"], self.path)
        source["recording_truncated_reason"] = self.meta.get("recording_truncated_reason")
        source["has_submission_failure_report"] = bool(failures)
        source["failure_tick"] = min((max(0, event["tick"]) for event in failures), default=None)
        return source

    @schema.raw_input()
    def stream(self, name: str) -> np.ndarray:
        if name in self._streams:
            return self._streams[name]
        ds = _records(self.datasets, name)
        columns = schema.stream_columns(name, ds.dtype, self._tactile)
        if name == "hand" and self._tactile:
            require_raw(self.meta["hand_tactile_scale_divisor"] == feedback.TACTILE_SCALE_DIVISOR, "tactile scale")
            require_raw(self.meta["hand_tactile_finger_order"] == schema.TACTILE_FINGER_ORDER, "finger order")
        rows = ds.fields(columns)[:]
        schema.validate_timing(name, rows, self.ticks)
        if name in schema.JOINT_NAMES:
            schema.validate_joint_feedback(name, rows, self.ticks, self.meta)
        elif name == "camera":
            rgbd.validate_camera_clocks(rows)
        elif name == "cloud":
            schema.validate_cloud_source(rows, self.stream("camera"))
        self._streams[name] = rows
        return rows

    def latest(self, name, rows=slice(None), *, field=None):
        """按控制拍冻结的序号取值。保留重复帧及调用方指定的行顺序。"""
        stream = self.stream(name)
        indices = self.ticks[name + "_sequence"][rows] - stream["sequence"][0]
        if name == "cloud" and field in (None, "object_pointcloud"):
            clouds = schema.read_cloud_rows(self.datasets[name], indices)
            return clouds if field is None else clouds[field]
        return stream[indices] if field is None else stream[field][indices]

    @cached_property
    def actions(self) -> np.ndarray:
        if any(self.meta.get(k) != v for k, v in ACTION_SEMANTICS.items()):
            raise RawDataError("invalid action semantics")
        return actions.actions_by_tick(self.commands, self.num_ticks)

    @cached_property
    def targets(self):
        return np.column_stack((self.actions["arm_target"], self.actions["hand_target"]))

    @cached_property
    def _hold_boundaries(self):
        return actions.hold_boundaries(self.ticks, self.commands, self.actions)

    @cached_property
    def rejection(self) -> np.ndarray:
        self.stream("arm")
        overcurrent = None
        if self.hand_enabled:
            hand, events = self.stream("hand"), self.stream("overcurrent")
            overcurrent = actions.overcurrent_mask(
                self.ticks, self.actions, hand, events, self.segment_breaks, self._hold_boundaries
            )
        reasons = actions.rejection_reasons(self.ticks, self.commands, self.actions, overcurrent=overcurrent)
        require_raw(np.isfinite(self.targets[reasons == ""]).all(), "nonfinite confirmed targets")
        return reasons

    @cached_property
    def replayable(self):
        return self.rejection == ""

    @cached_property
    def segment_breaks(self) -> np.ndarray:
        _, hold_count = self._hold_boundaries
        return actions.segment_breaks(self.ticks, self.actions, hold_count, self.period_ns)

    def selected_ranges(self, keep: np.ndarray) -> list[list[int]]:
        return actions.row_ranges(keep, breaks=self.segment_breaks)

    @cached_property
    def replay_ranges(self):
        return self.selected_ranges(self.replayable)

    @cached_property
    def camera_segment_starts(self):
        camera = self.stream("camera")
        rows = np.unique(self.ticks["camera_floor"]) - camera["sequence"][0]
        return np.r_[0, rows[(rows > 0) & (rows < len(camera))]]

    @cached_property
    @schema.raw_input()
    def table_plane(self) -> tuple[float, float, float, float]:
        """去桌面只能使用当次采集的标定，不能回退到当前机器上的平面。"""
        plane = self.parameters.get("table_plane_abcd")
        require_raw(plane is not None, "missing recorded table calibration")
        return normalize_table_plane(plane)

    @schema.raw_input()
    def read_camera(self, *, include_depth=True, include_extrinsics=True):
        meta = self.meta
        color = rgbd.intrinsics(meta, "color")
        transform = (
            rgbd.color_extrinsic(meta) if include_extrinsics and "camera_T_xarm_base_from_color" in meta else None
        )
        depth = rgbd.depth_calibration(meta) if include_depth else None
        return camera_geometry.CameraSnapshot(meta["camera_serial"], color, depth, transform)

    @cached_property
    def calibrated_camera(self) -> camera_geometry.CameraSnapshot:
        camera = self.read_camera()
        reject_if(camera.T_xarm_base_from_color is None, "point clouds need extrinsics", RawDataError)
        return camera

    def hoi_camera_sequences(self, annotations: HOIAnnotations | None) -> np.ndarray:
        """按控制拍还原实时点云或离线标注引用的相机序号。0 表示没有完整场景。"""
        if annotations is None:
            return self.latest("cloud", field="sequence_id")
        first = int(self.stream("camera")["sequence"][0])
        latest = self.ticks["camera_sequence"] - first
        return np.where(annotations.complete[latest], first + annotations.source_rows[latest], 0)

    def read_hoi(self, *, expected_template: dict[str, np.ndarray] | None = None) -> HOIAnnotations:
        path = self.path / "hoi.h5"
        require_raw(path.is_file(), f"missing HOI annotations: {path}")
        annotations = load_hoi(path, self.stream("camera"), self.camera_segment_starts, self.calibrated_camera)
        if expected_template is not None:
            for name, values in annotations.template.items():
                require_raw(np.array_equal(values, expected_template[name]), f"HOI template mismatch: {name}")
        return annotations

    @schema.raw_input()
    def read_tactile_calibration(self):
        require_raw(isinstance(self.parameters.get("tactile_calibration"), dict), "invalid tactile_calibration")
        flags = feedback.tactile_calibration_flags(self.parameters)
        bias = flags["bias_applied"]
        require_raw(type(flags["calibrated"]) is bool and (bias is None or type(bias) is bool), "invalid tactile flags")
        return flags

    @cached_property
    @schema.raw_input()
    def depth_frames(self) -> h5py.Dataset:
        depth = self.datasets["depth"]
        expected = (len(self.stream("camera")), *rgbd.image_shape(self.meta, "depth"))
        if not isinstance(depth, h5py.Dataset) or depth.shape != expected or depth.dtype != np.uint16:
            raise RawDataError("inconsistent native depth stream")
        return depth

    def iter_camera_frames(self, *, include_depth: bool = True, needed: np.ndarray | None = None):
        camera = self.stream("camera")
        depth = self.depth_frames if include_depth else None
        shape = rgbd.image_shape(self.meta, "color")
        frames = rgbd.decode_frames(self.rgb_path, camera, color_shape=shape, depth=depth, needed=needed)
        self.callback(frames.close)
        return frames
