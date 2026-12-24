"""读取已发布的 Raw，按使用的字段核对数据和来源时间。"""

from __future__ import annotations

import json
import logging
from collections.abc import Iterable
from contextlib import ExitStack
from functools import cached_property
from pathlib import Path
from typing import get_args

import h5py
import numpy as np

from dexmani_real import SCHEMA_VERSION
from dexmani_real.actions import ACTION_SEMANTICS
from dexmani_real.datasets.raw import actions, rgbd, samples, schema
from dexmani_real.datasets.raw.files import published_raw_path
from dexmani_real.datasets.raw.hoi_annotations import HOIAnnotations, load_hoi
from dexmani_real.datasets.raw.schema import RawDataError, termination_reason
from dexmani_real.geometry import camera as camera_geometry
from dexmani_real.geometry.calibration import normalize_table_plane
from dexmani_real.observations.snapshot import TICK_DTYPE
from dexmani_real.robots.xhand import feedback
from dexmani_real.utils.timing import sampling_period_ns

logger = logging.getLogger(__name__)


def _records(group: h5py.Group, name: str, dtype: np.dtype | None = None) -> h5py.Dataset:
    """控制日志和原生采样流都是一维结构化数组。检查后仍可按列读取。"""
    data = group[name]
    if not isinstance(data, h5py.Dataset) or data.ndim != 1 or not data.dtype.names:
        raise RawDataError(f"{data.name}: expected a one-dimensional record dataset")
    if dtype is not None and data.dtype != dtype:
        raise RawDataError(f"{name}: invalid record layout")
    return data


class RawEpisodeReader:
    """打开时选定触觉通道。各原生流在首次使用时按列读取，同轮只读一次。"""

    def __init__(self, episode_path: str | Path, *, tactile: Iterable[str] = ()):
        self.path = published_raw_path(Path(episode_path).expanduser())
        self.rgb_path = self.path / "rgb.mp4"
        channels = tuple(tactile)
        if not set(channels) <= set(feedback.TACTILE_CHANNELS):
            raise ValueError(f"unknown tactile channels: {channels}")
        self._tactile = feedback.tactile_columns(channels)
        with schema.raw_input(), ExitStack() as files:
            data = files.enter_context(h5py.File(self.path / "data.h5", "r"))
            self.meta = data["meta"].attrs
            if self.meta.get("schema_version") != SCHEMA_VERSION:
                raise RawDataError(f"{self.path}: 旧版 Raw 仅归档，请重新采集")
            self.termination_reason = termination_reason(self.meta.get("termination_reason"), self.path)
            hand_enabled = self.meta["hand_enabled"]
            if not isinstance(hand_enabled, (bool, np.bool_)):
                raise RawDataError("hand_enabled must be a boolean")
            self.hand_enabled = bool(hand_enabled)
            self.camera_enabled = "camera_color_width" in self.meta
            self.ticks = _records(data, "control/ticks", TICK_DTYPE)[:]
            self.commands = _records(data, "control/commands", schema.COMMAND_DTYPE)[:]
            self.events = _records(data, "control/events", schema.EVENT_DTYPE)
            self.num_ticks = len(self.ticks)
            if not self.num_ticks:
                raise RawDataError("empty control log")
            control_ns = self.ticks["control_ns"]
            cutoff_ns = self.ticks["cutoff_ns"]
            if (
                control_ns[0] <= 0
                or (control_ns[1:] <= control_ns[:-1]).any()
                or (cutoff_ns < control_ns).any()
                or (cutoff_ns[:-1] > control_ns[1:]).any()
            ):
                raise RawDataError("invalid tick clocks")
            self.parameters = schema.json_metadata(self.meta, "effective_parameters")
            self.datasets = data["streams"]
            if not isinstance(self.datasets, h5py.Group) or not isinstance(self.parameters, dict):
                raise RawDataError("invalid streams or effective_parameters")
            self._streams: dict[str, np.ndarray] = {}
            self._files = files.pop_all()

    def parameter(self, section: str, key: str):
        """只要求当前使用的设备或模态具有对应的录制参数。"""
        values = self.parameters.get(section)
        if not isinstance(values, dict) or key not in values:
            raise RawDataError(f"missing effective_parameters.{section}.{key}")
        return values[key]

    @cached_property
    @schema.raw_input()
    def control_hz(self):
        hz = schema.numeric_metadata_scalar(self.meta, "control_hz")
        sampling_period_ns(hz)
        return hz

    @cached_property
    @schema.raw_input()
    def arm_feedback_hz(self) -> float:
        """关节插值允许的采样间隙取决于录制频率。"""
        hz = self.parameter("arm", "feedback_hz")
        sampling_period_ns(hz, name="arm.feedback_hz")
        return hz

    @cached_property
    @schema.raw_input()
    def camera_fps(self) -> int:
        """离线标注和导出使用同一份 RGB-D 配对时限。"""
        fps = self.parameter("camera_config", "fps")
        sampling_period_ns(fps, name="camera_config.fps")
        if int(fps) != fps:
            raise RawDataError("camera_config.fps must be an integer")
        return int(fps)

    @cached_property
    @schema.raw_input()
    def task_label(self) -> str:
        name = self.meta["task_label"]
        schema.validate_task_label(name)
        return name

    @cached_property
    def episode_id(self) -> str:
        """目录可能改名或复制。划分训练集前先确认原始录制身份。"""
        uid = self.meta.get("episode_id")
        if not isinstance(uid, str) or not uid:
            raise RawDataError(f"{self.path}: invalid episode_id")
        return uid

    @schema.raw_input()
    def source_metadata(self) -> dict:
        collection = self.meta["collection_source"]
        if not isinstance(collection, str) or collection not in get_args(schema.CollectionSource):
            raise RawDataError(f"{self.path}: invalid collection_source")
        result = json.loads((self.path / "episode.json").read_text(encoding="utf-8"))
        if (
            not isinstance(result, dict)
            or result["episode_id"] != self.episode_id
            or not isinstance(result["error_stages"], list)
            or not isinstance(result["submission_failures"], list)
        ):
            raise RawDataError(f"{self.path}: episode.json disagrees with recording")
        failures = result["submission_failures"]
        if any(not isinstance(event, dict) or type(event.get("tick")) is not int for event in failures):
            raise RawDataError(f"{self.path}: invalid submission failure tick")
        final = termination_reason(result["termination_reason"], self.path)
        return {
            "episode_id": self.episode_id,
            "raw_ticks": self.num_ticks,
            "collection_source": collection,
            "termination_reason": self.termination_reason,
            "final_termination_reason": final,
            "termination_details": result.get("termination_details"),
            "hand_hold": result.get("hand_hold"),
            "warning_summary": result.get("warning_summary"),
            "error_stages": result["error_stages"],
            "recording_truncated_reason": self.meta.get("recording_truncated_reason"),
            "has_submission_failure_report": bool(failures),
            "failure_tick": min((max(0, event["tick"]) for event in failures), default=None),
        }

    def _hand_fields(self, dtype) -> list[str]:
        fields = [key for key in dtype.names if not key.startswith("tactile_")]
        if not self._tactile:
            return fields
        if (
            self.meta.get("hand_tactile_scale_divisor") != feedback.TACTILE_SCALE_DIVISOR
            or self.meta.get("hand_tactile_finger_order") != schema.TACTILE_FINGER_ORDER
        ):
            raise RawDataError("unexpected tactile scale or finger order")
        return fields + self._tactile

    @schema.raw_input()
    def _read_stream(self, name: str, *, sources_only: bool = False) -> tuple[h5py.Dataset, np.ndarray]:
        """点云只读来源列时也必须核对完整布局、采样时钟和来源帧。"""
        ds = _records(self.datasets, name)
        samples.validate_layout(name, ds.dtype, tactile=self._tactile)
        if sources_only:
            rows = ds.fields([key for key in ds.dtype.names if key != "object_pointcloud"])[:]
        elif name == "hand":
            rows = ds.fields(self._hand_fields(ds.dtype))[:]
        else:
            rows = ds[:]
        samples.validate_timing(name, rows, self.ticks)
        if name in schema.JOINT_NAMES:
            samples.validate_joint_feedback(name, rows, self.ticks, self.meta)
        elif name == "camera":
            rgbd.validate_camera_clocks(rows)
        elif name == "cloud":
            samples.validate_cloud_source(rows, self.stream("camera"))
        return ds, rows

    def stream(self, name: str) -> np.ndarray:
        """显式请求原生流时返回全部样本。按控制拍取值可用 latest。"""
        if name not in self._streams:
            _, self._streams[name] = self._read_stream(name)
        return self._streams[name]

    @cached_property
    def _recorded_cloud(self) -> tuple[h5py.Dataset, np.ndarray]:
        """点云批次复用 HDF5 句柄和块缓存。"""
        return self._read_stream("cloud", sources_only=True)

    def latest(self, name, rows=slice(None), *, field=None):
        """按控制拍冻结的序号取值。保留重复帧及调用方指定的行顺序。"""
        if name == "cloud" and name not in self._streams:
            dataset, stream = self._recorded_cloud
        else:
            dataset, stream = None, self.stream(name)
        indices = self.ticks[name + "_sequence"][rows] - stream["sequence"][0]
        if dataset is None or field in stream.dtype.names:
            return stream[indices] if field is None else stream[field][indices]
        # HDF5 每次投影大字段都要做类型转换，按批读取完整记录后再取 NumPy 视图更快。
        clouds = samples.read_cloud_rows(dataset, indices)
        return clouds if field is None else clouds[field]

    @cached_property
    def actions(self) -> np.ndarray:
        """只在使用控制日志时校验动作定义。"""
        if any(self.meta.get(k) != v for k, v in ACTION_SEMANTICS.items()):
            raise RawDataError("invalid action semantics")
        return actions.actions_by_tick(self.commands, self.num_ticks)

    @cached_property
    def targets(self):
        return np.column_stack((self.actions["arm_target"], self.actions["hand_target"]))

    @cached_property
    def warning_audit(self) -> tuple[np.ndarray, int]:
        """异步过流可能发生在两拍之间，不能仅凭关节状态和动作回执推断。"""
        events = self.stream("overcurrent")
        affected = actions.overcurrent_mask(self.ticks, self.actions, self.stream("hand"))
        if not len(events):
            return affected, 0

        # 保持和位置命令可在同一拍。仅无请求号的异步告警才按时间窗口归属。
        ids = events["request_id"]
        anonymous = ids == 0
        direct = ids[~anonymous]
        affected |= np.isin(self.actions["hand_request_id"], direct)
        uncertain = int(np.count_nonzero(~np.isin(direct, self.commands["hand_request_id"])))
        stamps = events["timestamp_ns"][anonymous]
        if len(stamps):
            hits, ambiguous = actions.match_warning_windows(
                stamps, self.ticks, self.actions, self.segment_breaks, self._hold_boundaries
            )
            affected |= hits
            uncertain += ambiguous
        return affected, uncertain

    @cached_property
    def _hold_boundaries(self):
        return actions.hold_boundaries(self.ticks, self.commands, self.actions)

    @cached_property
    def rejection(self) -> np.ndarray:
        """回放与训练共用回执判定，训练还要过滤重发和非监督来源。"""
        self.stream("arm")
        reasons = actions.rejection_reasons(
            self.ticks, self.commands, self.actions, overcurrent=self.warning_audit[0] if self.hand_enabled else None
        )
        if not np.isfinite(self.targets[reasons == ""]).all():
            raise RawDataError("nonfinite confirmed targets")
        return reasons

    @cached_property
    def replayable(self):
        return self.rejection == ""

    @cached_property
    def segment_breaks(self) -> np.ndarray:
        _, hold_count = self._hold_boundaries
        return actions.segment_breaks(self.ticks, self.actions, hold_count, round(1e9 / self.control_hz))

    def selected_ranges(self, keep: np.ndarray) -> list[list[int]]:
        """返回 Raw 左闭右开区间，保持、时钟中断、代次或来源变化就断段。"""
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
    def image_shape(self) -> tuple[int, int]:
        return rgbd.image_shape(self.meta, "color")

    @cached_property
    @schema.raw_input()
    def table_plane(self) -> tuple[float, float, float, float]:
        """去桌面只能使用当次采集的标定，不能回退到当前机器上的平面。"""
        plane = self.parameters.get("table_plane_abcd")
        if plane is None:
            raise RawDataError("missing recorded table calibration")
        return normalize_table_plane(plane)

    @schema.raw_input()
    def read_camera(
        self, *, include_depth: bool = True, include_extrinsics: bool = True
    ) -> camera_geometry.CameraSnapshot:
        meta = self.meta
        color = rgbd.intrinsics(meta, "color")
        transform = (
            rgbd.color_extrinsic(meta) if include_extrinsics and "camera_T_xarm_base_from_color" in meta else None
        )
        depth = rgbd.depth_calibration(meta) if include_depth else None
        return camera_geometry.CameraSnapshot(meta["camera_serial"], color, depth, transform)

    @cached_property
    def calibrated_camera(self) -> camera_geometry.CameraSnapshot:
        """场景点云和 HOI 共用带外参的 RGB-D 标定。"""
        camera = self.read_camera()
        if camera.T_xarm_base_from_color is None:
            raise RawDataError(f"Raw {self.path}: point clouds require camera extrinsics")
        return camera

    def hoi_camera_sequences(self, annotations: HOIAnnotations | None) -> np.ndarray:
        """按控制拍还原实时点云或离线标注引用的相机序号。0 表示没有完整场景。"""
        if annotations is None:
            return self.latest("cloud", field="sequence_id")
        first = int(self.stream("camera")["sequence"][0])
        latest = self.ticks["camera_sequence"] - first
        return np.where(annotations.complete[latest], first + annotations.source_rows[latest], 0)

    @cached_property
    def tracking(self):
        """预览优先使用实时点云，概览与逐帧显示共用同一份来源序号。"""
        if "cloud" in self.datasets:
            return self.hoi_camera_sequences(None), None
        if not (self.path / "hoi.h5").is_file():
            return None, None
        annotations = self.read_hoi()
        return self.hoi_camera_sequences(annotations), annotations

    def read_hoi(self, *, expected_template: dict[str, np.ndarray] | None = None) -> HOIAnnotations:
        path = self.path / "hoi.h5"
        if not path.is_file():
            raise RawDataError(f"missing HOI annotations: {path}")
        annotations = load_hoi(path, self.stream("camera"), self.camera_segment_starts, self.calibrated_camera)
        if expected_template is not None:
            for name, values in annotations.template.items():
                if not np.array_equal(values, expected_template[name]):
                    raise RawDataError(f"{path}: HOI template/{name} does not match the expected template")
        return annotations

    def read_tactile_calibration(self) -> dict[str, bool | None]:
        try:
            flags = feedback.tactile_calibration_flags(self.parameters)
        except (KeyError, TypeError, ValueError) as exc:
            raise RawDataError("missing or invalid effective_parameters.tactile_calibration") from exc
        bias = flags["bias_applied"]
        if type(flags["calibrated"]) is not bool or (bias is not None and type(bias) is not bool):
            raise RawDataError("invalid tactile calibration flags")
        return flags

    @cached_property
    @schema.raw_input()
    def depth_frames(self) -> h5py.Dataset:
        """在选帧前核对完整深度流。只导出深度时无需打开 RGB 视频。"""
        depth = self.datasets["depth"]
        expected = (len(self.stream("camera")), *rgbd.image_shape(self.meta, "depth"))
        if not isinstance(depth, h5py.Dataset) or depth.shape != expected or depth.dtype != np.uint16:
            raise RawDataError("inconsistent native depth stream")
        return depth

    def iter_camera_frames(self, *, include_depth: bool = True, needed: np.ndarray | None = None):
        """按原生相机序号核对 PTS，未用帧跳过颜色转换和深度解压。"""
        camera = self.stream("camera")
        depth = self.depth_frames if include_depth else None
        frames = rgbd.decode_frames(self.rgb_path, camera, color_shape=self.image_shape, depth=depth, needed=needed)
        self._files.callback(frames.close)
        return frames

    def close(self):
        self._streams.clear()
        self._files.close()

    def __enter__(self):
        return self

    def __exit__(self, exc_type, error, traceback):
        try:
            self.close()
        except BaseException:
            if error is None:
                raise
            logger.exception("Raw reader close also failed")
