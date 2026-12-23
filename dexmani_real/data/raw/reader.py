"""读取已发布的 Raw，按使用的字段核对数据和来源时间。"""

from __future__ import annotations

import json
import logging
from collections.abc import Iterable
from contextlib import ExitStack
from functools import cached_property
from pathlib import Path

import h5py
import numpy as np

from dexmani_real import SCHEMA_VERSION
from dexmani_real.data.raw import schema
from dexmani_real.data.raw.files import published_raw_path
from dexmani_real.data.raw.hoi_annotations import HOIAnnotations, load_hoi
from dexmani_real.data.raw.schema import RawDataError, rgb_pts, termination_reason
from dexmani_real.devices.hand import feedback
from dexmani_real.geometry import camera as camera_geometry
from dexmani_real.geometry.pose import validate_rigid_transform
from dexmani_real.perception.features import ACTION_SEMANTICS
from dexmani_real.perception.hoi import CLOUD_DTYPE
from dexmani_real.utils.timing import sampling_clock_ns, tick_gap

logger = logging.getLogger(__name__)


def numeric_metadata_scalar(meta, key):
    value = np.asarray(meta[key])
    if value.ndim or value.dtype.kind not in "fiu":
        raise RawDataError(f"Raw metadata {key}: expected numeric scalar")
    return float(value)


def _records(group: h5py.Group, name: str, dtype: np.dtype | None = None) -> h5py.Dataset:
    """控制日志和原生采样流都是一维结构化数组。检查后仍可按列读取。"""
    data = group[name]
    if not isinstance(data, h5py.Dataset) or data.ndim != 1 or not data.dtype.names:
        raise RawDataError(f"{data.name}: expected a one-dimensional record dataset")
    if dtype is not None and data.dtype != dtype:
        raise RawDataError(f"{name}: invalid record layout")
    return data


def _arm_confirmed(ticks, c):
    published = c["arm_published_ns"]
    return (
        (ticks["cutoff_ns"] <= c["attempt_ns"])
        & (c["attempt_ns"] <= published)
        & (published < c["submit_by_ns"])
        & (c["submit_by_ns"] <= c["arm_expires_ns"])
        & (published <= c["arm_taken_ns"])
        & (c["arm_taken_ns"] <= c["servo_started_ns"])
        & (c["servo_started_ns"] < c["arm_expires_ns"])
        & (c["servo_started_ns"] <= c["servo_returned_ns"])
        & c["servo_ok"]
    )


def _hand_confirmed(c):
    """当前 Raw 只允许首写成功，或 CRC 后第二次写入成功。"""
    start, retry = c["sdk_started_ns"].T
    reply, second = c["sdk_reply_ns"].T
    code, retry_code = c["sdk_codes"].T
    confirmed = c["hand_confirmed_ns"]
    first = (c["hand_request_id"] > 0) & (start > 0) & (c["arm_published_ns"] <= start) & (start <= reply)
    once = (code == 0) & (reply <= confirmed) & (retry == 0) & (second == 0) & (retry_code == -1)
    retried = (
        (code == feedback.COMMUNICATION_CRC_ERROR_CODE)
        & (reply <= retry)
        & (retry <= second)
        & (second <= confirmed)
        & (retry_code == 0)
    )
    return first & (once | retried) & (confirmed < c["submit_by_ns"])


class RawReader:
    """打开时选定触觉通道。各原生流在首次使用时按列读取，同轮只读一次。"""

    def __init__(self, episode_path: str | Path, *, tactile: Iterable[str] = ()):
        self.path = published_raw_path(Path(episode_path).expanduser())
        self.rgb_path = self.path / "rgb.mp4"
        self._tactile = feedback.tactile_columns(tactile)
        with schema.raw_input(), ExitStack() as files:
            data = files.enter_context(h5py.File(self.path / "data.h5", "r"))
            self.meta = data["meta"].attrs
            if self.meta.get("schema_version") != SCHEMA_VERSION:
                raise RawDataError(f"{self.path}: 旧版 Raw 仅归档，请重新采集")
            self.termination_reason = termination_reason(self.meta.get("termination_reason"), self.path)
            self.hand_enabled = bool(self.meta["hand_enabled"])
            self.camera_enabled = "camera_color_width" in self.meta
            self.ticks = _records(data, "control/ticks", schema.TICK_DTYPE)[:]
            self.commands = _records(data, "control/commands", schema.COMMAND_DTYPE)[:]
            self.events = _records(data, "control/events", schema.EVENT_DTYPE)[:]
            self.num_ticks = len(self.ticks)
            if not self.num_ticks:
                raise RawDataError("empty control log")
            if (np.diff(self.ticks["control_ns"]) <= 0).any() or (
                self.ticks["cutoff_ns"] < self.ticks["control_ns"]
            ).any():
                raise RawDataError("invalid tick clocks")
            self.parameters = json.loads(self.meta["effective_parameters"])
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
        hz = numeric_metadata_scalar(self.meta, "control_hz")
        sampling_clock_ns(hz)
        return hz

    @cached_property
    @schema.raw_input()
    def task_label(self) -> str:
        name = self.meta["task_label"]
        schema.validate_task_label(name)
        return name

    @schema.raw_input()
    def source_metadata(self) -> dict:
        result = json.loads((self.path / "episode.json").read_text(encoding="utf-8"))
        if (
            not isinstance(result, dict)
            or result["episode_id"] != self.meta["episode_id"]
            or not isinstance(result["error_stages"], list)
            or not isinstance(result["submission_failures"], list)
        ):
            raise RawDataError(f"{self.path}: episode.json disagrees with recording")
        final = termination_reason(result["termination_reason"], self.path)
        if not isinstance(result["episode_id"], str) or not result["episode_id"]:
            raise RawDataError("empty episode identity")
        return {
            "episode_id": result["episode_id"],
            "collection_source": self.meta["collection_source"],
            "termination_reason": self.termination_reason,
            "final_termination_reason": final,
            "termination_details": result.get("termination_details"),
            "hand_hold": result.get("hand_hold"),
            "warning_summary": result.get("warning_summary"),
            "error_stages": result["error_stages"],
            "recording_truncated_reason": self.meta.get("recording_truncated_reason"),
            "has_submission_failure_report": bool(result["submission_failures"]),
            "failure_tick": min((max(0, event["tick"]) for event in result["submission_failures"]), default=None),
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
        for key in self._tactile:
            if key not in dtype.names or dtype[key] != feedback.HAND_STATE_DTYPE[key]:
                raise RawDataError(f"missing or invalid tactile field: {key}")
        return fields + self._tactile

    @schema.raw_input()
    def stream(self, name):
        if name in self._streams:
            return self._streams[name]
        ds = _records(self.datasets, name)
        rows = ds.fields(self._hand_fields(ds.dtype))[:] if name == "hand" else ds[:]
        self._validate_stream(name, rows)
        self._streams[name] = rows
        return rows

    def _validate_stream(self, name, rows):
        clock = "recv_ts_ns" if name == "vr" else "timestamp_ns"
        stamps = rows[clock].astype(np.int64)
        if (
            (not len(rows) and name != "overcurrent")
            or not (np.diff(rows["sequence"]) == 1).all()
            or (np.diff(stamps) < 0).any()
            or (stamps <= 0).any()
            or (stamps > rows["available_ns"]).any()
            or (np.diff(rows["available_ns"]) < 0).any()
        ):
            raise RawDataError(f"invalid {name} sequence or timestamps")
        if name == "overcurrent":
            dtype = feedback.WARNING_DTYPE
            if (
                any(k not in rows.dtype.names or rows.dtype[k] != dtype[k] for k in dtype.names or ())
                or (rows["request_id"] < 0).any()
            ):
                raise RawDataError("invalid overcurrent event")
            return
        indices = self.ticks[name + "_sequence"] - rows["sequence"][0]
        if (
            (np.diff(indices) < 0).any()
            or (indices < 0).any()
            or (indices >= len(rows)).any()
            or (rows["available_ns"][indices] > self.ticks["cutoff_ns"]).any()
        ):
            raise RawDataError(f"{name} samples outside recorded tick cutoff")
        if name in schema.JOINT_NAMES:
            joints = json.loads(self.meta[f"{name}_joint_names"])
            if self.meta["joint_units"] != "rad" or joints != list(schema.JOINT_NAMES[name]):
                raise RawDataError(f"invalid {name} joint order or units")
            # 控制用实测可晚于观测截止。未进入求解的等待拍可以没有实测序号。
            control = self.ticks[f"control_{name}_sequence"]
            outside = (control < self.ticks[f"{name}_sequence"]) | (control > rows["sequence"][-1])
            if (outside & (control != 0)).any():
                raise RawDataError(f"invalid {name} control sample")
        if name == "cloud":
            if any(rows.dtype[key] != CLOUD_DTYPE[key] for key in ("sequence_id", "object_pointcloud")):
                raise RawDataError("invalid object_pointcloud layout")
            camera = self.stream("camera")
            # 录制开始时可能仍缓存更早的点云。仅核验文件中实际存在的源帧。
            source = rows["sequence_id"] - camera["sequence"][0]
            match = (source >= 0) & (source < len(camera))
            frames = camera[source[match]]
            if (
                not np.array_equal(stamps[match], frames["timestamp_ns"])
                or (rows["available_ns"][match] < frames["available_ns"]).any()
            ):
                raise RawDataError("object_pointcloud timestamp disagrees with camera source")
        if name == "camera":
            if not np.array_equal(stamps, np.minimum(rows["rgb_timestamp_ns"], rows["depth_timestamp_ns"])):
                raise RawDataError("camera timestamp must be the earlier RGB-D source")
            for identity, clock in (
                ("color_frame_number", "rgb_timestamp_ns"),
                ("depth_frame_number", "depth_timestamp_ns"),
            ):
                ids, ts = rows[identity], rows[clock].astype(np.int64)
                if (
                    (np.diff(ids) < 0).any()
                    or (np.diff(ts) < 0).any()
                    or (ts > rows["available_ns"]).any()
                    or not np.array_equal(np.diff(ids) == 0, np.diff(ts) == 0)
                ):
                    raise RawDataError(f"inconsistent camera clock {clock}")

    def latest(self, name, rows=slice(None), *, field=None):
        """按控制拍冻结的序号取值。先选列和行，避免按整轮拍数复制点云等大载荷。"""
        stream = self.stream(name)
        indices = self.ticks[name + "_sequence"][rows] - stream["sequence"][0]
        return stream[indices] if field is None else stream[field][indices]

    def arm_feedback_matches(self) -> np.ndarray:
        """跟踪反馈可晚于观测截止。已发布目标还要求实测在发布前可用。"""
        arm = self.stream("arm")
        c = self.commands
        idx = c["arm_feedback_sequence"] - arm["sequence"][0]
        rows = np.flatnonzero((idx >= 0) & (idx < len(arm)))
        samples = idx[rows]
        published = c["arm_published_ns"][rows]
        matched = np.zeros(len(c), dtype=bool)
        matched[rows] = (arm["timestamp_ns"][samples] == c["arm_feedback_ns"][rows]) & (
            (published == 0) | (arm["available_ns"][samples] <= published)
        )
        return matched

    @cached_property
    def actions(self):
        """每拍至多一条位置请求。保持可以在拍间独立下发。"""
        c = self.commands
        requests = c["hand_request_id"]
        if (requests < 0).any() or (np.diff(requests[requests != 0]) <= 0).any():
            raise RawDataError("invalid hand request order")
        ids = c["command_id"][c["kind"] != b"hand_hold"]
        if (
            (ids <= 0).any()
            or (np.diff(ids) <= 0).any()
            or any(self.meta.get(k) != v for k, v in ACTION_SEMANTICS.items())
        ):
            raise RawDataError("invalid command identity or action semantics")
        positions = np.isin(c["kind"], (b"new", b"resend"))
        idx = c["tick"][positions]
        if len(idx) and (idx[0] < 0 or idx[-1] >= self.num_ticks or (np.diff(idx) <= 0).any()):
            raise RawDataError("invalid position command tick")
        rows = np.zeros(self.num_ticks, schema.COMMAND_DTYPE)
        rows[idx] = c[positions]
        return rows

    @cached_property
    def targets(self):
        return np.column_stack((self.actions["arm_target"], self.actions["hand_target"]))

    @cached_property
    def warnings(self):
        """独立原生流没有逐拍冻结序号。缺少采集与零事件分开报告。"""
        if "overcurrent" not in self.datasets:
            return None
        return self.stream("overcurrent")

    @cached_property
    def warning_audit(self) -> tuple[np.ndarray, int | None]:
        """优先使用请求和实测来源。时间窗只提供关联证据，不推断过流原因。"""
        c = self.actions
        hand = self.stream("hand")
        warning = hand["overcurrent"] | hand["overcurrent_joint_mask"].any(axis=1)
        affected = c["overcurrent"] | (c["sdk_codes"] == feedback.OVERCURRENT_WARNING_CODE).any(axis=1)
        for field in ("hand_sequence", "control_hand_sequence"):
            seq = self.ticks[field]
            used = seq > 0
            affected[used] |= warning[seq[used] - hand["sequence"][0]]

        affected &= c["kind"] != b""
        events = self.warnings
        if events is None:
            return affected, None
        # 有请求号时只按来源匹配。保持有独立请求号，不会算到同拍位置命令上。
        ids = events["request_id"]
        anonymous = ids == 0
        direct = ids[~anonymous]
        affected |= np.isin(c["hand_request_id"], direct)
        uncertain = int(np.count_nonzero(~np.isin(direct, self.commands["hand_request_id"])))
        stamps = events["timestamp_ns"][anonymous]
        if len(stamps):
            hits, ambiguous = self._warning_windows(stamps)
            affected |= hits
            uncertain += ambiguous
        return affected, uncertain

    @cached_property
    def _hold_boundaries(self):
        """按实际提交时刻分段。同一控制拍内也可能先保持再发送位置。"""
        holds = self.commands[np.isin(self.commands["kind"], (b"arm_hold", b"hand_hold"))]
        holds.sort(order="attempt_ns")
        times = np.maximum(self.ticks["control_ns"], self.actions["attempt_ns"])
        return holds, holds["attempt_ns"].searchsorted(times, "right")

    def _warning_windows(self, stamps):
        """连续动作按前开后闭关联。断段不跨过空拍或保持，重叠区排除所有相关动作。"""
        c = self.actions
        control = self.ticks["control_ns"]
        valid = (c["hand_confirmed_ns"] > 0) & (c["servo_returned_ns"] > 0)
        end = np.maximum.reduce([self.ticks["cutoff_ns"], c["hand_confirmed_ns"], c["servo_returned_ns"]])
        start = control - 1
        adjacent = valid[1:] & valid[:-1] & ~self.segment_breaks
        start[1:] = np.where(adjacent, np.minimum(start[1:], end[:-1]), start[1:])
        holds, next_hold = self._hold_boundaries
        if len(holds):
            last = np.maximum.reduce([holds["attempt_ns"], holds["hand_confirmed_ns"], holds["servo_returned_ns"]])
            start = np.maximum(start, np.r_[0, np.maximum.accumulate(last)][next_hold])
            end = np.minimum(end, np.r_[holds["attempt_ns"], np.iinfo(np.int64).max][next_hold] - 1)
        lo, hi = stamps.searchsorted((start, end), "right")
        hits = valid & (hi > lo)
        # 同一个事件可能落在两条重叠的回执区间，或完全落在区间之外。
        counts = np.zeros(len(stamps) + 1, dtype=int)
        np.add.at(counts, lo[hits], 1)
        np.add.at(counts, hi[hits], -1)
        return hits, int(np.count_nonzero(counts.cumsum()[:-1] != 1))

    @property
    def overcurrent(self):
        return self.warning_audit[0]

    def _arm_out_of_order(self):
        """臂制动可覆盖旧邮箱，只有后继为位置目标时才要求前驱成功返回。"""
        c = self.commands
        published = np.flatnonzero((c["arm_published_ns"] > 0) & (c["kind"] != b"hand_hold"))
        prev, curr = published[:-1], published[1:]
        returned = c["servo_returned_ns"][prev]
        bad = (c["kind"][curr] != b"arm_hold") & (
            ~c["servo_ok"][prev] | (returned <= 0) | (returned > c["arm_published_ns"][curr])
        )
        ids = c["command_id"][np.r_[prev[bad], curr[bad]]]
        return np.isin(self.actions["command_id"], ids)

    @cached_property
    def rejection(self):
        """每拍只报告一个首要原因。训练和回放共享相同的设备回执判定。"""
        self.stream("arm")
        c = self.actions
        reason = np.full(self.num_ticks, "", dtype="U48")
        if self.hand_enabled:
            reason[~_hand_confirmed(c)] = "hand_unconfirmed"
            # 手部 RPC 同步返回，空拍与制动不会让两次位置提交并行。
            positions = np.flatnonzero(c["attempt_ns"] > 0)
            prev, curr = positions[:-1], positions[1:]
            overlap = c["hand_confirmed_ns"][prev] > c["attempt_ns"][curr]
            reason[prev[overlap]] = reason[curr[overlap]] = "hand_receipt_order"
            reason[self.overcurrent] = "overcurrent"
        else:
            reason[:] = "hand_disabled"
        reason[self._arm_out_of_order()] = "arm_receipt_order"
        reason[~_arm_confirmed(self.ticks, c)] = "arm_unconfirmed"
        incomplete = c["stage"] != b"complete"
        reason[incomplete] = np.where(c["stage"][incomplete] == b"", b"incomplete", c["stage"][incomplete])
        missing = c["kind"] == b""
        skipped = self.ticks["skip_reason"][missing]
        reason[missing] = np.where(skipped == b"", b"no_action", skipped)
        if not np.isfinite(self.targets[reason == ""]).all():
            raise RawDataError("nonfinite confirmed targets")
        return reason

    @cached_property
    def replayable(self):
        return self.rejection == ""

    @cached_property
    def segment_breaks(self):
        owner, generation = self.actions["source"], self.ticks["generation"]
        breaks = (generation[:-1] != generation[1:]) | (owner[:-1] != owner[1:])
        _, hold_count = self._hold_boundaries
        breaks |= np.diff(hold_count) != 0
        breaks |= np.diff(self.ticks["slot"]) != 1
        breaks |= tick_gap(
            np.diff(self.ticks["planned_ns"]), np.diff(self.ticks["control_ns"]), sampling_clock_ns(self.control_hz)
        )
        return breaks

    def selected_ranges(self, keep: np.ndarray) -> list[list[int]]:
        """返回 Raw 左闭右开区间，保持、时钟中断、代次或来源变化就断段。"""
        return schema.row_ranges(keep, breaks=self.segment_breaks)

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
        height = np.asarray(self.meta["camera_color_height"]).item()
        width = np.asarray(self.meta["camera_color_width"]).item()
        if any(type(size) is not int or size <= 0 for size in (height, width)):
            raise RawDataError("Raw camera dimensions must be positive integers")
        return height, width

    @cached_property
    @schema.raw_input()
    def camera_matrix(self) -> np.ndarray:
        return camera_geometry.parse_camera_matrix(self.meta["camera_color_intrinsics"])

    @cached_property
    @schema.raw_input()
    def camera_extrinsic(self) -> np.ndarray:
        key = "camera_T_xarm_base_from_color"
        return validate_rigid_transform(np.asarray(self.meta[key]).reshape(4, 4), label=key)

    def _intrinsics(self, stream: str) -> camera_geometry.CameraIntrinsics:
        key = f"camera_{stream}_"
        meta = self.meta
        if stream == "color":
            height, width = self.image_shape
            matrix = self.camera_matrix
        else:
            width, height = (np.asarray(meta[key + axis]).item() for axis in ("width", "height"))
            matrix = camera_geometry.parse_camera_matrix(meta[key + "intrinsics"])
        (fx, _, cx), (_, fy, cy), _ = matrix.tolist()
        intrinsics = camera_geometry.CameraIntrinsics(
            width, height, fx, fy, cx, cy, meta[key + "distortion_model"], meta[key + "distortion_coeffs"]
        )
        _ = intrinsics.has_distortion
        return intrinsics

    def _depth_calibration(self) -> camera_geometry.DepthCalibration:
        meta = self.meta
        mode = meta["camera_payload_mode"]
        if not isinstance(mode, str) or mode != camera_geometry.NATIVE_RGBD:
            raise RawDataError(
                f"Raw {self.path}: expected {camera_geometry.NATIVE_RGBD}, got {mode!r}; native depth required"
            )
        intr = self._intrinsics("depth")
        transform = np.asarray(meta["camera_T_color_from_depth"]).reshape(4, 4)
        return camera_geometry.DepthCalibration(intr, numeric_metadata_scalar(meta, "depth_scale"), transform)

    @schema.raw_input()
    def read_camera(
        self, *, include_depth: bool = True, include_extrinsics: bool = True
    ) -> camera_geometry.CameraSnapshot:
        meta = self.meta
        color = self._intrinsics("color")
        transform = None
        if include_extrinsics and "camera_T_xarm_base_from_color" in meta:
            transform = self.camera_extrinsic
        depth = self._depth_calibration() if include_depth else None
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
        annotations = None
        if "cloud" not in self.datasets:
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
        expected = (len(self.stream("camera")), *self.image_shape)
        if not isinstance(depth, h5py.Dataset) or depth.shape != expected or depth.dtype != np.uint16:
            raise RawDataError("inconsistent native depth stream")
        return depth

    def iter_camera_frames(self, *, include_depth: bool = True, needed: np.ndarray | None = None):
        """按原生相机序号核对 PTS，未用帧跳过颜色转换和深度解压。"""
        camera = self.stream("camera")
        depth = self.depth_frames if include_depth else None
        frames = self._decode_camera_frames(camera, depth, needed)
        self._files.callback(frames.close)
        return frames

    def _decode_camera_frames(self, camera: np.ndarray, depth, needed):
        import av
        from av.error import EOFError as VideoEOFError
        from av.error import InvalidDataError

        try:
            with av.open(str(self.rgb_path), "r") as video:
                if not video.streams.video:
                    raise RawDataError(f"Raw {self.rgb_path}: missing video stream")
                stream = video.streams.video[0]
                if stream.time_base != schema.RGB_TIME_BASE:
                    raise RawDataError(
                        f"Raw {self.rgb_path}: expected RGB time base {schema.RGB_TIME_BASE}, got {stream.time_base}"
                    )
                stream.thread_type, stream.thread_count = "AUTO", 4
                expected = self.image_shape
                stamps = camera["rgb_timestamp_ns"]
                sequences = camera["sequence"]
                frames = video.decode(stream)
                for index, stamp in enumerate(stamps):
                    if not index or camera["color_frame_number"][index] != camera["color_frame_number"][index - 1]:
                        frame = next(frames, None)
                        if (
                            frame is None
                            or frame.pts != rgb_pts(int(stamp) - int(stamps[0]))
                            or (frame.height, frame.width) != expected
                        ):
                            raise RawDataError(f"{self.rgb_path}: missing or mismatched RGB frame {index}")
                        rgb = None
                    if index + 1 == len(camera) and next(frames, None) is not None:
                        raise RawDataError(f"{self.rgb_path}: extra RGB frames")
                    if needed is not None and not needed[index]:
                        yield None
                    else:
                        if rgb is None:
                            assert frame is not None
                            rgb = frame.to_ndarray(format="rgb24")
                        row = {
                            "sequence_id": int(sequences[index]),
                            "timestamp_ns": int(camera["timestamp_ns"][index]),
                            "rgb": rgb,
                        }
                        if depth is not None:
                            row["depth"] = depth[index]
                        yield row
        except (FileNotFoundError, InvalidDataError, VideoEOFError) as exc:
            raise RawDataError(f"{self.rgb_path}: {exc}") from exc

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
