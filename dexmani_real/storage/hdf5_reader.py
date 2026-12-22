"""读取已发布的 Raw，按使用的字段核对数据和来源时间。"""

from __future__ import annotations

import json
import logging
from contextlib import ExitStack
from functools import cached_property
from itertools import pairwise
from pathlib import Path

import h5py
import numpy as np

from dexmani_real.devices.hand.feedback import COMMUNICATION_CRC_ERROR_CODE, OVERCURRENT_WARNING_CODE
from dexmani_real.geometry.camera import (
    NATIVE_RGBD,
    CameraIntrinsics,
    CameraSnapshot,
    DepthCalibration,
    parse_camera_matrix,
)
from dexmani_real.geometry.pose import validate_rigid_transform
from dexmani_real.storage import schema
from dexmani_real.storage.episode_manager import published_raw_path
from dexmani_real.storage.hoi_annotations import HOIAnnotations, load_hoi
from dexmani_real.storage.schema import RawDataError, rgb_pts, tactile_calibration_flags, termination_reason
from dexmani_real.utils.timing import sampling_clock_ns

logger = logging.getLogger(__name__)


def numeric_metadata_scalar(meta, key):
    value = np.asarray(meta[key])
    if value.ndim or value.dtype.kind not in "fiu":
        raise RawDataError(f"Raw metadata {key}: expected numeric scalar")
    return float(value)


class RawReader:
    def __init__(self, episode_path: str | Path):
        self.path = published_raw_path(Path(episode_path).expanduser())
        self.rgb_path = self.path / "rgb.mp4"
        with schema.raw_input(), ExitStack() as files:
            self.data_file = files.enter_context(h5py.File(self.path / "data.h5", "r"))
            self.meta = self.data_file["meta"].attrs
            if "control/ticks" not in self.data_file or self.data_file["control/ticks"].dtype != schema.TICK_DTYPE:
                raise RawDataError(f"{self.path}: 旧版 Raw 仅归档，请重新采集")
            self.termination_reason = termination_reason(self.meta.get("termination_reason"), self.path)
            self.hand_enabled = bool(self.meta["hand_enabled"])
            self.camera_enabled = "camera_color_width" in self.meta
            self.ticks = self.data_file["control/ticks"][:]
            self.commands = self.data_file["control/commands"][:]
            self.events = self.data_file["control/events"][:]
            self.num_ticks = len(self.ticks)
            if not self.num_ticks or self.commands.dtype != schema.COMMAND_DTYPE:
                raise RawDataError("invalid control log")
            if (np.diff(self.ticks["control_ns"]) <= 0).any() or (
                self.ticks["cutoff_ns"] < self.ticks["control_ns"]
            ).any():
                raise RawDataError("invalid tick clocks")
            self.parameters = json.loads(self.meta["effective_parameters"])
            self.streams: dict[str, np.ndarray] = {}
            self._files = files.pop_all()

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
            "error_stages": result["error_stages"],
            "recording_truncated_reason": self.meta.get("recording_truncated_reason"),
            "has_submission_failure_report": bool(result["submission_failures"]),
            "failure_tick": min((max(0, event["tick"]) for event in result["submission_failures"]), default=None),
        }

    @schema.raw_input()
    def stream(self, name, *, tactile=()):
        """默认不读大块触觉载荷。按需选取触觉通道，同轮复用已读列。"""
        rows = self.streams.get(name)
        channels = (
            [f"tactile_{channel}{suffix}" for channel in tactile for suffix in ("", "_timestamp_ns")]
            if name == "hand"
            else []
        )
        if rows is not None and set(channels).issubset(rows.dtype.names):
            return rows
        ds = self.data_file["streams"][name]
        if name == "hand":
            fields = (
                rows.dtype.names
                if rows is not None
                else [key for key in ds.dtype.names if not key.startswith("tactile_")]
            )
            rows = ds.fields(list(dict.fromkeys([*fields, *channels])))[:]
        else:
            rows = ds[:]
        self._validate_stream(name, rows)
        self.streams[name] = rows
        return rows

    def _validate_stream(self, name, rows):
        clock = "recv_ts_ns" if name == "vr" else "timestamp_ns"
        stamps = rows[clock].astype(np.int64)
        if (
            not len(rows)
            or not (np.diff(rows["sequence"]) == 1).all()
            or (np.diff(stamps) < 0).any()
            or (stamps <= 0).any()
            or (stamps > rows["available_ns"]).any()
            or (np.diff(rows["available_ns"]) < 0).any()
        ):
            raise RawDataError(f"invalid {name} sequence or timestamps")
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

    def latest(self, name, *, tactile=()):
        rows = self.stream(name, tactile=tactile)
        return rows[self.ticks[name + "_sequence"] - rows["sequence"][0]]

    @cached_property
    def actions(self):
        """每拍至多一条位置请求。保持可以在拍间独立下发。"""
        c = self.commands[self.commands["kind"] != b"hand_hold"]
        if (np.diff(c["command_id"]) <= 0).any() or any(
            self.meta.get(k) != v for k, v in schema.ACTION_SEMANTICS.items()
        ):
            raise RawDataError("invalid command identity or action semantics")
        positions = c[np.isin(c["kind"], (b"new", b"resend"))]
        idx = positions["tick"]
        if len(idx) and (idx[0] < 0 or idx[-1] >= self.num_ticks or (np.diff(idx) <= 0).any()):
            raise RawDataError("invalid position command tick")
        rows = np.zeros(self.num_ticks, schema.COMMAND_DTYPE)
        rows[idx] = positions
        return rows

    @cached_property
    def targets(self):
        return np.column_stack((self.actions["arm_target"], self.actions["hand_target"]))

    @cached_property
    def overcurrent(self):
        """上一拍结束后到本次确认时的过流，连同本拍实际使用的反馈一并排除。"""
        c = self.actions
        hand = self.stream("hand")
        idx = self.ticks["hand_sequence"] - hand["sequence"][0]
        warning = hand["overcurrent"] | hand["overcurrent_joint_mask"].any(axis=1)
        events = self.events
        stamps = np.sort(np.r_[hand["available_ns"][warning], events["timestamp_ns"][events["name"] == b"overcurrent"]])
        cutoff = self.ticks["cutoff_ns"]
        end = np.maximum(cutoff, c["hand_confirmed_ns"])
        start = np.r_[int(self.ticks["control_ns"][0]) - 1, end[:-1]]
        during = stamps.searchsorted(end, "right") > stamps.searchsorted(start, "right")
        return warning[idx] | during | c["overcurrent"] | (c["sdk_codes"] == OVERCURRENT_WARNING_CODE).any(axis=1)

    @cached_property
    def rejection(self):
        """每拍只报告一个首要原因。训练和回放共享相同的设备回执判定。"""
        self.stream("arm")
        c = self.actions
        published = c["arm_published_ns"]
        arm_ok = (
            (self.ticks["cutoff_ns"] <= c["attempt_ns"])
            & (c["attempt_ns"] <= published)
            & (published < c["submit_by_ns"])
            & (published <= c["arm_taken_ns"])
            & (c["arm_taken_ns"] <= c["servo_started_ns"])
            & (c["servo_started_ns"] < c["arm_expires_ns"])
            & (c["servo_started_ns"] <= c["servo_returned_ns"])
            & c["servo_ok"]
        )
        reason = np.full(self.num_ticks, "", dtype="U48")
        if self.hand_enabled:
            starts, replies, codes = c["sdk_started_ns"], c["sdk_reply_ns"], c["sdk_codes"]
            # 写入从第 0 槽连续排列，只允许 CRC 重试，最后一次必须成功。
            previous = np.column_stack((published, replies[:, :-1]))
            used = starts > 0
            last = np.column_stack((~used[:, 1:], np.ones(self.num_ticks, bool)))
            valid = (previous <= starts) & (starts <= replies) & (replies <= c["hand_confirmed_ns"][:, None])
            valid &= codes == np.where(last, 0, COMMUNICATION_CRC_ERROR_CODE)
            unused = (starts == 0) & (replies == 0) & (codes == -1)
            ok = used[:, 0] & (valid | unused).all(axis=1) & (c["hand_confirmed_ns"] < c["submit_by_ns"])
            reason[~ok] = "hand_unconfirmed"
            reason[self.overcurrent] = "overcurrent"
        else:
            reason[:] = "hand_disabled"
        reason[~arm_ok] = "arm_unconfirmed"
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
    def replay_ranges(self):
        return schema.selected_ranges(self.segments, self.replayable)

    def training_rejections(self):
        """训练只接纳指定控制者的新目标。调用方继续填入前缀、观测等筛选原因。"""
        owner = {"dagger_intervention": b"expert", "policy_rollout": b"policy", "teleop": b"teleop"}[
            self.meta["collection_source"]
        ]
        reasons = self.rejection.copy()
        reasons[self.replayable & (self.actions["kind"] == b"resend")] = "resend"
        reasons[(reasons == "") & (self.actions["source"] != owner)] = "other_owner"
        return reasons

    @cached_property
    def segments(self):
        owner = self.actions["source"]
        breaks = (np.diff(self.ticks["generation"]) != 0) | (owner[1:] != owner[:-1])
        return tuple(pairwise([0, *(1 + np.flatnonzero(breaks)).tolist(), self.num_ticks]))

    @cached_property
    def camera_timing(self):
        camera = self.stream("camera")
        timing = np.empty(len(camera), [("camera_sequence", "i8"), ("camera_ns", "i8"), ("observation_ns", "i8")])
        timing["camera_sequence"] = camera["sequence"]
        timing["camera_ns"] = camera["timestamp_ns"]
        timing["observation_ns"] = camera["available_ns"]
        return timing

    @cached_property
    def camera_segment_starts(self):
        rows = np.unique(self.ticks["camera_floor"]) - self.camera_timing["camera_sequence"][0]
        return np.r_[0, rows[(rows > 0) & (rows < len(self.camera_timing))]]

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
        return parse_camera_matrix(self.meta["camera_color_intrinsics"])

    @cached_property
    @schema.raw_input()
    def camera_extrinsic(self) -> np.ndarray:
        key = "camera_T_xarm_base_from_color"
        return validate_rigid_transform(np.asarray(self.meta[key]).reshape(4, 4), label=key)

    @cached_property
    @schema.raw_input()
    def depth_calibration(self) -> DepthCalibration:
        meta = self.meta
        mode = meta["camera_payload_mode"]
        if not isinstance(mode, str) or mode != NATIVE_RGBD:
            raise RawDataError(f"Raw {self.path}: expected {NATIVE_RGBD}, got {mode!r}; native depth required")
        (fx, _, cx), (_, fy, cy), _ = parse_camera_matrix(meta["camera_depth_intrinsics"]).tolist()
        intr = CameraIntrinsics(
            np.asarray(meta["camera_depth_width"]).item(),
            np.asarray(meta["camera_depth_height"]).item(),
            fx,
            fy,
            cx,
            cy,
            meta["camera_depth_distortion_model"],
            meta["camera_depth_distortion_coeffs"],
        )
        _ = intr.has_distortion
        transform = np.asarray(meta["camera_T_color_from_depth"]).reshape(4, 4)
        return DepthCalibration(intr, numeric_metadata_scalar(meta, "depth_scale"), transform)

    @schema.raw_input()
    def read_camera(self, *, include_depth: bool = True, include_extrinsics: bool = True) -> CameraSnapshot:
        meta = self.meta
        model = meta["camera_color_distortion_model"]
        (fx, _, cx), (_, fy, cy), _ = self.camera_matrix.tolist()
        height, width = self.image_shape
        color = CameraIntrinsics(width, height, fx, fy, cx, cy, model, meta["camera_color_distortion_coeffs"])
        transform = None
        if include_extrinsics and "camera_T_xarm_base_from_color" in meta:
            transform = self.camera_extrinsic
        depth = self.depth_calibration if include_depth else None
        return CameraSnapshot(meta["camera_serial"], color, depth, transform)

    @cached_property
    def calibrated_camera(self) -> CameraSnapshot:
        """场景点云和 HOI 共用带外参的 RGB-D 标定。"""
        camera = self.read_camera()
        if camera.T_xarm_base_from_color is None:
            raise RawDataError(f"Raw {self.path}: point clouds require camera extrinsics")
        return camera

    @cached_property
    def tracking(self):
        """默认优先使用本轮实时点云。没有实时流时再加载离线标注。"""
        if "cloud" in self.data_file["streams"]:
            return self.latest("cloud"), None
        return None, self.read_hoi() if (self.path / "hoi.h5").is_file() else None

    def read_hoi(self, *, expected_template: dict[str, np.ndarray] | None = None) -> HOIAnnotations:
        path = self.path / "hoi.h5"
        if not path.is_file():
            raise RawDataError(f"missing HOI annotations: {path}")
        annotations = load_hoi(path, self.camera_timing, self.camera_segment_starts, self.calibrated_camera)
        if expected_template is not None:
            for name, values in annotations.template.items():
                if not np.array_equal(values, expected_template[name]):
                    raise RawDataError(f"{path}: HOI template/{name} does not match the expected template")
        return annotations

    def read_tactile_calibration(self) -> dict[str, bool | None]:
        try:
            calibration = self.parameters["tactile_calibration"]
            flags = tactile_calibration_flags(calibration)
        except (KeyError, TypeError, ValueError) as exc:
            raise RawDataError("missing or invalid effective_parameters.tactile_calibration") from exc
        bias = flags["bias_applied"]
        if type(flags["calibrated"]) is not bool or (bias is not None and type(bias) is not bool):
            raise RawDataError("invalid tactile calibration flags")
        return flags

    def iter_camera_frames(self, *, include_depth: bool = True, needed: np.ndarray | None = None):
        """按原生相机序号核对 PTS，未用帧跳过颜色转换和深度解压。"""
        timing = self.camera_timing
        depth = self.data_file["streams/depth"] if include_depth else None
        if depth is not None and (
            len(depth) != len(timing) or depth.shape[1:] != self.image_shape or depth.dtype != np.uint16
        ):
            raise RawDataError("inconsistent native depth stream")
        frames = self._decode_camera_frames(timing, depth, needed)
        self._files.callback(frames.close)
        return frames

    def _decode_camera_frames(self, timing: np.ndarray, depth, needed):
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
                camera = self.stream("camera")
                stamps = camera["rgb_timestamp_ns"]
                sequences = timing["camera_sequence"]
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
                    if index + 1 == len(timing) and next(frames, None) is not None:
                        raise RawDataError(f"{self.rgb_path}: extra RGB frames")
                    if needed is not None and not needed[index]:
                        yield None
                    else:
                        if rgb is None:
                            assert frame is not None
                            rgb = frame.to_ndarray(format="rgb24")
                        row = {
                            "sequence_id": int(sequences[index]),
                            "timestamp_ns": int(timing["camera_ns"][index]),
                            "rgb": rgb,
                        }
                        if depth is not None:
                            row["depth"] = depth[index]
                        yield row
        except (FileNotFoundError, InvalidDataError, VideoEOFError) as exc:
            raise RawDataError(f"{self.rgb_path}: {exc}") from exc

    def close(self):
        self.streams.clear()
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
