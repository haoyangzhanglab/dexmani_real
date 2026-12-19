"""读取已发布的 Raw，按使用的字段核对数据和来源时间。"""

from __future__ import annotations

import json
import logging
from collections.abc import Iterable
from contextlib import ExitStack
from dataclasses import dataclass
from functools import cached_property
from itertools import pairwise
from pathlib import Path

import h5py
import numpy as np

from dexmani_real.devices.hand.feedback import (
    COMMUNICATION_CRC_ERROR_CODE,
    OVERCURRENT_WARNING_CODE,
    TACTILE_SCALE_DIVISOR,
)
from dexmani_real.geometry.camera import CameraIntrinsics, CameraSnapshot, parse_camera_matrix
from dexmani_real.geometry.pose import validate_rigid_transform
from dexmani_real.storage import schema
from dexmani_real.storage.episode_manager import published_raw_path, submission_failure_path
from dexmani_real.storage.hoi_annotations import HOIAnnotations, load_hoi
from dexmani_real.storage.schema import RawDataError, rgb_pts, tactile_calibration_flags, termination_reason
from dexmani_real.utils.timing import sampling_clock_ns

logger = logging.getLogger(__name__)
ROW_SPECS = schema.BASE_DATASET_SPECS | schema.VR_DATASET_SPECS


@dataclass(frozen=True)
class ActionEvents:
    rows: np.ndarray
    arm_taken_ns: np.ndarray  # 正值为取走时间，0 为确定未取走，-1 为无记录。

    @cached_property
    def overcurrent(self) -> np.ndarray:
        codes = self.rows["sdk_codes"]
        return (
            self.rows["overcurrent"]
            | self.rows["overcurrent_joint_mask"].any(axis=1)
            | (codes == OVERCURRENT_WARNING_CODE).any(axis=1)
        )

    def counts(self) -> dict[str, int]:
        kinds = self.rows["kind"]
        return {
            **{k: int((kinds == k.encode()).sum()) for k in ("new", "resend", "wait")},
            "overcurrent": int(self.overcurrent.sum()),
            "sdk_retried": int((self.rows["sdk_codes"][:, 1] != -1).sum()),
            "arm_not_taken": int((self.arm_taken_ns == 0).sum()),
            "arm_take_unknown": int(((kinds != b"wait") & (self.arm_taken_ns < 0)).sum()),
        }


def numeric_metadata_scalar(meta, key):
    value = np.asarray(meta[key])
    if value.ndim or value.dtype.kind not in "fiu":
        raise RawDataError(f"Raw metadata {key}: expected numeric scalar")
    return float(value)


def _session_results(path: Path) -> dict[str, dict]:
    """仅采用能够唯一对应到已发布 Raw 目录的轮次结果。"""
    entries: dict[str, dict] = {}
    try:
        for episode in json.loads(path.read_text(encoding="utf-8"))["episodes"]:
            raw = episode.get("raw")
            if raw and raw["status"] == "published":
                name = raw["path"]
                entries[name] = {} if name in entries else episode
    except FileNotFoundError:
        return {}
    except (KeyError, AttributeError, TypeError, ValueError) as exc:
        logger.warning("无法核实 %s 中的轮次结果，%s", path, exc)
        return {}
    return entries


class RawReader:
    def __init__(self, episode_path: str | Path):
        self.path = published_raw_path(Path(episode_path).expanduser())
        self.rgb_path = self.path / "rgb.mp4"
        with schema.raw_input(), ExitStack() as files:
            self.data_file = files.enter_context(h5py.File(self.path / "data.h5", "r"))
            self.meta = self.data_file["meta"].attrs
            self.termination_reason = termination_reason(self.meta.get("termination_reason"), self.path)
            rows = self.data_file["timing/rows"]
            if not isinstance(rows, h5py.Dataset) or rows.ndim != 1 or rows.dtype != schema.TIMING_ROW_DTYPE:
                raise RawDataError(f"Raw {self.path}: timing/rows 格式不符，需使用包含臂发布和手回包时间的当前格式")
            self.num_frames = len(rows)
            if not self.num_frames:
                raise RawDataError("episode contains no rows")
            self.dataset_cache: dict[str, h5py.Dataset] = {"timing/rows": rows}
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

    def source_metadata(self, sessions: dict[Path, dict] | None = None) -> dict:
        """导出时按会话共享同一份结束记录，单独查看和回放读取当前文件。"""
        source = self.meta.get("collection_source")
        truncated = self.meta.get("recording_truncated_reason")
        if not isinstance(source, str) or not source:
            raise RawDataError("Raw collection_source must be a nonempty string")
        if truncated is not None and not isinstance(truncated, str):
            raise RawDataError("Raw recording_truncated_reason must be a string")
        lengths = [end - start for start, end in self.segments]
        result, raw = {}, {}
        if source != "teleop":
            path = self.path.parent / "session_result.json"
            if sessions is None:
                sessions = {}
            if path not in sessions:
                sessions[path] = _session_results(path)
            result = sessions[path].get(self.path.name, {})
            raw = result.get("raw", {})
            if result and (raw.get("row_count") != self.num_frames or raw.get("segment_lengths") != lengths):
                logger.warning("%s 的轮次结果与 Raw 行数或分段不符", self.path)
                result, raw = {}, {}
        final = self.termination_reason if source == "teleop" else result.get("termination_reason")
        errors = result.get("errors", [])
        if not isinstance(errors, list) or any(not isinstance(item, dict) for item in errors):
            raise RawDataError(f"{self.path}: malformed rollout errors")
        return {
            "collection_source": source,
            "termination_reason": self.termination_reason,
            "final_termination_reason": final if isinstance(final, str) else None,
            "termination_details": result.get("termination_details"),
            "error_stages": [item.get("stage") for item in errors],
            "recording_truncated_reason": truncated or raw.get("recording_truncated_reason"),
            "segment_lengths": lengths,
            "has_submission_failure_report": bool(
                result.get("submission_failures") or raw.get("submission_failure_path")
            )
            or submission_failure_path(self.path).is_file(),
        }

    def read_action_events(self, timing: np.ndarray) -> ActionEvents:
        """动作类型以写入事件为准，回执必须与同一行的提交时钟一致。"""
        events = self["action_events"][: len(timing)]
        published = timing["action_arm_publish_ns"]
        submitted = published > 0
        kinds, codes = events["kind"], events["sdk_codes"]
        counts = np.count_nonzero(codes != -1, axis=1)
        last = codes[np.arange(len(events)), counts - 1]
        valid = np.where(
            submitted,
            np.isin(kinds, (b"new", b"resend")) & np.isin(last, (0, OVERCURRENT_WARNING_CODE)),
            (kinds == b"wait") & (counts == 0),
        )
        # 成功回执之前只允许连续的 CRC 重试。
        retries = np.arange(codes.shape[1]) < counts[:, None] - 1
        valid &= (~retries | (codes == COMMUNICATION_CRC_ERROR_CODE)).all(axis=1)
        if not valid.all():
            raise RawDataError(f"Raw action_events disagree with submission at row {valid.argmin()}")

        taken = np.full(len(timing), -1, dtype=np.int64)
        path = self.path / "arm_goal_takes.json"
        if path.is_file():
            with schema.raw_input():
                takes = json.loads(path.read_text(encoding="utf-8"))
            if not isinstance(takes, dict):
                raise RawDataError(f"invalid goal take records in {path}")
            indices = np.flatnonzero(submitted)
            for index, i in enumerate(indices):
                key = str(published[i])
                if key in takes:
                    stamp = takes[key]
                    # 邮箱只有一个槽。下一目标发布后，旧目标已无法取走。
                    latest = int(published[indices[index + 1]]) if index + 1 < len(indices) else 2**63 - 1
                    if type(stamp) is not int or (stamp != 0 and not int(published[i]) <= stamp <= latest):
                        raise RawDataError(f"invalid arm take time at row {i}")
                    taken[i] = stamp
        return ActionEvents(events, taken)

    def read_timing(self, stop: int | None = None, *, source_clocks: Iterable[str] = ()) -> np.ndarray:
        """正式 Raw 始终校验联合提交回执，包括未选择动作字段的导出。"""
        rows = self["timing/rows"][:stop]
        path = self.data_file.filename
        control, observation = rows["control_ns"], rows["observation_ns"]
        arm, hand = rows["action_arm_publish_ns"], rows["action_hand_sdk_reply_ns"]
        for bad, detail, offset in (
            ((control < 0) | (observation < control), "invalid_control_or_observation_clock", 0),
            (control[1:] <= control[:-1], "control_clock_not_increasing", 1),
            (observation[1:] <= observation[:-1], "observation_clock_not_increasing", 1),
            ((arm == 0) != (hand == 0), "incomplete_action_timing", 0),
            ((arm != 0) & (arm < observation), "action_before_observation", 0),
            (hand < arm, "hand_reply_before_arm_publication", 0),
            (control[1:] < np.maximum(observation[:-1], hand[:-1]), "overlapping_control_rows", 1),
        ):
            if bad.any():
                raise RawDataError(f"{path}: {detail} at row {bad.argmax() + offset}")
        for key in source_clocks:
            if key == "camera_ns":
                self._check_rgbd(rows)
                continue
            stamps = rows[key]
            invalid = (stamps <= 0) | (stamps > observation)
            if key.startswith("tactile_"):
                # 触觉缺指记为 0，下一次有效采样仍不得回退。
                invalid |= stamps < np.maximum.accumulate(stamps)
                invalid &= stamps != 0
            else:
                invalid[1:] |= stamps[1:] < stamps[:-1]
            if invalid.any():
                raise RawDataError(f"{path}: invalid source timestamp: {key} at row {invalid.argmax()}")
        return rows

    def _check_rgbd(self, rows: np.ndarray) -> None:
        sequence = rows["camera_sequence"]
        clocks = self.rgbd_timing[: len(rows)]
        rgb, depth = clocks["rgb_ns"], clocks["depth_ns"]
        # 两路单调且匹配较早者，组合时钟也必然单调。
        bad = (sequence <= 0) | (rows["camera_ns"] <= 0)
        bad |= (np.minimum(rgb, depth) != rows["camera_ns"]) | (np.maximum(rgb, depth) > rows["observation_ns"])
        bad[1:] |= (sequence[1:] < sequence[:-1]) | (rgb[1:] < rgb[:-1]) | (depth[1:] < depth[:-1])
        bad[1:] |= (sequence[1:] == sequence[:-1]) & (clocks[1:] != clocks[:-1])
        if bad.any():
            raise RawDataError(f"{self.path}: inconsistent timing/rgbd at row {bad.argmax()}")

    @cached_property
    def rgbd_timing(self) -> np.ndarray:
        """相机校验和 RGB-D 选行共用首次接收时刻。"""
        return self["timing/rgbd"][:]

    def read_actions(
        self, timing: np.ndarray, *, start: int = 0, stop: int | None = None
    ) -> tuple[np.ndarray, np.ndarray]:
        """按已核对的时间表返回关节目标和逐行提交掩码。未提交的行保留全 NaN。"""
        submitted = timing["action_arm_publish_ns"][start:stop] != 0
        rows = slice(start, start + len(submitted))
        targets = np.concatenate([self[name][rows] for name in schema.ACTION_TARGET_FIELDS], axis=1)
        valid = np.where(submitted, np.isfinite(targets).all(axis=1), np.isnan(targets).all(axis=1))
        if not valid.all():
            raise RawDataError(f"Raw joint targets disagree with submission timing at row {start + valid.argmin()}")
        return targets, submitted

    @cached_property
    def segment_starts(self) -> np.ndarray:
        starts = self.data_file.get("timing/segment_starts")
        if not (
            isinstance(starts, h5py.Dataset)
            and starts.ndim == 1
            and starts.dtype == np.int64
            and 0 < len(starts) <= self.num_frames
        ):
            raise RawDataError(f"{self.path}: expected nonempty 1-D int64 segment_starts")
        values = starts[:]
        if values[0] != 0 or values[-1] >= self.num_frames or np.any(values[1:] <= values[:-1]):
            raise RawDataError(f"{self.path}: invalid segment_starts")
        return values

    @cached_property
    def segments(self) -> tuple[tuple[int, int], ...]:
        """连续段的左闭右开行区间，供回放、导出和浏览共用。"""
        return tuple(pairwise([*self.segment_starts.tolist(), self.num_frames]))

    def __getitem__(self, name: str) -> h5py.Dataset:
        if name in self.dataset_cache:
            return self.dataset_cache[name]
        array = self.data_file.get(name)
        if array is None:
            raise RawDataError(f"Raw missing dataset: {name}")
        if not isinstance(array, h5py.Dataset):
            raise RawDataError(f"Raw {name}: expected a dataset")
        self._check_column_metadata(name)
        dtype = np.dtype((np.uint16, self.image_shape)) if name == "depth" else ROW_SPECS[name]
        expected = (self.num_frames, *dtype.shape)
        if array.shape != expected or array.dtype != dtype.base:
            raise RawDataError(
                f"Raw {name}: expected shape {expected} and dtype {dtype.base}, got {array.shape} and {array.dtype}"
            )
        self.dataset_cache[name] = array
        return array

    @schema.raw_input()
    def _check_column_metadata(self, name: str) -> None:
        # 同一只读文件中，每组列共用的元数据只在首次读取时检查。
        cached = self.dataset_cache.keys()
        tactile = schema.TACTILE_DATASETS.values()
        if name in tactile and cached.isdisjoint(tactile):
            if self.meta["hand_tactile_finger_order"] != schema.TACTILE_FINGER_ORDER:
                raise RawDataError("Raw hand_tactile_finger_order: unexpected finger order")
            if numeric_metadata_scalar(self.meta, "hand_tactile_scale_divisor") != TACTILE_SCALE_DIVISOR:
                raise RawDataError(f"Raw hand_tactile_scale_divisor: expected {TACTILE_SCALE_DIVISOR}")
        elif name in schema.JOINT_DEVICE:
            device = schema.JOINT_DEVICE[name]
            if cached.isdisjoint(schema.JOINT_DEVICE) and self.meta["joint_units"] != "rad":
                raise RawDataError("Raw joint_units: expected rad")
            if cached.isdisjoint(schema.JOINT_COLUMNS[device]):
                key = f"{device}_joint_names"
                encoded = self.meta[key]
                if not isinstance(encoded, str) or json.loads(encoded) != list(schema.JOINT_NAMES[device]):
                    raise RawDataError(f"Raw {key}: incompatible joint order")
            if name in schema.ACTION_TARGET_FIELDS:
                key = f"{device}_action_semantics"
                actual = self.meta.get(key)
                if actual != schema.ACTION_SEMANTICS[key]:
                    raise RawDataError(f"Raw {key}: expected {schema.ACTION_SEMANTICS[key]}, got {actual!r}")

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

    @schema.raw_input()
    def read_camera(self, *, include_depth: bool = True, include_extrinsics: bool = True) -> CameraSnapshot:
        meta = self.meta
        model = meta["camera_color_distortion_model"]
        if not isinstance(model, str):
            raise RawDataError("Raw camera_color_distortion_model must be a string")
        (fx, _, cx), (_, fy, cy), _ = self.camera_matrix.tolist()
        height, width = self.image_shape
        color = CameraIntrinsics(width, height, fx, fy, cx, cy, model, meta["camera_color_distortion_coeffs"])
        transform = None
        if include_extrinsics and "camera_T_xarm_base_from_color" in meta:
            transform = self.camera_extrinsic
        scale = None
        if include_depth:
            mode = meta["camera_payload_mode"]
            if not isinstance(mode, str) or mode != "depth_to_color_aligned_rgbd":
                raise RawDataError(f"Raw camera_payload_mode must be depth_to_color_aligned_rgbd, got {mode!r}")
            scale = numeric_metadata_scalar(meta, "depth_scale")
        return CameraSnapshot(meta["camera_serial"], color, scale, transform)

    @cached_property
    def calibrated_camera(self) -> CameraSnapshot:
        """场景点云和 HOI 共用带外参的 RGB-D 标定。"""
        camera = self.read_camera()
        if camera.T_xarm_base_from_color is None:
            raise RawDataError(f"Raw {self.path}: point clouds require camera extrinsics")
        return camera

    def read_hoi(self, timing: np.ndarray, *, expected_template: dict[str, np.ndarray] | None = None) -> HOIAnnotations:
        """由调用方传入已核对相机时钟的完整 Raw 时间表。"""
        path = self.path / "hoi.h5"
        if not path.is_file():
            raise RawDataError(f"missing HOI annotations: {path}")
        annotations = load_hoi(path, timing, self.segment_starts, self.calibrated_camera)
        if expected_template is not None:
            for name, values in annotations.template.items():
                if not np.array_equal(values, expected_template[name]):
                    raise RawDataError(f"{path}: HOI template/{name} does not match the expected template")
        return annotations

    def read_tactile_calibration(self) -> dict[str, bool | None]:
        try:
            calibration = json.loads(self.meta["effective_parameters"])["tactile_calibration"]
            flags = tactile_calibration_flags(calibration)
        except (KeyError, TypeError, ValueError) as exc:
            raise RawDataError("missing or invalid effective_parameters.tactile_calibration") from exc
        bias = flags["bias_applied"]
        if type(flags["calibrated"]) is not bool or (bias is not None and type(bias) is not bool):
            raise RawDataError("invalid tactile calibration flags")
        return flags

    def iter_camera_frames(self, timing: np.ndarray, *, include_depth: bool = True, needed: np.ndarray | None = None):
        """所有帧都核对 PTS。重复或未用的来源返回 None，跳过颜色转换和深度解压。"""
        depth = self["depth"] if include_depth else None
        frames = self._decode_camera_frames(timing, depth, needed)
        self._files.callback(frames.close)
        return frames

    def _decode_camera_frames(self, timing: np.ndarray, depth, needed):
        import av
        from av.error import EOFError as VideoEOFError
        from av.error import InvalidDataError
        from av.video.reformatter import VideoReformatter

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
                control_ns = timing["control_ns"]
                sequences = timing["camera_sequence"]
                frames = video.decode(stream)
                reformatter = VideoReformatter()
                for index, stamp in enumerate(control_ns):
                    frame = next(frames, None)
                    if frame is None:
                        raise RawDataError(f"Raw {self.rgb_path}: RGB missing at row {index}")
                    expected_pts = rgb_pts(int(stamp - control_ns[0]))
                    if frame.pts != expected_pts:
                        raise RawDataError(
                            f"Raw {self.rgb_path}: RGB timestamp mismatch at row {index}: "
                            f"expected PTS {expected_pts}, got {frame.pts} with time base {frame.time_base}"
                        )
                    if (frame.height, frame.width) != expected:
                        raise RawDataError(f"Raw {self.path}: RGB grid invalid at row {index}, expected {expected}")
                    # 消费方可按块只取约定行数。交付末行前核对帧数，前缀读取不触碰后续帧。
                    if index + 1 == self.num_frames and next(frames, None) is not None:
                        raise RawDataError(f"Raw {self.rgb_path}: unexpected RGB frame at row {self.num_frames}")
                    # 重复编码的像素可能略有差别。特征、跟踪和显示统一使用该来源的首帧。
                    if (needed is not None and not needed[index]) or (
                        index and sequences[index] == sequences[index - 1]
                    ):
                        yield None
                    else:
                        row = {
                            "sequence_id": int(sequences[index]),
                            "timestamp_ns": int(timing["camera_ns"][index]),
                            "rgb": reformatter.reformat(frame, format="rgb24").to_ndarray(),
                        }
                        if depth is not None:
                            row["depth"] = depth[index]
                        yield row
                    del frame
        except (FileNotFoundError, InvalidDataError, VideoEOFError) as exc:
            raise RawDataError(f"{self.rgb_path}: {exc}") from exc

    def close(self):
        self.dataset_cache.clear()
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
