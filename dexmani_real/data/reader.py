"""读取已发布的 Raw，按使用的字段核对数据和来源时间。"""

from __future__ import annotations

import json
import logging
from collections.abc import Iterable
from contextlib import ExitStack
from functools import cached_property
from itertools import pairwise
from pathlib import Path
from typing import TYPE_CHECKING

import h5py
import numpy as np

from dexmani_real.data import schema
from dexmani_real.data.hoi_annotations import open_hoi_file
from dexmani_real.data.schema import RawDataError, rgb_pts, tactile_calibration_flags, termination_reason
from dexmani_real.geometry.camera import CameraIntrinsics, CameraSnapshot, parse_camera_matrix
from dexmani_real.geometry.pose import validate_rigid_transform
from dexmani_real.robot.xhand.feedback import TACTILE_SCALE_DIVISOR
from dexmani_real.utils.timing import sampling_clock_ns

if TYPE_CHECKING:
    from av.container import InputContainer

logger = logging.getLogger(__name__)
ROW_SPECS = schema.ROBOT_DATASET_SPECS | schema.VR_DATASET_SPECS


def numeric_metadata_scalar(meta, key):
    value = np.asarray(meta[key])
    if value.ndim or value.dtype.kind not in "fiu":
        raise RawDataError(f"Raw metadata {key}: expected numeric scalar")
    return float(value)


def published_raw_path(requested: Path) -> Path:
    resolved = requested.resolve()
    if requested.name.startswith(".tmp_") or resolved.name.startswith(".tmp_"):
        raise RawDataError(f"unpublished Raw: {requested}")
    return resolved


def discover_episode_dirs(input_root: str | Path) -> tuple[Path, ...]:
    """枚举所有 episode 目录，损坏文件由读取边界直接报错。"""
    requested_path = Path(input_root).expanduser()
    if (requested_path / "data.h5").is_file():
        episode = published_raw_path(requested_path)
        return (requested_path.absolute() if requested_path.is_symlink() else episode,)
    root = requested_path.resolve()
    if not root.is_dir():
        raise NotADirectoryError(root)
    episodes = tuple(sorted(p for p in root.iterdir() if p.name.startswith("episode_") and p.is_dir()))
    if not episodes:
        raise FileNotFoundError(f"no episode directories found in {root}")
    return episodes


class RawReader:
    def __init__(self, episode_path: str | Path):
        self.path = published_raw_path(Path(episode_path).expanduser())
        self.rgb_path = self.path / "rgb.mp4"
        self._video: InputContainer | None = None
        with ExitStack() as files:
            self.data_file = files.enter_context(h5py.File(self.path / "data.h5", "r"))
            self.meta = self.data_file["meta"].attrs
            termination_reason(self.meta.get("termination_reason"), self.path)
            rows = self.data_file["timing/rows"]
            if not isinstance(rows, h5py.Dataset) or rows.ndim != 1 or rows.dtype != schema.TIMING_ROW_DTYPE:
                raise RawDataError(f"Raw {self.path}: expected 1-D timing/rows of dtype {schema.TIMING_ROW_DTYPE}")
            self.num_frames = len(rows)
            if not self.num_frames:
                raise RawDataError("episode contains no rows")
            self.dataset_cache: dict[str, h5py.Dataset] = {"timing/rows": rows}
            self._files = files.pop_all()

    @cached_property
    def control_hz(self):
        hz = numeric_metadata_scalar(self.meta, "control_hz")
        sampling_clock_ns(hz)
        return hz

    def read_timing(self, stop: int | None = None, *, source_clocks: Iterable[str] = ()) -> np.ndarray:
        """读取所选时间行，校验指定来源。请求相机时间时同时校验来源序列。"""
        rows = self["timing/rows"][:stop]
        control, observation = rows["control_ns"], rows["observation_ns"]
        arm_publish, hand_reply = rows["action_arm_publish_ns"], rows["action_hand_sdk_reply_ns"]
        for bad, detail, offset in (
            ((arm_publish == 0) != (hand_reply == 0), "incomplete_action_timing", 0),
            ((arm_publish != 0) & (arm_publish < observation), "action_before_observation", 0),
            (hand_reply < arm_publish, "hand_reply_before_arm_publication", 0),
            ((control < 0) | (observation < control), "invalid_control_or_observation_clock", 0),
            (np.diff(control) <= 0, "control_clock_not_increasing", 1),
            (observation[1:] <= observation[:-1], "observation_clock_not_increasing", 1),
        ):
            if bad.any():
                raise RawDataError(f"Raw {self.path}: {detail} at row {bad.argmax() + offset}")
        for key in source_clocks:
            stamps = rows[key]
            invalid = (stamps <= 0) | (stamps > observation)
            invalid[1:] |= stamps[1:] < stamps[:-1]
            if key == "camera_ns":
                sequence = rows["camera_sequence"]
                invalid |= sequence <= 0
                invalid[1:] |= (sequence[1:] < sequence[:-1]) | (
                    (sequence[1:] == sequence[:-1]) & (stamps[1:] != stamps[:-1])
                )
            if invalid.any():
                source = "camera sequence or timestamp" if key == "camera_ns" else f"source timestamp: {key}"
                raise RawDataError(f"Raw {self.path}: invalid {source} at row {invalid.argmax()}")
        return rows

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
        starts = np.asarray(self["timing/segment_starts"][()])
        if (
            starts.ndim != 1
            or starts.dtype != np.int64
            or not starts.size
            or starts[0] != 0
            or np.any(starts[1:] <= starts[:-1])
            or starts[-1] >= self.num_frames
        ):
            raise RawDataError(f"Raw {self.path}: invalid timing/segment_starts")
        return starts

    @cached_property
    def segments(self) -> tuple[tuple[int, int], ...]:
        """连续段的左闭右开行区间，供回放、导出和浏览共用。"""
        return tuple(pairwise([*self.segment_starts.tolist(), self.num_frames]))

    def __getitem__(self, name: str) -> h5py.Dataset:
        if name in self.dataset_cache:
            return self.dataset_cache[name]
        array = self.data_file[name]
        if not isinstance(array, h5py.Dataset):
            raise RawDataError(f"Raw {name}: expected a dataset")
        if name == "timing/segment_starts":
            return array  # 按段而非按行存储，由 segment_starts 核对边界。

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
        shape, dtype = (self.image_shape, np.dtype(np.uint16)) if name == "depth" else ROW_SPECS[name]
        expected = (self.num_frames, *shape)
        if array.shape != expected or array.dtype != dtype:
            raise RawDataError(
                f"Raw {name}: expected shape {expected} and dtype {dtype}, "
                f"got shape {array.shape} and dtype {array.dtype}"
            )
        self.dataset_cache[name] = array
        return array

    @cached_property
    def image_shape(self) -> tuple[int, int]:
        return np.asarray(self.meta["camera_color_height"]).item(), np.asarray(self.meta["camera_color_width"]).item()

    @cached_property
    def camera_matrix(self) -> np.ndarray:
        return parse_camera_matrix(self.meta["camera_color_intrinsics"])

    @cached_property
    def camera_extrinsic(self) -> np.ndarray:
        key = "camera_T_xarm_base_from_color"
        return validate_rigid_transform(np.asarray(self.meta[key]).reshape(4, 4), label=key)

    def read_hoi(
        self, *, timing: np.ndarray | None = None, expected_template: dict[str, np.ndarray] | None = None
    ) -> tuple[h5py.File, dict[str, np.ndarray]]:
        """导出复用本段已校验的时间表。仅浏览标注时只读相机时间列。"""
        camera_timing = (
            timing[list(schema.CAMERA_TIMING_FIELDS)]
            if timing is not None and len(timing) == self.num_frames
            else self["timing/rows"].fields(schema.CAMERA_TIMING_FIELDS)[:]
        )
        annotations, template = self._files.enter_context(
            open_hoi_file(self.path / "hoi.h5", camera_timing, self.camera_extrinsic)
        )
        if expected_template is not None:
            for name, values in template.items():
                if not np.array_equal(values, expected_template[name]):
                    raise RawDataError(
                        f"{self.path / 'hoi.h5'}: HOI template/{name} does not match the expected template"
                    )
        return annotations, template

    def read_camera(self, *, include_depth: bool = True, include_extrinsics: bool = True) -> CameraSnapshot:
        meta = self.meta
        model = meta["camera_color_distortion_model"]
        if not isinstance(model, str):
            raise RawDataError("Raw camera_color_distortion_model must be a string")
        matrix = self.camera_matrix
        height, width = self.image_shape
        color = CameraIntrinsics(
            width=width,
            height=height,
            fx=float(matrix[0, 0]),
            fy=float(matrix[1, 1]),
            ppx=float(matrix[0, 2]),
            ppy=float(matrix[1, 2]),
            distortion_model=model,
            distortion_coeffs=meta["camera_color_distortion_coeffs"],
        )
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

    def iter_rgb_frames(self, timing: np.ndarray, *, skip_repeats: bool = False):
        """逐行核对前缀视频。skip_repeats 时相同相机来源的后续行返回 None，保留行对齐。"""
        import av
        from av.video.reformatter import VideoReformatter

        if self._video is None:
            video = self._files.enter_context(av.open(str(self.rgb_path), "r"))
            if not video.streams.video:
                raise RawDataError(f"Raw {self.rgb_path}: missing video stream")
            stream = video.streams.video[0]
            if stream.time_base != schema.RGB_TIME_BASE:
                raise RawDataError(
                    f"Raw {self.rgb_path}: expected RGB time base {schema.RGB_TIME_BASE}, got {stream.time_base}"
                )
            stream.thread_type = "AUTO"
            stream.thread_count = 4
            self._video = video
        else:
            self._video.seek(0)
        expected = self.image_shape
        control_ns = timing["control_ns"]
        sequences = timing["camera_sequence"] if skip_repeats else None
        frames = self._video.decode(video=0)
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
            if sequences is not None and index and sequences[index] == sequences[index - 1]:
                yield None
            else:
                yield reformatter.reformat(frame, format="rgb24").to_ndarray()
            del frame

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
