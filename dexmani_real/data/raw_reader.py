"""读取已发布的 Raw，按使用的字段核对数据和来源时间。"""

from __future__ import annotations

import json
import logging
from collections.abc import Iterable
from contextlib import ExitStack
from pathlib import Path
from typing import TYPE_CHECKING

import h5py
import numpy as np

from dexmani_real.data.hoi_annotations import open_hoi_file
from dexmani_real.data.raw import (
    ACTION_SEMANTICS,
    ACTION_TARGET_FIELDS,
    RGB_TIME_BASE,
    ROBOT_DATASET_SPECS,
    TACTILE_FINGER_ORDER,
    TIMING_ROW_DTYPE,
    VR_DATASET_SPECS,
    RawDataError,
    decode_camera_extrinsic,
    termination_reason,
)
from dexmani_real.geometry.camera import (
    CameraIntrinsics,
    CameraSnapshot,
    parse_camera_matrix,
)
from dexmani_real.robot.model import (
    ARM_DOF,
    HAND_DOF,
    XARM7_JOINT_NAMES,
    XHAND_SDK_JOINT_NAMES,
    XHAND_TACTILE_SCALE_DIVISOR,
)
from dexmani_real.utils.timing import sampling_clock_ns

if TYPE_CHECKING:
    from av.container import InputContainer

logger = logging.getLogger(__name__)


def positive_metadata_scalar(meta, key):
    value = np.asarray(meta[key])
    if value.shape != () or value.dtype.kind not in "fiu" or not np.isfinite(value) or value <= 0:
        raise RawDataError(f"Raw metadata {key}: expected finite positive numeric scalar")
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
    episodes = tuple(
        sorted(
            child
            for child in root.iterdir()
            if child.is_dir() and child.name.startswith("episode_")
        )
    )
    if not episodes:
        raise FileNotFoundError(f"no episode directories found in {root}")
    return episodes


class RawReader:
    def __init__(self, episode_path: str | Path):
        self.path = published_raw_path(Path(episode_path).expanduser())
        self.rgb_path = self.path / "rgb.mp4"
        self._video: InputContainer | None = None
        self.dataset_cache: dict[str, h5py.Dataset] = {}
        self._hoi: tuple[h5py.File, dict[str, np.ndarray]] | None = None
        with ExitStack() as files:
            self.data_file = files.enter_context(h5py.File(self.path / "data.h5", "r"))
            self.meta = self.data_file["meta"].attrs
            termination_reason(self.meta.get("termination_reason"), self.path)
            rows = self.data_file["timing/rows"]
            if not isinstance(rows, h5py.Dataset) or rows.ndim != 1 or rows.dtype != TIMING_ROW_DTYPE:
                raise RawDataError(
                    f"Raw {self.path}: timing/rows must be a one-dimensional dataset of dtype {TIMING_ROW_DTYPE}"
                )
            self.num_frames = len(rows)
            self.dataset_cache["timing/rows"] = rows
            self._files = files.pop_all()

    @property
    def control_hz(self):
        hz = positive_metadata_scalar(self.meta, "control_hz")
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
            indices = np.flatnonzero(bad)
            if len(indices):
                raise RawDataError(f"Raw {self.path}: {detail} at row {int(indices[0]) + offset}")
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
            indices = np.flatnonzero(invalid)
            if len(indices):
                source = "camera sequence or timestamp" if key == "camera_ns" else f"source timestamp: {key}"
                raise RawDataError(f"Raw {self.path}: invalid {source} at row {indices[0]}")
        return rows

    def read_action_targets(self, timing: np.ndarray, *, start: int = 0, stop: int | None = None) -> np.ndarray:
        """按已校验的时间表读取连续行，核对完整提交与全 NaN 目标。"""
        submitted = timing["action_arm_publish_ns"][start:stop] != 0
        targets = np.empty((len(submitted), ARM_DOF + HAND_DOF), dtype=np.float64)
        arm, hand = (self[name] for name in ACTION_TARGET_FIELDS)
        if len(targets):
            rows = np.s_[start:start + len(targets)]
            arm.read_direct(targets, source_sel=rows, dest_sel=np.s_[:, :ARM_DOF])
            hand.read_direct(targets, source_sel=rows, dest_sel=np.s_[:, ARM_DOF:])
        valid = np.where(submitted, np.isfinite(targets).all(axis=1), np.isnan(targets).all(axis=1))
        bad = np.flatnonzero(~valid)
        if bad.size:
            raise RawDataError(f"Raw joint targets disagree with submission timing at row {start + bad[0]}")
        return targets

    @property
    def segment_starts(self) -> np.ndarray:
        dataset = self.data_file["timing/segment_starts"]
        if not isinstance(dataset, h5py.Dataset):
            raise RawDataError(f"Raw {self.path}: timing/segment_starts must be a dataset")
        starts = np.asarray(dataset[()])
        if (starts.ndim != 1 or starts.dtype != np.int64
                or (self.num_frames == 0 and starts.size != 0)
                or (self.num_frames > 0 and (starts.size == 0 or starts[0] != 0))
                or np.any(starts[1:] <= starts[:-1])
                or np.any(starts >= self.num_frames)):
            raise RawDataError(f"Raw {self.path}: invalid timing/segment_starts")
        return starts.astype(np.intp, copy=False)

    def __getitem__(self, name):
        if name == "object_pointcloud":
            annotations, _ = self.read_hoi()
            return annotations[name]
        if name not in self.dataset_cache:
            if name in {"hand_contact", "hand_tactile_force"}:
                self.validate_tactile_metadata()
            elif name in {"arm_qpos", "action_arm_joint_target"}:
                self.validate_joint_metadata("arm", XARM7_JOINT_NAMES)
            elif name in {"hand_qpos", "action_hand_joint_target"}:
                self.validate_joint_metadata("hand", XHAND_SDK_JOINT_NAMES)
            if name in ACTION_TARGET_FIELDS:
                key = "arm_action_semantics" if name == "action_arm_joint_target" else "hand_action_semantics"
                expected_semantics = ACTION_SEMANTICS[key]
                if self.meta.get(key) != expected_semantics:
                    raise RawDataError(f"Raw {key}: expected {expected_semantics}, got {self.meta.get(key)!r}")
            array = self.data_file[name]
            if not isinstance(array, h5py.Dataset):
                raise RawDataError(f"Raw {name}: expected a dataset")
            spec: tuple[tuple[int, ...], np.dtype] | None
            if name == "depth":
                spec = (self.meta["camera_color_height"], self.meta["camera_color_width"]), np.dtype(np.uint16)
            else:
                spec = ROBOT_DATASET_SPECS.get(name, VR_DATASET_SPECS.get(name))
            if spec is not None:
                shape, dtype = spec
                expected = (self.num_frames, *shape)
                if array.shape != expected or array.dtype != dtype:
                    raise RawDataError(
                        f"Raw {name}: expected shape {expected} and dtype {dtype}, "
                        f"got shape {array.shape} and dtype {array.dtype}"
                    )
            self.dataset_cache[name] = array
        return self.dataset_cache[name]

    def read_hoi(
        self, *, expected_template: dict[str, np.ndarray] | None = None,
    ) -> tuple[h5py.File, dict[str, np.ndarray]]:
        """复用已校验的标注，可按名称、分段和点序核对模板。"""
        if self._hoi is None:
            self._hoi = self._files.enter_context(open_hoi_file(
                self.path / "hoi.h5", self["timing/rows"], decode_camera_extrinsic(self.meta),
            ))
        annotations, template = self._hoi
        if expected_template is not None:
            for name, values in template.items():
                if not np.array_equal(values, expected_template[name]):
                    raise RawDataError(f"{self.path / 'hoi.h5'}: HOI template/{name} does not match the expected template")
        return annotations, template

    def read_camera(self, *, include_depth: bool = True, include_extrinsics: bool = True) -> CameraSnapshot:
        meta = self.meta
        model = meta["camera_color_distortion_model"]
        if not isinstance(model, str):
            raise RawDataError("Raw camera_color_distortion_model must be a string")
        coeffs = np.asarray(meta["camera_color_distortion_coeffs"])
        if coeffs.shape != (5,) or coeffs.dtype.kind not in "fiu":
            raise RawDataError("camera_color_distortion_coeffs must contain five numeric values")
        matrix = parse_camera_matrix(meta["camera_color_intrinsics"])
        color = CameraIntrinsics(
            width=np.asarray(meta["camera_color_width"]).item(),
            height=np.asarray(meta["camera_color_height"]).item(),
            fx=float(matrix[0, 0]), fy=float(matrix[1, 1]),
            ppx=float(matrix[0, 2]), ppy=float(matrix[1, 2]),
            distortion_model=model, distortion_coeffs=tuple(coeffs),
        )
        transform = None
        if include_extrinsics and "camera_T_xarm_base_from_color" in meta:
            transform = decode_camera_extrinsic(meta)
        scale = None
        if include_depth:
            mode = meta["camera_payload_mode"]
            if not isinstance(mode, str) or mode != "depth_to_color_aligned_rgbd":
                raise RawDataError(f"Raw camera_payload_mode must be depth_to_color_aligned_rgbd, got {mode!r}")
            scale = positive_metadata_scalar(meta, "depth_scale")
        return CameraSnapshot(meta.get("camera_serial"), color, scale, transform)

    def validate_joint_metadata(self, device, joint_names) -> None:
        if self.meta["joint_units"] != "rad":
            raise RawDataError("Raw joint_units: expected rad")
        name = f"{device}_joint_names"
        encoded = self.meta[name]
        if not isinstance(encoded, str):
            raise RawDataError(f"Raw {name}: expected JSON text")
        names = json.loads(encoded)
        if names != list(joint_names):
            raise RawDataError(f"Raw {name}: incompatible joint order")

    def validate_tactile_metadata(self) -> None:
        if self.meta.get("hand_tactile_finger_order") != TACTILE_FINGER_ORDER:
            raise RawDataError("Raw hand_tactile_finger_order: incompatible tactile semantics")
        divisor = positive_metadata_scalar(self.meta, "hand_tactile_scale_divisor")
        if divisor != XHAND_TACTILE_SCALE_DIVISOR:
            raise RawDataError(
                f"Raw hand_tactile_scale_divisor: expected {XHAND_TACTILE_SCALE_DIVISOR}, "
                f"got {divisor!r}"
            )

    def iter_rgb_frames(self, timing: np.ndarray):
        """按已校验时间表的前缀解码；完整读取时同时核对视频帧数。"""
        import av

        if self._video is None:
            video = self._files.enter_context(av.open(str(self.rgb_path), "r"))
            if not video.streams.video:
                raise RawDataError(f"Raw {self.rgb_path}: missing video stream")
            stream = video.streams.video[0]
            stream.thread_type = "AUTO"
            stream.thread_count = 4
            self._video = video
        self._video.seek(0)
        expected = (self.meta["camera_color_height"], self.meta["camera_color_width"], 3)
        control_ns = timing["control_ns"]
        frames = self._video.decode(video=0)
        for index, stamp in enumerate(control_ns):
            frame = next(frames, None)
            if frame is None:
                raise RawDataError(f"Raw {self.rgb_path}: RGB missing at row {index}")
            elapsed_ns = int(stamp - control_ns[0])
            if frame.time_base != RGB_TIME_BASE or frame.pts != elapsed_ns:
                raise RawDataError(
                    f"Raw {self.rgb_path}: RGB timestamp mismatch at row {index}: "
                    f"expected {elapsed_ns} ns, got PTS {frame.pts} with time base {frame.time_base}"
                )
            image = frame.to_ndarray(format="rgb24")
            if image.shape != expected:
                raise RawDataError(
                    f"Raw {self.path}: RGB grid invalid at row {index}, expected {expected}"
                )
            yield image
            del image, frame
        if len(timing) == self.num_frames and next(frames, None) is not None:
            raise RawDataError(f"Raw {self.rgb_path}: unexpected RGB frame at row {self.num_frames}")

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
