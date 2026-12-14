"""将 Raw 观测与绝对动作转换为训练用 Zarr。"""

from __future__ import annotations

import logging
import os
import shutil
import tempfile
from contextlib import contextmanager
from itertools import pairwise
from pathlib import Path

import numpy as np
import zarr
from av.error import EOFError as VideoEOFError
from av.error import InvalidDataError

from dexmani_real.calibration.table_plane import load_table_plane
from dexmani_real.config.perception import HOI_NUM_POINTS
from dexmani_real.config.real import RealConfig
from dexmani_real.data.raw import (
    ACTION_SEMANTICS,
    ACTION_TARGET_FIELDS,
    JOINT_DEVICE,
    TACTILE_DATASETS,
    RawDataError,
    validate_task_label,
)
from dexmani_real.data.raw_reader import RawReader, discover_episode_dirs
from dexmani_real.geometry.camera import (
    camera_features,
    depth_scales_match,
    init_undistort_maps,
    parse_camera_matrix,
    pinhole_depth,
    pinhole_rgb,
    validate_distortion_model,
)
from dexmani_real.geometry.kinematics import eef_poses
from dexmani_real.geometry.pose import EEF_POSE_DIM, encode_eef_pose
from dexmani_real.perception.features import (
    FK_INPUTS,
    JOINT_INPUTS,
    TACTILE_CHANNEL_BY_FIELD,
    RobotFeatures,
)
from dexmani_real.perception.pointcloud import PointCloudProcessor, pointcloud_metadata
from dexmani_real.robot.model import (
    ARM_DOF,
    HAND_DOF,
    HAND_TACTILE_FORCE_SHAPE,
    HAND_TACTILE_SUM_SHAPE,
    XHAND_FINGERTIP_LINK_NAMES,
    XHAND_TACTILE_SCALE_DIVISOR,
)
from dexmani_real.utils.io import publish

CANONICAL_FORMAT = "dexmani.real.canonical"
logger = logging.getLogger(__name__)
PROCESSING_BYTES = 64 * 1024 * 1024
MAX_BATCH_FRAMES = 128
STORAGE_CHUNK_BYTES = 1024 * 1024
STORAGE_CHUNK_MAX_ROWS = 128


# 各导出字段依赖的 Raw 数据列。相机内外参来自元数据。
FIELD_INPUTS = {
    "joint_state": JOINT_INPUTS,
    "action": ACTION_TARGET_FIELDS,
    "action_ee": ACTION_TARGET_FIELDS,
    **FK_INPUTS,
    **{name: (TACTILE_DATASETS[channel],) for name, channel in TACTILE_CHANNEL_BY_FIELD.items()},
    "rgb": ("rgb",),
    "depth": ("depth",),
    "camera_intrinsic": (),
    "camera_extrinsic": (),
    "point_cloud": ("rgb", "depth"),
    "object_pointcloud": ("object_pointcloud",),
}

# 提交时间由 read_timing 单独核对，动作还要求对应设备的观测时钟有效。
SOURCE_CLOCKS = {
    **{column: f"{device}_ns" for column, device in JOINT_DEVICE.items()},
    **{name: f"tactile_{channel}_ns" for channel, name in TACTILE_DATASETS.items()},
    "rgb": "camera_ns",
    "depth": "camera_ns",
    "object_pointcloud": "camera_ns",
}


def resolve_fields(fields, episodes):
    if fields is None:
        if all((episode / "hoi.h5").is_file() for episode in episodes):
            return tuple(FIELD_INPUTS)
        logger.info("Default export: object_pointcloud requires hoi.h5 for every selected episode")
        return tuple(name for name in FIELD_INPUTS if name != "object_pointcloud")
    selected = set(fields)
    if not selected or selected - FIELD_INPUTS.keys():
        raise ValueError(f"fields must be nonempty and selected from {tuple(FIELD_INPUTS)}")
    return tuple(name for name in FIELD_INPUTS if name in selected)


def prepare_camera(reader, fields):
    """先校验 Raw 相机参数，再构造所选图像映射与特征。"""
    snapshot = matrix = None
    images = "rgb" in fields or "depth" in fields
    cloud = "point_cloud" in fields
    with raw_input():
        transform = reader.camera_extrinsic if "camera_extrinsic" in fields else None
        if images or cloud:
            snapshot = reader.read_camera(include_depth="depth" in fields or cloud, include_extrinsics=cloud)
            if cloud and snapshot.T_xarm_base_from_color is None:
                raise RawDataError("point_cloud requires camera extrinsics")
            validate_distortion_model(snapshot.color.distortion_model)
        elif "camera_intrinsic" in fields:
            matrix = parse_camera_matrix(reader.meta["camera_color_intrinsics"])
    if snapshot is not None and "camera_intrinsic" in fields:
        matrix = snapshot.color.matrix()
    return snapshot, camera_features(intrinsic=matrix, base_from_color=transform)


def action_features(reader, timing, starts, geometry: RobotFeatures):
    """一次读取低维动作。只对新提交做 FK，段首必须有提交，因而索引不会跨段。"""
    fields = geometry.fields
    if "action" not in fields and "action_ee" not in fields:
        return {}
    with raw_input():
        targets, submitted = reader.read_actions(timing)
    complete = submitted.all()
    if not complete:
        missing = starts[~submitted[starts]]
        if missing.size:
            raise RawDataError(f"Raw actions require a complete joint target at segment start row {missing[0]}")
        targets = targets[submitted]
    actions = {}
    if "action" in fields:
        actions["action"] = targets.astype(np.float32)
    if "action_ee" in fields:
        poses = eef_poses(targets[:, :ARM_DOF], arm_fk=geometry.arm_fk)
        actions["action_ee"] = np.concatenate(
            (encode_eef_pose(poses), targets[:, ARM_DOF:]), axis=1, dtype=np.float32,
        )
    if not complete:
        # 第 k 次提交生效直到下一次提交，独立于 RGB-D 批大小。
        indices = submitted.cumsum() - 1
        actions = {key: values[indices] for key, values in actions.items()}
    return actions


@contextmanager
def raw_input():
    """仅包围输入读取和输入校验，不包含输出写入或模型计算。"""
    try:
        yield
    except RawDataError:
        raise
    except (KeyError, ValueError, FileNotFoundError, InvalidDataError, VideoEOFError) as exc:
        raise RawDataError(str(exc)) from exc
    except OSError as exc:
        # HDF5 内容损坏；权限、磁盘等系统错误仍由调用方处理。
        if exc.errno is None and any(
            detail in str(exc).lower()
            for detail in (
                "file signature not found",
                "truncated file",
                "bad byte number in an address",
                "inflate() failed",
                "filter returned failure",
                "checksum",
            )
        ):
            raise RawDataError(str(exc)) from exc
        raise


class _ZarrWriter:
    """持有这次导出的数组与来源清单。只有整条 Raw 读取、转换和关闭成功才登记段边界。"""

    def __init__(self, staging: Path, fields, runtime: RealConfig):
        self.staging = staging
        self.fields = fields
        self.pointcloud, self.hand_pointcloud = runtime.pointcloud, runtime.hand_pointcloud
        self.table_plane = None
        if "point_cloud" in fields:
            self.pointcloud.validate()
            if self.pointcloud.remove_table:
                self.table_plane = load_table_plane(runtime.environment.table_plane_path)
        self.geometry = RobotFeatures(fields, self.hand_pointcloud.num_points)
        inputs = {name for field in fields for name in FIELD_INPUTS[field]}
        self.clocks = sorted({SOURCE_CLOCKS[name] for name in inputs})
        self.tactile_fields = tuple(name for name in TACTILE_CHANNEL_BY_FIELD if name in fields)
        # 触觉在 Raw 中已是模型尺度，读取时直接使用导出字段名。
        self.columns = {name: name for name in (*JOINT_INPUTS, "depth") if name in inputs}
        self.columns.update({name: FIELD_INPUTS[name][0] for name in self.tactile_fields})

        self.ends: list[int] = []
        self.origins: list[str] = []
        self.ranges: list[list[int]] = []
        self.calibrations: dict[str, dict] = {}
        self.hoi_template: dict[str, np.ndarray] | None = None

    def append(self, episode: Path):
        offset = self.ends[-1] if self.ends else 0
        with raw_input():
            reader = RawReader(episode)
        with reader:
            with raw_input():
                task = reader.meta["task_label"]
                validate_task_label(task)
                hz = reader.control_hz
                starts = reader.segment_starts
                timing = reader.read_timing(source_clocks=self.clocks)
                sources = {name: reader[source] for name, source in self.columns.items()}
                template = None
                if "object_pointcloud" in self.fields:
                    annotations, template = reader.read_hoi(timing=timing, expected_template=self.hoi_template)
                    valid = annotations["object_valid"][:].all(axis=1)
                    if not valid.all():
                        raise RawDataError(f"HOI contains invalid rows: first at {valid.argmin()}")
                    sources["object_pointcloud"] = annotations["object_pointcloud"]
                calibration = reader.read_tactile_calibration() if self.tactile_fields else None
            sources.update(action_features(reader, timing, starts, self.geometry))
            camera, parameters = prepare_camera(reader, self.fields)
            if not self.ends:
                # 首条有效示教确定图像尺寸。此前有失败写入时重建空库。
                self._create_store(camera, hz, task)
            else:
                self._check_compatibility(camera, hz, task)
            for name, values in parameters.items():
                sources[name] = np.broadcast_to(values, (len(timing), values.size))
            self._write_frames(reader, timing, sources, camera, offset)

        if not self.ends:
            self.hoi_template = template
        for start, stop in pairwise([*starts.tolist(), len(timing)]):
            self.origins.append(episode.name)
            self.ranges.append([start, stop])
            self.ends.append(offset + stop)
        if calibration is not None:
            self.calibrations[episode.name] = calibration

    def _check_compatibility(self, camera, hz, task_label):
        """以第一条有效示教确定任务、周期和可变的图像规格。"""
        attrs, arrays = self.root.attrs, self.arrays
        if task_label != attrs["task_name"] or not np.isclose(1 / hz, attrs["dt"], rtol=1e-6, atol=0):
            raise RawDataError("task_label or dt mismatch")
        if "depth" in arrays and not depth_scales_match(camera.depth_scale_m, attrs["depth_scale_m_per_unit"]):
            raise RawDataError("depth_scale_m_per_unit must be uniform")
        for name in arrays.keys() & {"rgb", "depth"}:
            if arrays[name].shape[1:3] != (camera.color.height, camera.color.width):
                raise RawDataError(f"inconsistent {name} shape")

    def _create_store(self, camera, control_hz, task_name):
        fields = self.fields
        root = self.root = zarr.group(store=zarr.DirectoryStore(str(self.staging)), overwrite=True)
        attrs = {"format": CANONICAL_FORMAT, "dt": 1.0 / control_hz, "task_name": task_name, "action_space": "joint"}
        if {"action", "action_ee"}.intersection(fields):
            attrs.update(action_semantics="held_accepted_joint_target", **ACTION_SEMANTICS)
        if "fingertip_xyz" in fields:
            attrs["fingertip_link_names"] = list(XHAND_FINGERTIP_LINK_NAMES)
        shapes = {
            "object_pointcloud": (HOI_NUM_POINTS, 3),
            "joint_state": (ARM_DOF + HAND_DOF,), "action": (ARM_DOF + HAND_DOF,),
            "action_ee": (EEF_POSE_DIM + HAND_DOF,), "eef_pose": (EEF_POSE_DIM,),
            "finger_tactile_force": HAND_TACTILE_SUM_SHAPE,
            "taxel_tactile_force": HAND_TACTILE_FORCE_SHAPE,
            "fingertip_xyz": (len(XHAND_FINGERTIP_LINK_NAMES), 3),
            "camera_intrinsic": (9,), "camera_extrinsic": (12,),
            "point_cloud": (self.pointcloud.num_points, 6),
            "hand_pointcloud": (self.hand_pointcloud.num_points, 3),
        }
        if {"rgb", "depth"}.intersection(fields):
            attrs["image_geometry"] = "pinhole"
            color = camera.color
            shapes["rgb"] = (color.height, color.width, 3)
            shapes["depth"] = (color.height, color.width)
        if "depth" in fields:
            attrs["depth_scale_m_per_unit"] = camera.depth_scale_m
        root.attrs.update(attrs)
        data = root.create_group("data")
        self.arrays = {}
        self.row_bytes = 0
        for name in fields:
            shape = shapes[name]
            dtype = np.dtype({"rgb": np.uint8, "depth": np.uint16}.get(name, np.float32))
            size = int(np.prod(shape)) * dtype.itemsize
            self.row_bytes += size
            storage_rows = max(1, min(STORAGE_CHUNK_MAX_ROWS, STORAGE_CHUNK_BYTES // size))
            self.arrays[name] = data.create_dataset(
                name,
                shape=(0, *shape),
                chunks=(storage_rows, *shape),
                dtype=dtype,
                compressor=zarr.get_codec({"id": "zstd", "level": 3}),
            )

    def _resize(self, length):
        for array in self.arrays.values():
            if array.shape[0] != length:
                array.resize((length, *array.shape[1:]))

    def _write_frames(self, reader, timing, sources, camera, episode_offset):
        """分块转换一条示教。RGB、点云的来源缓存跨批次保留。"""
        arrays, row_bytes = self.arrays, self.row_bytes
        frames = len(timing)
        self._resize(episode_offset + frames)
        fields = arrays.keys()
        if "point_cloud" in fields:
            processor = PointCloudProcessor(camera, self.pointcloud, self.table_plane)
            if "depth" not in fields:
                # 仅导出点云时，每条示教的 Raw 深度尺寸可以不同。
                row_bytes += camera.color.height * camera.color.width * np.dtype(np.uint16).itemsize
        chunk_frames = min(frames, MAX_BATCH_FRAMES, max(1, PROCESSING_BYTES // row_bytes))
        # 视频容器归 RawReader 所有，退出 reader 上下文时统一关闭。
        maps = init_undistort_maps(camera.color) if fields & {"rgb", "depth"} else None
        # 同步写完一块再填下一块。视频输出缓冲按每条示教分配一次。
        video = {
            name: np.empty((chunk_frames, *arrays[name].shape[1:]), dtype=arrays[name].dtype)
            for name in fields & {"rgb", "point_cloud"}
        }
        images = reader.iter_rgb_frames(timing, skip_repeats=True) if video else None
        visual = {}
        for start in range(0, frames, chunk_frames):
            end = min(frames, start + chunk_frames)
            count = end - start
            with raw_input():
                block = {name: source[start:end] for name, source in sources.items()}
            if images is not None:
                for offset, index in enumerate(range(start, end)):
                    with raw_input():
                        raw_rgb = next(images)
                    if raw_rgb is not None:
                        if "rgb" in fields:
                            visual["rgb"] = pinhole_rgb(raw_rgb, maps)
                        if "point_cloud" in fields:
                            visual["point_cloud"] = processor.process(block["depth"][offset], raw_rgb)
                            if not len(visual["point_cloud"]):
                                raise RawDataError(f"point_cloud unavailable at row {index}")
                    for name, buffer in video.items():
                        buffer[offset] = visual[name]
                block.update({name: buffer[:count] for name, buffer in video.items()})
            if "depth" in fields and maps is not None:
                # 点云已消费原始 depth，现在可以复用独占块。
                for index in range(count):
                    block["depth"][index] = pinhole_depth(block["depth"][index], maps)
            self._write_block(block, episode_offset, start, end)
            del block

    def _write_block(self, block, episode_offset, start, end):
        """从实测关节生成特征，校验实际写出的值。写盘错误直接传播。"""
        # 只在 FK 前检查它的输入，纯关节状态在写入时检查。
        for name in self.geometry.fk_inputs:
            invalid = ~np.isfinite(block[name]).all(axis=1)
            if invalid.any():
                row = start + int(invalid.argmax())
                raise RawDataError(f"{name}: nonfinite values at row {row}")
        block.update(self.geometry.measured(block))
        destination = slice(episode_offset + start, episode_offset + end)
        for name, array in self.arrays.items():
            values = block[name]
            if np.issubdtype(values.dtype, np.floating):
                valid = np.isfinite(values).reshape(end - start, -1).all(axis=1)
                if not valid.all():
                    row = start + int(valid.argmin())
                    raise RawDataError(f"canonical {name}: nonfinite values at row {row}")
            if name in ("point_cloud", "hand_pointcloud", "object_pointcloud"):
                empty = ~values[..., :3].any(axis=(1, 2))
                if empty.any():
                    row = start + int(empty.argmax())
                    raise RawDataError(f"canonical {name}: all XYZ are zero at row {row}")
            array[destination] = values

    def finish(self, selection):
        # 拒绝示教不推进 ends。下一条从原偏移覆盖，末尾残留在发布前统一截掉。
        self._resize(self.ends[-1])
        metadata = pointcloud_metadata(self.fields, self.pointcloud, self.hand_pointcloud, self.table_plane)
        if "object_pointcloud" in self.fields and self.geometry.joint_inputs:
            metadata["object_pointcloud"]["joint_state_source"] = "raw_observation_row"
        source_attrs: dict[str, object] = {"source_episodes": self.origins, "source_row_ranges": self.ranges}
        if self.calibrations:
            summary = next(iter(self.calibrations.values()))
            if any(flags != summary for flags in self.calibrations.values()):
                summary = {"mixed": True}
                logger.warning("触觉校准条件混用，已保留数据。请核对 source_tactile_calibration，"
                               "可用 --exclude 排除不同条件的示教。")
            elif None in summary.values():
                logger.warning("触觉校准记录不完整，未知状态保留为 null。")
            metadata.update(dict.fromkeys(self.tactile_fields, summary))
            source_attrs.update(
                tactile_scale_divisor=XHAND_TACTILE_SCALE_DIVISOR,
                source_tactile_calibration=self.calibrations,
            )
        self.root.attrs.update(**selection, **source_attrs, data_processing=metadata)
        self.root.create_group("meta").create_dataset("episode_ends", data=np.asarray(self.ends, dtype=np.int64))


def select_episodes(source, exclude):
    episodes = discover_episode_dirs(source)
    excluded = set(exclude)
    unknown = excluded - {episode.name for episode in episodes}
    if unknown:
        raise ValueError(f"unknown excluded episode(s): {sorted(unknown)}")
    selected = [episode for episode in episodes if episode.name not in excluded]
    if not selected:
        raise ValueError("export has no selected episodes")
    entries: dict[Path, str] = {}
    for episode in selected:
        resolved = episode.resolve()
        if resolved in entries:
            raise ValueError(f"duplicate Raw directory: {entries[resolved]} and {episode.name}")
        entries[resolved] = episode.name
    return selected, excluded


def export_zarr(input_root, output_path, runtime: RealConfig, *, fields=None, exclude=()):
    """按所选字段导出 Raw。与部署共用点云参数和桌面标定，其余设备配置不参与离线转换。"""
    target = Path(output_path).expanduser().absolute()
    if os.path.lexists(target):
        raise FileExistsError(target)
    selected, excluded = select_episodes(input_root, exclude)
    fields = resolve_fields(fields, selected)
    target.parent.mkdir(parents=True, exist_ok=True)
    staging = Path(tempfile.mkdtemp(prefix=f".{target.name}.tmp-", dir=target.parent))
    rejected: list[dict[str, str]] = []
    try:
        writer = _ZarrWriter(staging, fields, runtime)
        for index, episode in enumerate(selected, start=1):
            logger.info("Exporting %d/%d: %s", index, len(selected), episode.name)
            try:
                writer.append(episode)
            except RawDataError as exc:
                rejected.append({"episode": episode.name, "reason": str(exc)})
                logger.warning("Rejected Raw %s: %s", episode, exc)
        if not writer.ends:
            raise ValueError(f"all Raw episodes rejected: {rejected}")
        selection = {"rejected_episodes": rejected, "excluded_episodes": sorted(excluded)}
        writer.finish(selection)
        publish(staging, target)
    except BaseException:
        try:
            shutil.rmtree(staging)
        except OSError:
            logger.exception("export staging cleanup also failed: %s", staging)
        raise

    source_count = len(selected) - len(rejected)
    logger.info(
        "Published %s (%d sources, %d segments, %d frames, %d rejected, %d excluded)",
        target, source_count, len(writer.ends), writer.ends[-1], len(rejected), len(excluded),
    )
    return {
        "path": str(target), "source_count": source_count, "episode_count": len(writer.ends),
        "total_frames": writer.ends[-1], **selection,
    }
