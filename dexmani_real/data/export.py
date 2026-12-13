"""将 Raw 观测与绝对动作转换为训练用 Zarr。"""

from __future__ import annotations

import logging
import os
import shutil
import tempfile
from contextlib import contextmanager
from dataclasses import dataclass, field, replace
from itertools import pairwise
from pathlib import Path

import numpy as np
import zarr
from av.error import EOFError as VideoEOFError
from av.error import InvalidDataError

from dexmani_real.calibration.table_plane import normalize_table_plane
from dexmani_real.config.perception import (
    HOI_NUM_POINTS,
    HandCloudConfig,
    PointCloudConfig,
)
from dexmani_real.data.raw import (
    ACTION_SEMANTICS,
    ACTION_TARGET_FIELDS,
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


@dataclass(frozen=True)
class ExportConfig:
    pointcloud: PointCloudConfig = field(default_factory=PointCloudConfig)
    hand_pointcloud: HandCloudConfig = field(default_factory=HandCloudConfig)
    table_plane_abcd: tuple[float, float, float, float] | None = None


# 各导出字段依赖的 Raw 数据列。相机内外参来自元数据。
FIELD_INPUTS = {
    "joint_state": JOINT_INPUTS,
    "action": ACTION_TARGET_FIELDS,
    "action_ee": ACTION_TARGET_FIELDS,
    "eef_pose": ("arm_qpos",),
    "fingertip_xyz": JOINT_INPUTS,
    "hand_pointcloud": JOINT_INPUTS,
    "finger_tactile_force": ("hand_contact",),
    "taxel_tactile_force": ("hand_tactile_force",),
    "rgb": ("rgb",),
    "depth": ("depth",),
    "camera_intrinsic": (),
    "camera_extrinsic": (),
    "point_cloud": ("rgb", "depth"),
    "object_pointcloud": ("object_pointcloud",),
}

# 提交时间由 read_timing 单独核对，动作还要求对应设备的观测时钟有效。
SOURCE_CLOCKS = {
    "arm_qpos": "arm_ns",
    "hand_qpos": "hand_ns",
    "action_arm_joint_target": "arm_ns",
    "action_hand_joint_target": "hand_ns",
    "hand_contact": "tactile_aggregate_ns",
    "hand_tactile_force": "tactile_dense_ns",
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
    snapshot = matrix = image_maps = None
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
    if snapshot is not None:
        if "camera_intrinsic" in fields:
            matrix = snapshot.color.matrix()
        if images:
            image_maps = init_undistort_maps(snapshot.color)
    return {
        "snapshot": snapshot,
        "image_maps": image_maps,
        "parameters": camera_features(intrinsic=matrix, base_from_color=transform),
    }


def action_features(targets, submitted, geometry: RobotFeatures, previous):
    """只转换本块的新提交。块首沿用的动作已经在上一块完成了 FK。"""
    complete = submitted.all()
    if not complete:
        targets = targets[submitted]
    actions = {}
    if "action" in geometry.fields:
        actions["action"] = targets.astype(np.float32)
    if "action_ee" in geometry.fields:
        poses = eef_poses(targets[:, :ARM_DOF], arm_fk=geometry.arm_fk)
        actions["action_ee"] = np.concatenate(
            (encode_eef_pose(poses), targets[:, ARM_DOF:]), axis=1, dtype=np.float32,
        )
    if not complete:
        # 段首一定有提交。仅当块从段中间开始时，才需在提交列表前补上一条动作。
        rows = submitted.cumsum() - int(submitted[0])
        for name, values in actions.items():
            if not submitted[0]:
                values = np.vstack((previous[name][-1], values))
            actions[name] = values[rows]
    return actions


def append_episode(
    reader: RawReader,
    config: ExportConfig,
    *,
    arrays,
    episode_offset,
    sources,
    row_bytes,
    geometry: RobotFeatures,
    camera,
    timing: np.ndarray,
):
    """为整条示教预留空间，按 Raw 行区间分块转换并同步写入。"""
    frames = len(timing)
    for array in arrays.values():
        array.resize((episode_offset + frames, *array.shape[1:]))
    fields = arrays.keys()
    include_actions = "action" in fields or "action_ee" in fields
    actions: dict[str, np.ndarray] = {}
    if "point_cloud" in fields:
        last_camera_sequence = None
        last_cloud = None
        processed = 0
        snapshot = camera["snapshot"]
        if "depth" not in fields:
            # 点云导出仍需为整块 Raw 深度预留内存。
            row_bytes += snapshot.color.height * snapshot.color.width * np.dtype(np.uint16).itemsize
        processor = PointCloudProcessor(
            depth_scale_m=snapshot.depth_scale_m, intrinsics=snapshot.color,
            T_xarm_base_from_color=snapshot.T_xarm_base_from_color,
            table_plane_abcd=config.table_plane_abcd, config=config.pointcloud,
        )
    chunk_frames = min(MAX_BATCH_FRAMES, max(1, PROCESSING_BYTES // row_bytes))
    # 视频容器归 RawReader 所有，退出 reader 上下文时统一关闭。
    maps = camera["image_maps"]
    video_fields = fields & {"rgb", "point_cloud"}
    images = reader.iter_rgb_frames(timing) if video_fields else None
    for start in range(0, frames, chunk_frames):
        end = min(frames, start + chunk_frames)
        count = end - start
        with raw_input():
            block = {name: source[start:end] for name, source in sources.items()}
            if include_actions:
                targets, submitted = reader.read_actions(timing, start=start, stop=end)
        # 只在 FK 前检查它的输入，纯关节状态在写入时检查。
        for name in geometry.fk_inputs:
            invalid = ~np.isfinite(block[name]).all(axis=1)
            if invalid.any():
                row = start + int(invalid.argmax())
                raise RawDataError(f"{name}: nonfinite values at row {row}")
        if images is not None:
            for name in video_fields:
                array = arrays[name]
                block[name] = np.empty((count, *array.shape[1:]), dtype=array.dtype)
            for offset, index in enumerate(range(start, end)):
                with raw_input():
                    raw_rgb = next(images)
                if "rgb" in fields:
                    block["rgb"][offset] = pinhole_rgb(raw_rgb, maps)
                if "point_cloud" in fields:
                    sequence = timing["camera_sequence"][index]
                    if sequence != last_camera_sequence:
                        last_cloud = processor.process(block["depth"][offset], raw_rgb)
                        if not len(last_cloud):
                            raise RawDataError(f"point_cloud unavailable at row {index}")
                        last_camera_sequence = sequence
                        processed += 1
                    block["point_cloud"][offset] = last_cloud
                del raw_rgb
        block.update(geometry.measured(block))
        if include_actions:
            actions = action_features(targets, submitted, geometry, actions)
            block.update(actions)
            del targets
        for name, values in camera["parameters"].items():
            block[name] = np.broadcast_to(values, (count, values.size))
        if "depth" in fields and maps is not None:
            # 点云已消费原始 depth，现在可以复用独占块。
            for index in range(count):
                block["depth"][index] = pinhole_depth(block["depth"][index], maps)
        write_block(arrays, block, episode_offset, start, end)
        del block
    if images is not None:
        with raw_input():
            next(images, None)  # 完整读取还需检查末帧后是否存在多余帧。
    if "point_cloud" in fields:
        hits = frames - processed
        logger.info("PointCloud: rows=%d, processed=%d, cache_hits=%d, hit_rate=%.1f%%",
                    frames, processed, hits, 100 * hits / frames)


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


def read_sources(reader, fields, clocks, columns, expected_template):
    """核对本条 Raw 的分段和所选来源，保留 HDF5 列供分块读取。"""
    starts = reader.segment_starts
    timing = reader.read_timing(source_clocks=clocks)
    if "action" in fields or "action_ee" in fields:
        missing = starts[timing["action_arm_publish_ns"][starts] == 0]
        if missing.size:
            raise RawDataError(f"Raw actions require a complete joint target at segment start row {missing[0]}")
    sources = {name: reader[source] for name, source in columns.items()}
    template = None
    if "object_pointcloud" in fields:
        annotations, template = reader.read_hoi(timing=timing, expected_template=expected_template)
        valid = annotations["object_valid"][:].all(axis=1)
        if not valid.all():
            raise RawDataError(f"HOI contains invalid rows: first at {valid.argmin()}")
        sources["object_pointcloud"] = annotations["object_pointcloud"]
    return starts, timing, sources, template


def export_zarr(input_root, output_path, *, processing, fields=None, exclude=()):
    target = Path(output_path).expanduser().absolute()
    if os.path.lexists(target):
        raise FileExistsError(target)
    selected, excluded = select_episodes(input_root, exclude)
    fields = resolve_fields(fields, selected)
    inputs = {name for field in fields for name in FIELD_INPUTS[field]}
    clocks = {SOURCE_CLOCKS[name] for name in inputs}
    tactile_fields = TACTILE_CHANNEL_BY_FIELD.keys() & fields
    # 触觉在 Raw 中已是模型尺度，读取时直接使用导出字段名。
    columns = {name: name for name in inputs.intersection((*JOINT_INPUTS, "depth"))}
    columns.update({name: FIELD_INPUTS[name][0] for name in tactile_fields})
    image_field = next((name for name in ("rgb", "depth") if name in fields), None)
    if "point_cloud" in fields:
        processing.pointcloud.validate()
        if processing.pointcloud.remove_table:
            processing = replace(processing, table_plane_abcd=normalize_table_plane(processing.table_plane_abcd))
    geometry = RobotFeatures(fields, processing.hand_pointcloud.num_points)
    target.parent.mkdir(parents=True, exist_ok=True)
    staging = Path(tempfile.mkdtemp(prefix=f".{target.name}.tmp-", dir=target.parent))
    ends: list[int] = []
    source_episodes: list[str] = []
    source_tactile_calibration = {}
    ranges: list[list[int]] = []
    rejected: list[dict[str, str]] = []
    hoi_template: dict[str, np.ndarray] | None = None
    try:
        for index, episode in enumerate(selected, start=1):
            logger.info("Exporting %d/%d: %s", index, len(selected), episode.name)
            offset = ends[-1] if ends else 0
            try:
                with raw_input():
                    reader = RawReader(episode)
                with reader:
                    with raw_input():
                        task_label = reader.meta["task_label"]
                        validate_task_label(task_label)
                        hz = reader.control_hz
                        starts, timing, sources, episode_template = read_sources(
                            reader, fields, clocks, columns, hoi_template,
                        )
                        calibration = reader.read_tactile_calibration() if tactile_fields else None
                    camera = prepare_camera(reader, fields)
                    # 首条示教接纳前，每次创建都覆盖可能残留的失败写入。
                    if not ends:
                        root, arrays, row_bytes = create_store(
                            staging, fields, processing, camera, control_hz=hz, task_name=task_label,
                        )
                    else:
                        if task_label != root.attrs["task_name"] or not np.isclose(
                            1 / hz, root.attrs["dt"], rtol=1e-6, atol=0,
                        ):
                            raise RawDataError("task_label or dt mismatch")
                        if "depth" in fields and not depth_scales_match(
                            camera["snapshot"].depth_scale_m, root.attrs["depth_scale_m_per_unit"],
                        ):
                            raise RawDataError("depth_scale_m_per_unit must be uniform")
                        # 只有图像尺寸取决于本段相机；RGB 和对齐深度共用网格。
                        if image_field:
                            color = camera["snapshot"].color
                            if arrays[image_field].shape[1:3] != (color.height, color.width):
                                raise RawDataError("inconsistent field shape")
                    append_episode(
                        reader, processing, arrays=arrays, episode_offset=offset, sources=sources,
                        row_bytes=row_bytes, geometry=geometry, camera=camera, timing=timing,
                    )
                # 整条输入与关闭成功后才提交来源及段边界。
                if not ends:
                    hoi_template = episode_template
                for start, stop in pairwise([*starts.tolist(), len(timing)]):
                    source_episodes.append(episode.name)
                    ranges.append([start, stop])
                    ends.append(offset + stop)
                if calibration is not None:
                    source_tactile_calibration[episode.name] = calibration
            except RawDataError as exc:
                if ends:
                    for array in arrays.values():
                        if array.shape[0] != offset:
                            array.resize((offset, *array.shape[1:]))
                rejected.append({"episode": episode.name, "reason": str(exc)})
                logger.warning("Rejected Raw %s: %s", episode, exc)
        if not ends:
            raise ValueError(f"all Raw episodes rejected: {rejected}")
        metadata = pointcloud_metadata(fields, processing.pointcloud, processing.hand_pointcloud, processing.table_plane_abcd)
        if "object_pointcloud" in fields and geometry.joint_inputs:
            metadata["object_pointcloud"]["joint_state_source"] = "raw_observation_row"
        source_attrs: dict[str, object] = {"source_episodes": source_episodes, "source_row_ranges": ranges}
        if tactile_fields:
            summary = next(iter(source_tactile_calibration.values()))
            if any(flags != summary for flags in source_tactile_calibration.values()):
                summary = {"mixed": True}
                logger.warning("触觉校准条件混用，已保留数据。请核对 source_tactile_calibration，"
                               "可用 --exclude 排除不同条件的示教。")
            elif None in summary.values():
                logger.warning("触觉校准记录不完整，未知状态保留为 null。")
            metadata.update(dict.fromkeys(tactile_fields, summary))
            source_attrs.update(
                tactile_scale_divisor=XHAND_TACTILE_SCALE_DIVISOR,
                source_tactile_calibration=source_tactile_calibration,
            )
        selection = {"rejected_episodes": rejected, "excluded_episodes": sorted(excluded)}
        root.attrs.update(**selection, **source_attrs, data_processing=metadata)
        root.create_group("meta").create_dataset("episode_ends", data=np.asarray(ends, dtype=np.int64))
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
        target, source_count, len(ends), ends[-1], len(rejected), len(excluded),
    )
    return {
        "path": str(target), "source_count": source_count, "episode_count": len(ends),
        "total_frames": ends[-1], **selection,
    }


def create_store(staging, fields, processing, camera, *, control_hz, task_name):
    root = zarr.group(store=zarr.DirectoryStore(str(staging)), overwrite=True)
    attrs = {"format": CANONICAL_FORMAT, "dt": 1.0 / control_hz, "task_name": task_name, "action_space": "joint"}
    row_bytes = 0
    if {"action", "action_ee"}.intersection(fields):
        attrs.update(action_semantics="held_accepted_joint_target", **ACTION_SEMANTICS)
        row_bytes += (ARM_DOF + HAND_DOF) * np.dtype(np.float64).itemsize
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
        "point_cloud": (processing.pointcloud.num_points, 6),
        "hand_pointcloud": (processing.hand_pointcloud.num_points, 3),
    }
    if {"rgb", "depth"}.intersection(fields):
        attrs["image_geometry"] = "pinhole"
        color = camera["snapshot"].color
        shapes["rgb"] = (color.height, color.width, 3)
        shapes["depth"] = (color.height, color.width)
    if "depth" in fields:
        attrs["depth_scale_m_per_unit"] = camera["snapshot"].depth_scale_m
    root.attrs.update(attrs)
    data = root.create_group("data")
    arrays = {}
    for name in fields:
        shape = shapes[name]
        dtype = np.dtype({"rgb": np.uint8, "depth": np.uint16}.get(name, np.float32))
        size = int(np.prod(shape)) * dtype.itemsize
        row_bytes += size
        storage_rows = max(1, min(STORAGE_CHUNK_MAX_ROWS, STORAGE_CHUNK_BYTES // size))
        arrays[name] = data.create_dataset(
            name,
            shape=(0, *shape),
            chunks=(storage_rows, *shape),
            dtype=dtype,
            compressor=zarr.get_codec({"id": "zstd", "level": 3}),
        )
    return root, arrays, row_bytes


def write_block(arrays, block, episode_offset, start, end):
    """检查导出值有限、每帧点云含有效 XYZ。写盘错误直接传播。"""
    destination = slice(episode_offset + start, episode_offset + end)
    for name, array in arrays.items():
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
