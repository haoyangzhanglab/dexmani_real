"""将 Raw 观测与绝对动作转换为训练用 Zarr。"""

import logging
import math
import os
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import zarr

from dexmani_real.config.real import RealConfig
from dexmani_real.data import conversion, schema
from dexmani_real.data.conversion import raw_input
from dexmani_real.data.reader import RawReader, discover_episode_dirs
from dexmani_real.data.schema import RawDataError, validate_task_label
from dexmani_real.geometry import robot_model
from dexmani_real.perception.features import FEATURE_FIELDS, RGBD_FIELDS, RobotFeatures
from dexmani_real.perception.pointcloud import pointcloud_metadata
from dexmani_real.robot.xhand import feedback
from dexmani_real.utils.io import publish

CANONICAL_FORMAT = "dexmani.real.canonical"
logger = logging.getLogger(__name__)
STORAGE_CHUNK_BYTES = 1024 * 1024
STORAGE_CHUNK_MAX_ROWS = 128


def resolve_fields(fields, episodes):
    selected = set(FEATURE_FIELDS if fields is None else fields)
    if fields is None and not all((episode / "hoi.h5").is_file() for episode in episodes):
        logger.info("Default export: object_pointcloud requires hoi.h5 for every selected episode")
        selected.remove("object_pointcloud")
    if not selected or not selected.issubset(FEATURE_FIELDS):
        raise ValueError(f"fields must be nonempty and selected from {FEATURE_FIELDS}")
    return tuple(name for name in FEATURE_FIELDS if name in selected)


class ZarrExporter:
    """持有这次导出的数组与来源清单。只有整条 Raw 读取、转换和关闭成功才登记段边界。"""

    def __init__(self, staging: Path, fields, runtime: RealConfig):
        self.staging = staging
        self.pointcloud, self.hand_pointcloud = runtime.pointcloud, runtime.hand_pointcloud
        self.table_plane = None
        if "point_cloud" in fields:
            self.pointcloud.validate()
            self.table_plane = runtime.load_pointcloud_plane()
        self.features = RobotFeatures(fields, self.hand_pointcloud.num_points)
        # 只读模型需要的列。动作只依赖提交目标和设备时钟，不需要读取实测关节列。
        self.columns = {name: name for name in self.features.joint_inputs}
        if "depth" in fields or "point_cloud" in fields:
            self.columns["depth"] = "depth"
        joints = schema.ACTION_TARGET_FIELDS if self.features.has_actions else self.features.joint_inputs
        clocks = {f"{schema.JOINT_DEVICE[name]}_ns" for name in joints}
        for name, channel in self.features.tactile_fields.items():
            self.columns[name] = schema.TACTILE_DATASETS[channel]
            clocks.add(f"tactile_{channel}_ns")
        if "object_pointcloud" in fields or not RGBD_FIELDS.isdisjoint(fields):
            clocks.add("camera_ns")
        self.clocks = sorted(clocks)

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
                segments = reader.segments
                timing = reader.read_timing(source_clocks=self.clocks)
                sources = {name: reader[source] for name, source in self.columns.items()}
                template = None
                if "object_pointcloud" in self.features.fields:
                    annotations, template = reader.read_hoi(timing=timing, expected_template=self.hoi_template)
                    valid = annotations["object_valid"][:].all(axis=1)
                    if not valid.all():
                        raise RawDataError(f"HOI contains invalid rows: first at {valid.argmin()}")
                    sources["object_pointcloud"] = annotations["object_pointcloud"]
                calibration = reader.read_tactile_calibration() if self.features.tactile_fields else None
                camera, parameters = conversion.read_camera_inputs(reader, self.features.fields)
            if self.ends:
                self._check_compatibility(camera, hz, task)
                self._resize(offset + len(timing))
            sources.update(parameters)
            sources.update(conversion.action_features(reader, timing, self.features))
            for start, end, block in conversion.feature_batches(
                reader, timing, sources, camera, self.features, self.pointcloud, self.table_plane
            ):
                if not self.ends and start == 0:
                    self._create_store(block, len(timing), camera, hz, task)
                for name, values in block.items():
                    self.arrays[name][offset + start : offset + end] = values

        if not self.ends:
            self.hoi_template = template
        for start, stop in segments:
            self.origins.append(episode.name)
            self.ranges.append([start, stop])
            self.ends.append(offset + stop)
        if calibration is not None:
            self.calibrations[episode.name] = calibration

    def _check_compatibility(self, camera, hz, task_label):
        """读取大数组前排除任务、周期、深度尺度或分辨率不一致的 Raw。"""
        attrs = self.root.attrs
        if task_label != attrs["task_name"] or not np.isclose(1 / hz, attrs["dt"], rtol=1e-6, atol=0):
            raise RawDataError("task_label or dt mismatch")
        if "depth" in self.arrays and not math.isclose(
            camera.depth_scale_m, attrs["depth_scale_m_per_unit"], rel_tol=1e-6
        ):
            raise RawDataError("depth_scale_m_per_unit must be uniform")
        for name in self.arrays.keys() & {"rgb", "depth"}:
            if self.arrays[name].shape[1:3] != (camera.color.height, camera.color.width):
                raise RawDataError(f"inconsistent {name} shape")

    def _create_store(self, block, length, camera, control_hz, task_name):
        """直接使用首批特征的形状和类型，按时间轴分块。"""
        fields = self.features.fields
        root = self.root = zarr.group(store=zarr.DirectoryStore(str(self.staging)), overwrite=True)
        attrs = {"format": CANONICAL_FORMAT, "dt": 1.0 / control_hz, "task_name": task_name, "action_space": "joint"}
        if self.features.has_actions:
            attrs.update(action_semantics="held_accepted_joint_target", **schema.ACTION_SEMANTICS)
        if "fingertip_xyz" in fields:
            attrs["fingertip_link_names"] = list(robot_model.XHAND_FINGERTIP_LINK_NAMES)
        if "rgb" in fields or "depth" in fields:
            attrs["image_geometry"] = "pinhole"
        if "depth" in fields:
            attrs["depth_scale_m_per_unit"] = camera.depth_scale_m
        root.attrs.update(attrs)
        data = root.create_group("data")
        self.arrays = {}
        compressor = zarr.get_codec({"id": "zstd", "level": 3})
        for name, values in block.items():
            shape = values.shape[1:]
            row_bytes = values.nbytes // len(values)
            chunk_rows = max(1, min(STORAGE_CHUNK_MAX_ROWS, STORAGE_CHUNK_BYTES // row_bytes))
            self.arrays[name] = data.create_dataset(
                name, shape=(length, *shape), chunks=(chunk_rows, *shape), dtype=values.dtype, compressor=compressor
            )

    def _resize(self, length):
        for array in self.arrays.values():
            if array.shape[0] != length:
                array.resize((length, *array.shape[1:]))

    def finish(self, selection):
        # 拒绝示教不推进 ends。下一条从原偏移覆盖，末尾残留在发布前统一截掉。
        self._resize(self.ends[-1])
        metadata = pointcloud_metadata(self.features.fields, self.pointcloud, self.hand_pointcloud, self.table_plane)
        if "object_pointcloud" in self.features.fields and self.features.joint_inputs:
            metadata["object_pointcloud"]["joint_state_source"] = "raw_observation_row"
        source_attrs: dict = {"source_episodes": self.origins, "source_row_ranges": self.ranges}
        if self.calibrations:
            summary = next(iter(self.calibrations.values()))
            if any(flags != summary for flags in self.calibrations.values()):
                summary = {"mixed": True}
                logger.warning(
                    "触觉校准条件混用，已保留数据。请核对 source_tactile_calibration，"
                    "可用 --exclude 排除不同条件的示教。"
                )
            elif None in summary.values():
                logger.warning("触觉校准记录不完整，未知状态保留为 null。")
            metadata.update(dict.fromkeys(self.features.tactile_fields, summary))
            source_attrs.update(
                tactile_scale_divisor=feedback.TACTILE_SCALE_DIVISOR, source_tactile_calibration=self.calibrations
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
    rejected: list[dict[str, str]] = []
    with TemporaryDirectory(prefix=f".{target.name}.tmp-", dir=target.parent, ignore_cleanup_errors=True) as staging:
        writer = ZarrExporter(Path(staging), fields, runtime)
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

    source_count = len(selected) - len(rejected)
    logger.info(
        "Published %s (%d sources, %d segments, %d frames)", target, source_count, len(writer.ends), writer.ends[-1]
    )
    return {
        "path": str(target),
        "source_count": source_count,
        "episode_count": len(writer.ends),
        "total_frames": writer.ends[-1],
        **selection,
    }
