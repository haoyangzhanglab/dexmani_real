"""将 Raw 观测与绝对动作转换为训练用 Zarr。"""

import logging
import math
import os
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import zarr

from dexmani_real.configs.real import RealConfig
from dexmani_real.dataprocess import conversion
from dexmani_real.devices.hand import feedback
from dexmani_real.geometry import robot_model
from dexmani_real.perception.features import FEATURE_FIELDS, RobotFeatures
from dexmani_real.perception.hoi import template_metadata
from dexmani_real.storage import schema
from dexmani_real.storage.episode_manager import discover_episode_dirs
from dexmani_real.storage.hdf5_reader import RawReader
from dexmani_real.storage.schema import RawDataError
from dexmani_real.utils.io import publish

CANONICAL_FORMAT = "dexmani.real.canonical"
logger = logging.getLogger(__name__)
STORAGE_CHUNK_BYTES = 1024 * 1024
STORAGE_CHUNK_MAX_ROWS = 128

JOINT_FIELDS = ("joint_state", "point_cloud", "action")
FIELD_PRESETS = {
    "dp3": JOINT_FIELDS,
    "flowmatch": (*JOINT_FIELDS, "rgb", "camera_intrinsic", "camera_extrinsic"),
    "all": FEATURE_FIELDS,
}


def resolve_fields(fields=None, *, preset=None) -> tuple[str, ...]:
    """实验决定字段。增删某份 Raw 或标注不会改变其余示教的筛选条件。"""
    if fields is None:
        preset = "dp3" if preset is None else preset
        if preset not in FIELD_PRESETS:
            raise ValueError(f"unknown export preset: {preset!r}")
        fields = FIELD_PRESETS[preset]
    elif preset is not None:
        raise ValueError("choose either fields or preset")
    selected = set(fields)
    if not selected or not selected.issubset(FEATURE_FIELDS):
        raise ValueError(f"fields must be nonempty and selected from {FEATURE_FIELDS}")
    return tuple(name for name in FEATURE_FIELDS if name in selected)


class ZarrExporter:
    """持有这次导出的数组与来源清单。只有整条 Raw 读取、转换和关闭成功才登记段边界。"""

    def __init__(self, staging: Path, fields, runtime: RealConfig):
        self.staging = staging
        self.pointcloud = runtime.pointcloud
        self.table_plane = None
        if "point_cloud" in fields:
            self.pointcloud.validate()
            self.table_plane = runtime.load_pointcloud_plane()
        self.features = RobotFeatures(fields, runtime.hand_num_points)
        self.columns, self.clocks = conversion.input_columns(self.features)
        self.sources: dict[str, dict] = {}
        self.submissions: list[np.ndarray] = []
        self.frame_count = 0
        self.calibrations: dict[str, dict] = {}
        self.hoi_template: dict[str, np.ndarray] | None = None

    def append(self, source_id: str, episode: Path):
        """读完、写完并关闭该 Raw 后才提交来源清单和行偏移。"""
        with RawReader(episode) as reader:
            with schema.raw_input():
                task = reader.task_label
                hz = reader.control_hz
                camera, columns = conversion.read_camera_inputs(reader, self.features.fields)
                if self.sources:
                    self._check_compatibility(camera, hz, task)
                source = reader.source_metadata()
                timing = reader.read_timing(source_clocks=self.clocks)
                columns.update({name: reader[key] for name, key in self.columns.items()})
                calibration = reader.read_tactile_calibration() if self.features.tactile_fields else None
                submitted = None
                if self.features.has_actions:
                    targets, submitted = reader.read_actions(timing)
                template = None
                if "object_pointcloud" in self.features.fields:
                    annotations = reader.read_hoi(timing, expected_template=self.hoi_template)
                    template = annotations.template
                    if not annotations.complete.all():
                        raise RawDataError(f"HOI contains invalid rows: first at {annotations.complete.argmin()}")
                    columns["object_pose_camera"] = annotations.poses
                    source["hoi"] = annotations.tracking

            if submitted is not None:
                columns.update(conversion.action_features(targets, submitted, reader.segment_starts, self.features))
            batches = conversion.feature_batches(
                reader, timing, columns, camera, self.features, self.pointcloud, self.table_plane, hoi_template=template
            )
            offset = self.frame_count
            for start, end, block in batches:
                if start == 0:
                    if not self.sources:
                        self._create_store(block, len(timing), camera, hz, task)
                    else:
                        self._resize(offset + len(timing))
                for name, values in block.items():
                    self.arrays[name][offset + start : offset + end] = values

        self.frame_count += len(timing)
        if submitted is not None:
            self.submissions.append(submitted)
            source["complete_submissions"] = int(submitted.sum())
        self.sources[source_id] = source
        if self.hoi_template is None:
            self.hoi_template = template
        if calibration is not None:
            self.calibrations[source_id] = calibration
        if (
            source["termination_reason"] in ("failed", "estop")
            or source["recording_truncated_reason"]
            or source["has_submission_failure_report"]
        ):
            logger.warning(
                "已纳入 %s，结束原因 %s，录制截断 %s，提交故障报告 %s",
                source_id,
                source["termination_reason"],
                source["recording_truncated_reason"],
                source["has_submission_failure_report"],
            )

    def _check_compatibility(self, camera, hz, task_label):
        """读取大数组前排除任务、周期、深度尺度或分辨率不一致的 Raw。"""
        attrs = self.root.attrs
        if task_label != attrs["task_name"] or not math.isclose(1 / hz, attrs["dt"], rel_tol=1e-6):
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

    def _processing_metadata(self):
        metadata = self.features.pointcloud_metadata(self.pointcloud, self.table_plane)
        if self.hoi_template is not None:
            cloud = metadata["object_pointcloud"]
            cloud.update(template_metadata(self.hoi_template))
            if self.features.joint_inputs:
                cloud["joint_state_source"] = "raw_observation_row"
            for key in ("tracking_config", "hold_max_age_s", "repair_gaps"):
                values = [source["hoi"][key] for source in self.sources.values()]
                cloud[key] = values[0] if all(value == values[0] for value in values) else None
                if cloud[key] is None:
                    logger.warning("HOI %s 混用，请核对 source_metadata。", key)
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
        return metadata

    def finish(self, selection):
        # 拒绝示教不推进偏移。下一条从原偏移覆盖，末尾残留统一截掉。
        self._resize(self.frame_count)
        origins, ranges, lengths = [], [], []
        for name, source in self.sources.items():
            start = 0
            for length in source["segment_lengths"]:
                origins.append(name)
                ranges.append([start, start + length])
                lengths.append(length)
                start += length
        source_attrs: dict = {"source_episodes": origins, "source_row_ranges": ranges, "source_metadata": self.sources}
        if self.calibrations:
            source_attrs.update(
                tactile_scale_divisor=feedback.TACTILE_SCALE_DIVISOR, source_tactile_calibration=self.calibrations
            )
        self.root.attrs.update(**selection, **source_attrs, data_processing=self._processing_metadata())
        meta = self.root.create_group("meta")
        meta.create_dataset("episode_ends", data=np.cumsum(lengths, dtype=np.int64))
        if self.submissions:
            meta.create_dataset("action_submitted", data=np.concatenate(self.submissions))
        return len(lengths)


def select_episodes(source, *, sessions=(), include=None, exclude=()):
    """以整条 Raw 筛选。基础示范在前，追加会话不改变已有来源 ID。"""
    if include is not None and exclude:
        raise ValueError("choose either --include or --exclude")
    episodes = {} if source is None else {p.name: p for p in discover_episode_dirs(source)}
    names = set()
    for name, root in sessions:
        if not name.strip() or name in (".", "..") or "/" in name or "\0" in name or name in names:
            raise ValueError(f"invalid or duplicate session name: {name!r}")
        names.add(name)
        for episode in discover_episode_dirs(root):
            episodes[f"{name}/{episode.name}"] = episode
    requested = set(include if include is not None else exclude)
    unknown = requested - episodes.keys()
    if unknown:
        raise ValueError(f"unknown source ID(s): {sorted(unknown)}")
    excluded = episodes.keys() - requested if include is not None else requested
    selected = {key: path for key, path in episodes.items() if key not in excluded}
    if not selected:
        raise ValueError("export has no selected episodes")
    entries: dict[Path, str] = {}
    # 同一目录的别名可能让一条示范同时进入训练和验证。
    for source_id, episode in episodes.items():
        resolved = episode.resolve()
        if resolved in entries:
            raise ValueError(f"duplicate Raw directory: {entries[resolved]} and {source_id}")
        entries[resolved] = source_id
    return selected, excluded


def export_zarr(
    input_root, output_path, runtime: RealConfig, *, fields=None, preset=None, include=None, exclude=(), sessions=()
):
    """按所选字段导出 Raw。与部署共用点云参数和桌面标定，其余设备配置不参与离线转换。"""
    target = Path(output_path).expanduser().absolute()
    if os.path.lexists(target):
        raise FileExistsError(target)
    selected, excluded = select_episodes(input_root, sessions=sessions, include=include, exclude=exclude)
    fields = resolve_fields(fields, preset=preset)
    logger.info("Training fields: %s", ", ".join(fields))
    target.parent.mkdir(parents=True, exist_ok=True)
    rejected: list[dict[str, str]] = []
    with TemporaryDirectory(prefix=f".{target.name}.tmp-", dir=target.parent, ignore_cleanup_errors=True) as staging:
        writer = ZarrExporter(Path(staging), fields, runtime)
        for index, (source_id, episode) in enumerate(selected.items(), start=1):
            logger.info("Exporting %d/%d: %s", index, len(selected), source_id)
            try:
                writer.append(source_id, episode)
            except RawDataError as exc:
                if include is not None:
                    raise RawDataError(f"required Raw {source_id}: {exc}") from exc
                rejected.append({"episode": source_id, "reason": str(exc)})
                logger.warning("Rejected Raw %s (%s): %s", source_id, episode, exc)
        if not writer.sources:
            raise ValueError(f"all Raw episodes rejected: {rejected}")
        selection = {"fields": list(fields), "rejected_episodes": rejected, "excluded_episodes": sorted(excluded)}
        segment_count = writer.finish(selection)
        publish(staging, target)

    source_count = len(writer.sources)
    logger.info(
        "Published %s (%d sources, %d segments, %d frames)", target, source_count, segment_count, writer.frame_count
    )
    return {
        "path": str(target),
        "source_count": source_count,
        "source_metadata": writer.sources,
        "episode_count": segment_count,
        "total_frames": writer.frame_count,
        **selection,
    }
