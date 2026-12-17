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
from dexmani_real.utils.timing import same_control_period

CANONICAL_FORMAT = "dexmani.real.canonical"
logger = logging.getLogger(__name__)
STORAGE_CHUNK_BYTES = 1024 * 1024
STORAGE_CHUNK_MAX_ROWS = 128

JOINT_FIELDS = ("joint_state", "point_cloud", "action")
SUPERVISION_SOURCES = {"human": ("teleop", "dagger_intervention"), "policy": ("policy_rollout",)}
SUPERVISION_MODES = (*SUPERVISION_SOURCES, "all")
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


def selected_ranges(segments, keep):
    """只在原段内切分。剔除中间一行不能让前后两拍变成相邻示范。"""
    ranges = []
    for start, end in segments:
        edges = np.flatnonzero(np.diff(keep[start:end], prepend=False, append=False))
        ranges.extend((start + edges.reshape(-1, 2)).tolist())
    return ranges


def normal_ending(source) -> bool:
    return (
        source["termination_reason"] in schema.NORMAL_ENDINGS
        and source["final_termination_reason"] in schema.NORMAL_ENDINGS
        and not source["recording_truncated_reason"]
        and not source["has_submission_failure_report"]
    )


def supervision_mask(source, events, mode: str, *, allow_interrupted: bool):
    """筛选监督，不把操作员停止、到时或文件发布当作任务成功。"""
    if mode == "all":
        return np.ones(len(events.rows), dtype=bool)
    if source["collection_source"] not in SUPERVISION_SOURCES[mode]:
        raise RawDataError(f"{source['collection_source']} is outside --supervision {mode}")
    if not allow_interrupted and not normal_ending(source):
        raise RawDataError(
            f"interrupted or unverified Raw (file={source['termination_reason']}, "
            f"final={source['final_termination_reason']}, truncated={source['recording_truncated_reason']}, "
            f"submission_failure={source['has_submission_failure_report']}). Review before --allow-interrupted"
        )
    keep = (events.rows["kind"] == b"new") & ~events.overcurrent & (events.arm_taken_ns != 0)
    if not keep.any():
        raise RawDataError(f"no usable new actions {source['action_counts']}. Inspect with --supervision all")
    return keep


class ZarrExporter:
    """持有这次导出的数组与来源清单。只有整条 Raw 读取、转换和关闭成功才登记段边界。"""

    def __init__(self, staging: Path, fields, runtime: RealConfig, *, supervision: str, allow_interrupted: bool):
        self.staging = staging
        self.pointcloud = runtime.pointcloud
        self.table_plane = None
        if "point_cloud" in fields:
            self.pointcloud.validate()
            self.table_plane = runtime.load_pointcloud_plane()
        self.features = RobotFeatures(fields, runtime.hand_num_points)
        self.columns, self.clocks = conversion.input_columns(self.features)
        self.sources: dict[str, dict] = {}
        self.segments: list[tuple[str, int, int]] = []
        self.supervision = supervision
        self.allow_interrupted = allow_interrupted
        self.frame_count = 0
        self.calibrations: dict[str, dict] = {}
        self.hoi_template: dict[str, np.ndarray] | None = None

    def append(self, source_id: str, episode: Path):
        """读完、写完并关闭该 Raw 后才提交来源清单和行偏移。"""
        with RawReader(episode) as reader:
            with schema.raw_input():
                task = reader.task_label
                hz = reader.control_hz
                source = reader.source_metadata()
                timing = reader.read_timing()
                if self.features.has_actions:
                    events = reader.read_action_events(timing)
                    source["action_counts"] = events.counts()
                    keep = supervision_mask(source, events, self.supervision, allow_interrupted=self.allow_interrupted)
                    targets, submitted = reader.read_actions(timing)
                else:
                    keep = np.ones(len(timing), dtype=bool)
                reader.check_source_clocks(timing, self.clocks, keep=keep)
                ranges = selected_ranges(reader.segments, keep)
                selected = int(keep.sum())
                camera, columns = conversion.read_camera_inputs(reader, self.features.fields)
                if self.sources:
                    self._check_compatibility(camera, hz, task)
                columns.update({name: reader[key] for name, key in self.columns.items()})
                if self.features.has_actions:
                    columns["targets"] = conversion.held_targets(targets, submitted, reader.segment_starts, keep)
                calibration = reader.read_tactile_calibration() if self.features.tactile_fields else None
                template = None
                if "object_pointcloud" in self.features.fields:
                    annotations = reader.read_hoi(timing, expected_template=self.hoi_template)
                    template = annotations.template
                    missing = keep & ~annotations.complete
                    if missing.any():
                        raise RawDataError(f"HOI contains invalid rows: first at {missing.argmax()}")
                    columns["object_pose_camera"] = annotations.poses
                    source["hoi"] = annotations.tracking

            batches = conversion.feature_batches(
                reader,
                timing,
                columns,
                camera,
                self.features,
                self.pointcloud,
                self.table_plane,
                keep=keep,
                hoi_template=template,
            )
            offset = self.frame_count
            for count, block in batches:
                if offset == self.frame_count:
                    if not self.sources:
                        self._create_store(block, selected, camera, hz, task)
                    else:
                        self._resize(offset + selected)
                for name, values in block.items():
                    self.arrays[name][offset : offset + count] = values
                offset += count

        if self.features.has_actions:
            rows = slice(self.frame_count, offset)
            self.arrays["action_events"][rows] = events.rows[keep]
            self.arrays["action_submitted"][rows] = submitted[keep]
            self.arrays["action_arm_taken_ns"][rows] = events.arm_taken_ns[keep]
            source["complete_submissions"] = int(submitted.sum())
            logger.info(
                "%s 保留 %d/%d 行，%d 段，动作统计 %s",
                source_id,
                selected,
                len(timing),
                len(ranges),
                source["action_counts"],
            )
        self.frame_count = offset
        self.segments.extend((source_id, start, end) for start, end in ranges)
        source["selected_rows"] = selected
        self.sources[source_id] = source
        if self.hoi_template is None:
            self.hoi_template = template
        if calibration is not None:
            self.calibrations[source_id] = calibration
        if not normal_ending(source):
            logger.warning(
                "已纳入 %s，文件结束原因 %s，最终结果 %s，录制截断 %s，提交故障报告 %s",
                source_id,
                source["termination_reason"],
                source["final_termination_reason"],
                source["recording_truncated_reason"],
                source["has_submission_failure_report"],
            )

    def _check_compatibility(self, camera, hz, task_label):
        """读取大数组前排除任务、周期、深度尺度或分辨率不一致的 Raw。"""
        attrs = self.root.attrs
        if task_label != attrs["task_name"] or not same_control_period(1 / hz, attrs["dt"]):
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
        meta = root.create_group("meta")
        self.arrays = {}
        if self.features.has_actions:
            # 与特征共用行偏移和回滚逻辑，避免在内存中累积所有示教的事件。
            for name, dtype in (
                ("action_events", schema.ACTION_EVENT_DTYPE),
                ("action_submitted", np.bool_),
                ("action_arm_taken_ns", np.int64),
            ):
                self.arrays[name] = meta.create_dataset(
                    name, shape=(length,), dtype=dtype, chunks=(STORAGE_CHUNK_MAX_ROWS,)
                )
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
        lengths = [end - start for _, start, end in self.segments]
        source_attrs: dict = {
            "source_episodes": [name for name, _, _ in self.segments],
            "source_row_ranges": [[start, end] for _, start, end in self.segments],
            "source_metadata": self.sources,
        }
        if self.calibrations:
            source_attrs.update(
                tactile_scale_divisor=feedback.TACTILE_SCALE_DIVISOR, source_tactile_calibration=self.calibrations
            )
        self.root.attrs.update(**selection, **source_attrs, data_processing=self._processing_metadata())
        self.root["meta"].create_dataset("episode_ends", data=np.cumsum(lengths, dtype=np.int64))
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
    for source_id, episode in selected.items():
        resolved = episode.resolve()
        if resolved in entries:
            raise ValueError(f"duplicate Raw directory: {entries[resolved]} and {source_id}")
        entries[resolved] = source_id
    return selected, excluded


def export_zarr(
    input_root,
    output_path,
    runtime: RealConfig,
    *,
    fields=None,
    preset=None,
    include=None,
    exclude=(),
    sessions=(),
    supervision="human",
    allow_interrupted=False,
):
    """按所选字段导出 Raw。与部署共用点云参数和桌面标定，其余设备配置不参与离线转换。"""
    target = Path(output_path).expanduser().absolute()
    if os.path.lexists(target):
        raise FileExistsError(target)
    selected, excluded = select_episodes(input_root, sessions=sessions, include=include, exclude=exclude)
    fields = resolve_fields(fields, preset=preset)
    if supervision not in SUPERVISION_MODES:
        raise ValueError(f"unknown supervision mode: {supervision!r}")
    logger.info("Training fields: %s", ", ".join(fields))
    target.parent.mkdir(parents=True, exist_ok=True)
    rejected: list[dict[str, str]] = []
    with TemporaryDirectory(prefix=f".{target.name}.tmp-", dir=target.parent, ignore_cleanup_errors=True) as staging:
        writer = ZarrExporter(
            Path(staging), fields, runtime, supervision=supervision, allow_interrupted=allow_interrupted
        )
        if writer.features.has_actions and supervision == "all":
            logger.warning("诊断导出保留全部来源与动作行，包括等待、重发、告警和未核实的轮次。")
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
        if writer.features.has_actions:
            selection.update(supervision=supervision, allow_interrupted=allow_interrupted or supervision == "all")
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
