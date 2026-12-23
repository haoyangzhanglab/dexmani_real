"""将 Raw 观测与绝对动作转换为训练用 Zarr。"""

import logging
import math
import os
from collections import Counter
from dataclasses import KW_ONLY, InitVar, dataclass
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import zarr

from dexmani_real.configs.real import RealConfig
from dexmani_real.dataprocess import SUPERVISION_SOURCES, conversion
from dexmani_real.geometry import robot_model
from dexmani_real.perception.features import ACTION_FIELDS, ACTION_SEMANTICS, FEATURE_FIELDS, RobotFeatures
from dexmani_real.perception.hoi import geometry_id, object_layout
from dexmani_real.storage import schema
from dexmani_real.storage.episode_manager import discover_episode_dirs
from dexmani_real.storage.hdf5_reader import RawReader
from dexmani_real.storage.schema import RawDataError
from dexmani_real.utils.io import publish
from dexmani_real.utils.timing import same_control_period
from dexmani_real.utils.validation import positive_number

CANONICAL_FORMAT = "dexmani.real.canonical"
logger = logging.getLogger(__name__)
STORAGE_CHUNK_BYTES = 1024 * 1024
STORAGE_CHUNK_MAX_ROWS = 128
HOI_TRACKING_FIELDS = ("tracking_config", "hold_max_age_s", "repair_gaps")

JOINT_FIELDS = ("joint_state", "point_cloud", "action")
SEMANTIC_FIELDS = (*JOINT_FIELDS, "rgb", "camera_intrinsic", "camera_extrinsic")
FIELD_PRESETS = {
    "dp": ("joint_state", "rgb", "action"),
    "dp3": JOINT_FIELDS,
    "maniflow": JOINT_FIELDS,
    "flowmatch": SEMANTIC_FIELDS,
    "sat": SEMANTIC_FIELDS,
    "dqrise": SEMANTIC_FIELDS,
    "cordvip": ("joint_state", "hand_pointcloud", "object_pointcloud", "action"),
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


@dataclass(eq=False)
class ZarrExporter:
    """持有这次导出的数组与来源清单。只有整条 Raw 读取、转换和关闭成功才登记段边界。"""

    staging: Path
    fields: InitVar[tuple[str, ...]]
    runtime: RealConfig
    _: KW_ONLY
    supervision: str
    reviewed_prefixes: dict[str, int]
    strict_missing: bool
    repaired_hoi: bool

    def __post_init__(self, fields):
        runtime = self.runtime
        if "point_cloud" in fields:
            runtime.pointcloud.validate()
        self.features = RobotFeatures(fields, runtime.hand_num_points)
        self.table_plane = None
        self.episode_ids: set[str] = set()
        self.sources: dict[str, dict] = {}
        self.segments: list[tuple[str, int, int]] = []
        if "camera" in self.features.streams:
            positive_number("camera.max_frame_age_s", runtime.camera.max_frame_age_s)
        if self.features.tactile_fields:
            positive_number("hand.tactile_max_age_s", runtime.hand.tactile_max_age_s)
        if self.features.hoi:
            positive_number("execution.hoi_max_age_s", runtime.execution.hoi_max_age_s)
        self.frame_count = 0
        self.hoi_layout: dict | None = None

    def _reviewed_stop(self, source_id, source, length):
        stop = self.reviewed_prefixes.get(source_id)
        if issue := schema.interruption_reason(source):
            if stop is None:
                raise RawDataError(f"{issue}. Review the complete prefix before selecting it")
            if not 0 < stop <= length:
                raise ValueError("reviewed prefix must end within the recording")
            if source["has_submission_failure_report"] and stop > source["failure_tick"]:
                raise RawDataError("reviewed prefix crosses a failed submission")
            return stop
        if stop is not None:
            raise ValueError(f"{source_id}: reviewed prefix requires an interrupted recording")
        return length

    def _select_rows(self, reader, source_id, source):
        collection = source["collection_source"]
        dagger = collection == "dagger_intervention"
        # 只导观测时仅 DAgger 需要按控制者过滤，固定保留专家的新目标。
        owner = None
        if self.features.has_actions:
            owner = SUPERVISION_SOURCES[self.supervision].get(collection)
            if owner is None:
                raise RawDataError(f"{collection} is outside --supervision {self.supervision}")
        elif dagger:
            owner = SUPERVISION_SOURCES["human"][collection]
        stop = self._reviewed_stop(source_id, source, reader.num_ticks)
        if owner is None:
            reasons = np.full(reader.num_ticks, "", "U48")
        else:
            reasons = reader.rejection.copy()
            reasons[reader.replayable & (reader.actions["kind"] == b"resend")] = "resend"
            reasons[(reasons == "") & (reader.actions["source"] != owner)] = "other_owner"
        reasons[stop:] = "outside_prefix"
        source["raw_ticks"] = reader.num_ticks
        if dagger:
            source["expert_ratio"] = float(np.mean(reasons == ""))
            logger.info("人工确认新动作占整轮 %.1f%%", 100 * source["expert_ratio"])
        return reasons

    def _hoi_source(self, reader, source):
        if not self.features.hoi:
            return None, None
        hoi = None
        if not self.repaired_hoi and "cloud" in reader.datasets:
            settings = reader.parameter("actual_processing", "object_pointcloud")
            if not isinstance(settings, dict) or not settings:
                raise RawDataError("invalid recorded object_pointcloud settings")
            with schema.raw_input():
                layout = {k: settings[k] for k in ("object_names", "template_id")}
                source["hoi"] = {k: settings[k] for k in HOI_TRACKING_FIELDS}
        else:
            hoi = reader.read_hoi()
            layout = object_layout(hoi.template)
            source["hoi"] = hoi.tracking
        if self.hoi_layout is not None and layout != self.hoi_layout:
            raise RawDataError("inconsistent HOI object layout")
        if bool(source["hoi"]["repair_gaps"]) != self.repaired_hoi:
            raise RawDataError("HOI repair mode mismatch, export repaired annotations separately with --repaired-hoi")
        return hoi, layout

    def _write_batches(self, reader, inputs: conversion.AlignedRows, hoi, plane):
        """按候选行数预留容量。写入失败不推进已提交的偏移。"""
        capacity = len(inputs.candidates)
        offset = self.frame_count
        for rows, block in conversion.feature_batches(
            reader, inputs, self.features, self.runtime.pointcloud, plane, hoi=hoi, strict=self.strict_missing
        ):
            if offset == self.frame_count:
                if self.sources:
                    self._resize(offset + capacity)
                else:
                    self._create_store(block, capacity, inputs.camera, reader.control_hz, reader.task_label)
            for name, values in block.items():
                self.arrays[name][offset : offset + len(rows)] = values
            offset += len(rows)
        return offset

    def append(self, source_id: str, episode: Path, held_ids: set[str]) -> bool:
        """跳过固定留出集。读完、写完并关闭该 Raw 后才提交来源清单和行偏移。"""
        with RawReader(episode) as reader:
            if reader.meta.get("episode_id") in held_ids:
                return False
            task, hz = reader.task_label, reader.control_hz
            source = reader.source_metadata()
            if source["episode_id"] in self.episode_ids:
                raise ValueError(f"duplicate Raw episode identity: {source_id}")
            reasons = self._select_rows(reader, source_id, source)
            if self.features.tactile_fields:
                source["tactile_calibration"] = reader.read_tactile_calibration()
            plane = None
            if self.features.scene and self.runtime.pointcloud.remove_table:
                plane = reader.parameters.get("table_plane_abcd")
                if plane is None or (self.sources and plane != self.table_plane):
                    raise RawDataError("missing or inconsistent recorded table calibration")
            hoi, layout = self._hoi_source(reader, source)
            inputs = conversion.read_inputs(
                reader, self.features, self.runtime, reasons, hoi, strict=self.strict_missing
            )
            if self.sources:
                self._check_compatibility(inputs.camera, hz, task)
            offset = self._write_batches(reader, inputs, hoi, plane)
            selected = offset - self.frame_count
            keep = reasons == ""
            source["rejections"] = dict(Counter(reasons[~keep].tolist()))
            if not selected:
                raise RawDataError(f"no usable rows after feature conversion {source['rejections']}")
            ranges = reader.selected_ranges(keep)
            if hoi is not None:
                indices = inputs.image_rows[keep]
                # 即使物体静止，改用另一帧也会改变关节插值、触觉和配图。
                aligned = set(self.features.fields) - {*ACTION_FIELDS, "camera_intrinsic", "camera_extrinsic"}
                source["annotations"] = dict.fromkeys(sorted(aligned), geometry_id(indices, hoi.poses[indices]))

        logger.info(
            "%s 保留 %d/%d 行，%d 段，剔除 %s", source_id, selected, reader.num_ticks, len(ranges), source["rejections"]
        )
        self.frame_count, self.table_plane, self.hoi_layout = offset, plane, layout
        self.segments.extend((source_id, start, end) for start, end in ranges)
        self.sources[source_id] = source
        self.episode_ids.add(source["episode_id"])
        return True

    def _check_compatibility(self, camera, hz, task_label):
        """读取大数组前排除任务、周期、深度尺度或分辨率不一致的 Raw。"""
        attrs = self.root.attrs
        if task_label != attrs["task_name"] or not same_control_period(1 / hz, attrs["dt"]):
            raise RawDataError("task_label or dt mismatch")
        if self.features.depth and not math.isclose(
            camera.require_depth().scale_m, attrs["depth_scale_m_per_unit"], rel_tol=1e-6
        ):
            raise RawDataError("depth_scale_m_per_unit must be uniform")
        for name in self.arrays.keys() & {"rgb", "depth"}:
            if self.arrays[name].shape[1:3] != (camera.color.height, camera.color.width):
                raise RawDataError(f"inconsistent {name} shape")

    def _create_store(self, block, length, camera, control_hz, task_name):
        """直接使用首批特征的形状和类型，按时间轴分块。"""
        root = self.root = zarr.group(store=zarr.DirectoryStore(str(self.staging)), overwrite=True)
        attrs = {"format": CANONICAL_FORMAT, "dt": 1.0 / control_hz, "task_name": task_name, "action_space": "joint"}
        if self.features.has_actions:
            attrs.update(
                observation_timing="before_action", action_semantics="submitted_joint_target", **ACTION_SEMANTICS
            )
        if "fingertip_xyz" in self.features.fields:
            attrs["fingertip_link_names"] = list(robot_model.XHAND_FINGERTIP_LINK_NAMES)
        if self.features.rgb or self.features.depth:
            attrs["image_geometry"] = "pinhole"
        if self.features.depth:
            attrs["depth_scale_m_per_unit"] = camera.require_depth().scale_m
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
        rgb_shape = self.arrays["rgb"].shape[1:3] if self.features.rgb else None
        metadata = self.features.processing_metadata(self.runtime, self.table_plane, rgb_shape=rgb_shape)
        if self.hoi_layout is not None:
            cloud = metadata["object_pointcloud"]
            cloud.update(self.hoi_layout)
            for key in HOI_TRACKING_FIELDS:
                values = [source["hoi"][key] for source in self.sources.values()]
                cloud[key] = values[0] if all(value == values[0] for value in values) else None
                if cloud[key] is None:
                    logger.warning("HOI %s 混用，请核对 source_metadata。", key)
        if self.features.tactile_fields:
            calibrations = [source["tactile_calibration"] for source in self.sources.values()]
            summary = calibrations[0]
            if any(flags != summary for flags in calibrations):
                summary = {"mixed": True}
                logger.warning("触觉校准条件混用，请核对 source_metadata。")
            for name in self.features.tactile_fields:
                metadata[name].update(summary)
        return metadata

    def finish(self, selection):
        # 拒绝示教不推进偏移。下一条从原偏移覆盖，末尾残留统一截掉。
        self._resize(self.frame_count)
        lengths = [end - start for _, start, end in self.segments]
        self.root.attrs.update(
            **selection,
            source_episodes=[name for name, _, _ in self.segments],
            source_row_ranges=[[start, end] for _, start, end in self.segments],
            source_metadata=self.sources,
            data_processing=self._processing_metadata(),
        )
        self.root.create_dataset("meta/episode_ends", data=np.cumsum(lengths, dtype=np.int64))
        return lengths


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
    # 仅排除一个别名也会把留出示范带回训练集。两个别名都没选时无影响。
    for source_id, episode in episodes.items():
        resolved = episode.resolve()
        other = entries.get(resolved)
        if other is not None and (source_id in selected or other in selected):
            raise ValueError(f"duplicate Raw directory: {other} and {source_id}")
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
    reviewed_prefixes=None,
    strict_missing=False,
    repaired_hoi=False,
    holdout=None,
    min_window_frames=None,
):
    """按所选字段导出 Raw。与部署共用点云参数、桌面标定和各视觉来源的时效。"""
    if min_window_frames is not None and min_window_frames < 1:
        raise ValueError("--min-window-frames must be positive")
    target = Path(output_path).expanduser().absolute()
    if os.path.lexists(target):
        raise FileExistsError(target)
    selected, excluded = select_episodes(input_root, sessions=sessions, include=include, exclude=exclude)
    held_ids = set()
    if holdout is not None:
        attrs = zarr.open_group(str(Path(holdout).expanduser()), mode="r").attrs
        held_ids = {item["episode_id"] for item in attrs["source_metadata"].values()}
        if not held_ids:
            raise ValueError("empty holdout")
    reviewed_prefixes = dict(reviewed_prefixes or {})
    if reviewed_prefixes.keys() - selected.keys():
        raise ValueError("reviewed prefix refers to an unselected source")
    fields = resolve_fields(fields, preset=preset)
    if repaired_hoi and "object_pointcloud" not in fields:
        raise ValueError("--repaired-hoi requires object_pointcloud")
    if reviewed_prefixes and repaired_hoi:
        raise ValueError("--repaired-hoi can use frames outside --reviewed-prefix")
    if supervision not in SUPERVISION_SOURCES:
        raise ValueError(f"unknown supervision mode: {supervision!r}")
    logger.info("Training fields: %s", ", ".join(fields))
    target.parent.mkdir(parents=True, exist_ok=True)
    rejected: list[dict[str, str]] = []
    with TemporaryDirectory(prefix=f".{target.name}.tmp-", dir=target.parent, ignore_cleanup_errors=True) as staging:
        writer = ZarrExporter(
            Path(staging),
            fields,
            runtime,
            supervision=supervision,
            reviewed_prefixes=reviewed_prefixes,
            strict_missing=strict_missing,
            repaired_hoi=repaired_hoi,
        )
        for index, (source_id, episode) in enumerate(selected.items(), start=1):
            logger.info("Exporting %d/%d: %s", index, len(selected), source_id)
            required = include is not None or source_id in reviewed_prefixes
            try:
                if not writer.append(source_id, episode, held_ids):
                    if required:
                        raise ValueError(f"requested source {source_id} is in the holdout")
                    excluded.add(source_id)
            except RawDataError as exc:
                if required:
                    raise RawDataError(f"required Raw {source_id}: {exc}") from exc
                rejected.append({"episode": source_id, "reason": str(exc)})
                logger.warning("Rejected Raw %s (%s): %s", source_id, episode, exc)
        if not writer.sources:
            raise ValueError(f"all Raw episodes rejected: {rejected}")
        selection: dict = {"fields": list(fields), "rejected_episodes": rejected, "excluded_episodes": sorted(excluded)}
        selection.update(strict_missing=strict_missing, reviewed_prefixes=reviewed_prefixes)
        if held_ids:
            selection["holdout_ids"] = sorted(held_ids)
        if writer.features.has_actions:
            selection["supervision"] = supervision
        lengths = writer.finish(selection)
        publish(staging, target)

    report: dict = {"segment_lengths": lengths}
    logger.info("分段长度分布（帧数 → 段数）%s", dict(sorted(Counter(lengths).items())))
    if min_window_frames is not None:
        count = sum(max(0, n - min_window_frames + 1) for n in lengths)
        report["window_count"] = count
        logger.info("段内连续 %d 帧的窗口共 %d 个，短段仍保留", min_window_frames, count)
    logger.info("Published %s (%d frames)", target, writer.frame_count)
    return {
        "path": str(target),
        "source_metadata": writer.sources,
        "total_frames": writer.frame_count,
        **report,
        **selection,
    }
