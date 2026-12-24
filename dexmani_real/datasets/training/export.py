"""将 Raw 观测与绝对动作转换为训练用 Zarr。"""

from __future__ import annotations

import logging
import os
from collections import Counter
from dataclasses import KW_ONLY, dataclass
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import TYPE_CHECKING

import numpy as np
import zarr

from dexmani_real.actions import action_metadata, encode_actions
from dexmani_real.datasets.raw import schema
from dexmani_real.datasets.raw.reader import RawEpisodeReader
from dexmani_real.datasets.raw.schema import RawDataError
from dexmani_real.datasets.training import samples, selection, zarr_dataset
from dexmani_real.geometry.sampling import geometry_id
from dexmani_real.kinematics.forward import XArm7Kinematics
from dexmani_real.observations.features import ObservationFeatures
from dexmani_real.observations.processing import object_layout, parse_object_processing
from dexmani_real.utils.io import publish

if TYPE_CHECKING:
    from dexmani_real.configs.real import RealConfig

logger = logging.getLogger(__name__)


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
):
    """将连续的有效示教段写入训练集。

    先冻结字段和留出集，再逐轮对齐并写入临时目录。全部来源审核完成、
    数组与处理参数一致后再发布，防止中途失败留下看似可训练的数据。
    """
    fields = selection.resolve_fields(
        fields, preset=preset, repaired_hoi=repaired_hoi, reviewed_prefixes=reviewed_prefixes
    )
    if supervision not in selection.SUPERVISION_SOURCES:
        raise ValueError(f"unknown supervision mode: {supervision!r}")
    target = Path(output_path).expanduser().absolute()
    if os.path.lexists(target):
        raise FileExistsError(target)
    selected, excluded = selection.select_episodes(input_root, sessions=sessions, include=include, exclude=exclude)
    held_ids = zarr_dataset.holdout_ids(holdout) if holdout is not None else set()
    reviewed_prefixes = dict(reviewed_prefixes or {})
    if reviewed_prefixes.keys() - selected.keys():
        raise ValueError("reviewed prefix refers to an unselected source")
    logger.info("Training fields: %s", ", ".join(fields.names))
    target.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix=f".{target.name}.tmp-", dir=target.parent, ignore_cleanup_errors=True) as staging:
        writer = TrainingZarrWriter(
            Path(staging),
            fields,
            runtime,
            held_ids=held_ids,
            supervision=supervision,
            strict_missing=strict_missing,
            repaired_hoi=repaired_hoi,
        )
        rejected: list[dict[str, str]] = []
        for index, (source_id, episode) in enumerate(selected.items(), start=1):
            logger.info("Exporting %d/%d: %s", index, len(selected), source_id)
            # 显式指定的示教不能静默跳过，以免实际训练集偏离实验清单。
            required = include is not None or source_id in reviewed_prefixes
            try:
                accepted = writer.add_episode(source_id, episode, reviewed_stop=reviewed_prefixes.get(source_id))
            except RawDataError as exc:
                if required:
                    raise RawDataError(f"required Raw {source_id}: {exc}") from exc
                rejected.append({"episode": source_id, "reason": str(exc)})
                logger.warning("Rejected Raw %s (%s): %s", source_id, episode, exc)
                continue
            if not accepted:
                if required:
                    raise ValueError(f"requested source {source_id} is in the holdout")
                excluded.add(source_id)
        if not writer.sources:
            raise ValueError(f"all Raw episodes rejected: {rejected}")
        manifest: dict = {
            "fields": list(fields.names),
            "rejected_episodes": rejected,
            "excluded_episodes": sorted(excluded),
            "strict_missing": writer.strict_missing,
            "reviewed_prefixes": reviewed_prefixes,
        }
        if held_ids:
            manifest["holdout_ids"] = sorted(held_ids)
        if writer.supervision is not None:
            manifest["supervision"] = writer.supervision
        lengths = writer.finish(manifest)
        zarr_dataset.check_training_zarr(staging, fields=fields.names)
        publish(staging, target)

    logger.info("已发布 %s，共 %d 段、%d 帧", target, len(lengths), writer.frame_count)
    return {
        "path": str(target),
        "source_metadata": writer.sources,
        "total_frames": writer.frame_count,
        "segment_lengths": lengths,
        **manifest,
    }


@dataclass(eq=False)
class TrainingZarrWriter:
    """持有这次导出的数组与来源清单。只有整条 Raw 读取、转换和关闭成功才登记段边界。"""

    staging: Path
    fields: selection.TrainingFields
    runtime: RealConfig
    _: KW_ONLY
    held_ids: set[str]
    supervision: str | None
    strict_missing: bool
    repaired_hoi: bool

    def __post_init__(self) -> None:
        self.root: zarr.Group
        self.arrays: dict[str, zarr.Array]
        if not self.fields.actions:
            self.supervision = None
        self.spec = self.fields.observations
        self.observations = ObservationFeatures(self.spec, self.runtime)
        # 使用同一 URDF 和缓冲，但监督的 FK 必须从提交目标单独计算。
        self.action_fk = self.observations.arm_fk
        if "action_ee" in self.fields.actions and self.action_fk is None:
            self.action_fk = XArm7Kinematics()
        self.table_plane = None
        self.episode_ids: set[str] = set()
        self.sources: dict[str, dict] = {}
        self.segments: list[tuple[str, int, int]] = []
        self.frame_count = 0
        self.hoi_layout: dict | None = None

    def add_episode(self, source_id: str, episode: Path, *, reviewed_stop: int | None) -> bool:
        """跳过固定留出集。读完、写完并关闭该 Raw 后才提交来源清单和行偏移。"""
        with RawEpisodeReader(episode, tactile=self.spec.tactile_fields.values()) as reader:
            if reader.episode_id in self.held_ids:
                return False
            source = reader.source_metadata()
            if source["episode_id"] in self.episode_ids:
                raise ValueError(f"duplicate Raw episode identity: {source_id}")
            reasons = selection.select_training_rows(
                reader, source, supervision=self.supervision, reviewed_stop=reviewed_stop
            )
            if self.spec.tactile_fields:
                source["tactile_calibration"] = reader.read_tactile_calibration()
            plane = None
            if self.spec.scene and self.runtime.pointcloud.remove_table:
                plane = reader.table_plane
                if self.sources and plane != self.table_plane:
                    raise RawDataError("inconsistent recorded table calibration")
            hoi, layout = self._hoi_source(reader, source)
            inputs = samples.align_episode(reader, self.spec, self.runtime, reasons, hoi, strict=self.strict_missing)
            if self.sources:
                zarr_dataset.check_compatibility(
                    self.root, self.arrays, inputs.camera, reader.control_hz, reader.task_label
                )
            offset = self._write_batches(reader, inputs, hoi, plane)
            selected = offset - self.frame_count
            keep = inputs.reasons == ""
            source["observation_warning_rows"] = {name: int(mask[keep].sum()) for name, mask in inputs.warned.items()}
            source["rejections"] = dict(Counter(inputs.reasons[~keep].tolist()))
            if not selected:
                raise RawDataError(f"no usable rows after feature conversion {source['rejections']}")
            ranges = reader.selected_ranges(keep)
            if sum(end - start for start, end in ranges) != selected:
                raise RuntimeError("written frame count differs from selected Raw rows")
            if hoi is not None:
                indices = inputs.image_rows[keep]
                # 即使物体静止，改用另一帧也会改变关节插值、触觉和配图。
                aligned = set(self.spec.fields) - {"camera_intrinsic", "camera_extrinsic"}
                source["annotations"] = dict.fromkeys(sorted(aligned), geometry_id(indices, hoi.poses[indices]))

        logger.info(
            "%s 保留 %d/%d 行，%d 段，剔除 %s", source_id, selected, reader.num_ticks, len(ranges), source["rejections"]
        )
        self.frame_count, self.table_plane, self.hoi_layout = offset, plane, layout
        self.segments.extend((source_id, start, end) for start, end in ranges)
        self.sources[source_id] = source
        self.episode_ids.add(source["episode_id"])
        return True

    def _hoi_source(self, reader, source):
        if not self.spec.hoi:
            return None, None
        hoi = None
        if not self.repaired_hoi and "cloud" in reader.datasets:
            settings = reader.parameter("actual_processing", "object_pointcloud")
            if not isinstance(settings, dict):
                raise RawDataError("invalid recorded object_pointcloud settings")
            with schema.raw_input():
                layout, source["hoi"] = parse_object_processing(settings)
        else:
            hoi = reader.read_hoi()
            layout = object_layout(hoi.template)
            source["hoi"] = hoi.tracking
        if self.hoi_layout is not None and layout != self.hoi_layout:
            raise RawDataError("inconsistent HOI object layout")
        if source["hoi"]["repair_gaps"] != self.repaired_hoi:
            raise RawDataError("HOI repair mode mismatch, export repaired annotations separately with --repaired-hoi")
        return hoi, layout

    def _write_batches(self, reader, inputs: samples.AlignedRows, hoi, plane):
        """按候选行数预留容量。写入失败不推进已提交的偏移。"""
        capacity = len(inputs.candidates)
        offset = self.frame_count
        for rows, block in samples.iter_observation_batches(
            reader, inputs, self.observations, plane, hoi=hoi, strict=self.strict_missing
        ):
            if self.fields.actions:
                labels = encode_actions(reader.targets[rows], self.fields.actions, arm_fk=self.action_fk)
                for name, values in labels.items():
                    samples.check_finite(f"canonical {name}", values, rows, error=ValueError)
                block.update(labels)
            if offset == self.frame_count:
                if self.sources:
                    zarr_dataset.resize_arrays(self.arrays, offset + capacity)
                else:
                    self.root, self.arrays = zarr_dataset.create_store(
                        self.staging, block, capacity, inputs.camera, reader.control_hz, reader.task_label
                    )
            for name, values in block.items():
                self.arrays[name][offset : offset + len(rows)] = values
            offset += len(rows)
        return offset

    def _processing_metadata(self):
        rgb_shape = self.arrays["rgb"].shape[1:3] if self.spec.rgb else None
        metadata = self.observations.processing_metadata(self.table_plane, rgb_shape=rgb_shape)
        for name in self.fields.actions:
            metadata[name] = action_metadata(name)
        if self.spec.depth:
            metadata["depth"]["depth_scale_m_per_unit"] = self.root.attrs["depth_scale_m_per_unit"]
        if self.hoi_layout is not None:
            cloud = metadata["object_pointcloud"]
            cloud.update(self.hoi_layout)
            first = next(iter(self.sources))
            for key, value in self.sources[first]["hoi"].items():
                cloud[key] = value
                conflicts = [name for name, source in self.sources.items() if source["hoi"][key] != value]
                if conflicts:
                    raise ValueError(f"HOI {key} differs between {first} and {conflicts}, export separately")
        if self.spec.tactile_fields:
            calibrations = [source["tactile_calibration"] for source in self.sources.values()]
            summary = calibrations[0]
            if any(flags != summary for flags in calibrations):
                summary = {"mixed": True}
                logger.warning("触觉校准条件混用，请核对 source_metadata。")
            for name in self.spec.tactile_fields:
                metadata[name].update(summary)
        return metadata

    def finish(self, manifest):
        # 拒绝示教不推进偏移。下一条从原偏移覆盖，末尾残留统一截掉。
        zarr_dataset.resize_arrays(self.arrays, self.frame_count)
        lengths = [end - start for _, start, end in self.segments]
        self.root.attrs.update(
            **manifest,
            source_episodes=[name for name, _, _ in self.segments],
            source_row_ranges=[[start, end] for _, start, end in self.segments],
            source_metadata=self.sources,
            data_processing=self._processing_metadata(),
        )
        self.root.create_dataset("meta/episode_ends", data=np.cumsum(lengths, dtype=np.int64))
        return lengths
