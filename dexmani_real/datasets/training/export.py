"""将 Raw 观测与绝对动作转换为训练用 Zarr。"""

from __future__ import annotations

import logging
import os
from collections import Counter
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import zarr

from dexmani_real.actions import action_metadata, encode_actions
from dexmani_real.datasets.raw import schema
from dexmani_real.datasets.raw.reader import RawEpisodeReader
from dexmani_real.datasets.raw.schema import RawDataError
from dexmani_real.datasets.training import samples, zarr_dataset
from dexmani_real.geometry.sampling import geometry_id
from dexmani_real.kinematics.forward import XArm7Kinematics
from dexmani_real.observations.features import ObservationFeatures
from dexmani_real.observations.spec import object_layout, parse_object_processing
from dexmani_real.utils.io import publish

logger = logging.getLogger(__name__)


def export_zarr(
    input_root,
    output_path,
    runtime,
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
    target = Path(output_path).expanduser().absolute()
    if os.path.lexists(target):
        raise FileExistsError(target)
    reviewed = dict(reviewed_prefixes or {})
    selected, excluded = zarr_dataset.select_episodes(input_root, sessions=sessions, include=include, exclude=exclude)
    if reviewed.keys() - selected.keys():
        raise ValueError("reviewed prefix refers to an unselected source")
    if supervision not in zarr_dataset.SUPERVISION_SOURCES:
        raise ValueError(f"unknown supervision mode: {supervision!r}")
    layout = zarr_dataset.resolve_fields(fields, preset=preset, repaired_hoi=repaired_hoi, reviewed_prefixes=reviewed)
    held = zarr_dataset.holdout_ids(holdout) if holdout is not None else set()
    manifest: dict = {"fields": list(layout.names), "strict_missing": strict_missing, "reviewed_prefixes": reviewed}
    if held:
        manifest["holdout_ids"] = sorted(held)
    if layout.actions:
        manifest["supervision"] = supervision
    rejected = []
    target.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix=f".{target.name}.tmp-", dir=target.parent, ignore_cleanup_errors=True) as staging:
        writer = TrainingZarrWriter(staging, layout, runtime, manifest, repaired_hoi)
        for name, path in selected.items():
            required = include is not None or name in reviewed
            try:
                if not writer.append(name, path, reviewed.get(name), held):
                    if required:
                        raise ValueError(f"requested source {name} is in the holdout")
                    excluded.add(name)
            except RawDataError as exc:
                if required:
                    raise RawDataError(f"required Raw {name}: {exc}") from exc
                rejected.append({"episode": name, "reason": str(exc)})
                logger.warning("Rejected Raw %s: %s", path, exc)
                writer.rollback()
        manifest.update(rejected_episodes=rejected, excluded_episodes=sorted(excluded))
        lengths = writer.finish()
        root = zarr_dataset.open_real_zarr(staging)
        zarr_dataset.check_training_data(root.get("data"), root.attrs.asdict(), root.get("meta/episode_ends"), layout)
        publish(staging, target)
    logger.info("已发布 %s，共 %d 段、%d 帧", target, len(lengths), writer.count)
    return {
        "path": str(target),
        "source_metadata": writer.sources,
        "total_frames": writer.count,
        "segment_lengths": lengths,
        **manifest,
    }


class TrainingZarrWriter:
    """按 ManiUniCon ReplayBuffer 的数据列和累计段尾布局，分批追加完整模态。"""

    def __init__(self, staging, fields, runtime, manifest, repair):
        self.staging, self.manifest = staging, manifest
        self.actions, self.spec = fields.actions, fields.observations
        self.runtime, self.repair = runtime, repair
        self.features = ObservationFeatures(self.spec, runtime)
        self.fk = self.features.arm_fk
        if "action_ee" in self.actions and self.fk is None:
            self.fk = XArm7Kinematics()
        self.sources: dict[str, dict] = {}
        self.segments: list[tuple[str, int, int]] = []
        self.count = 0
        self.objects = self.plane = None
        self.root = None
        self.arrays: dict[str, zarr.Array] = {}

    def rollback(self):
        if not self.sources:
            self.root = None
            self.arrays.clear()
        for array in self.arrays.values():
            array.resize((self.count, *array.shape[1:]))

    def append(self, name, path, stop, held) -> bool:
        with RawEpisodeReader(path, tactile=self.spec.tactile_fields.values()) as reader:
            if reader.episode_id in held:
                return False
            source, ranges, plane, objects = self._write_batches(reader, stop)
        # Raw 成功关闭、所有列都追加完整后再推进回滚位置。
        count = self.count + sum(end - start for start, end in ranges)
        if any(a.shape[0] != count for a in self.arrays.values()):
            raise RuntimeError("written frame count differs from selected Raw rows")
        self.plane, self.objects = plane, objects
        self.sources[name] = source
        self.segments.extend((name, start, end) for start, end in ranges)
        self.count = count
        logger.info("%s 保留 %s 段，剔除 %s", name, len(ranges), source["rejections"])
        return True

    def _write_batches(self, reader, stop):
        spec = self.spec
        source = reader.source_metadata()
        if any(old["episode_id"] == source["episode_id"] for old in self.sources.values()):
            raise ValueError(f"duplicate Raw episode identity: {reader.path}")
        reasons = zarr_dataset.select_training_rows(
            reader, source, supervision=self.manifest.get("supervision"), reviewed_stop=stop
        )
        if spec.tactile_fields:
            source["tactile_calibration"] = reader.read_tactile_calibration()
        plane = reader.table_plane if spec.scene and self.runtime.pointcloud.remove_table else None
        if self.sources and plane != self.plane:
            raise RawDataError("inconsistent recorded table calibration")
        hoi, objects = self._hoi_source(reader, source)
        inputs = samples.align_episode(reader, spec, self.runtime, reasons, hoi, strict=self.manifest["strict_missing"])
        if self.sources:
            zarr_dataset.check_compatibility(
                self.root, self.arrays, inputs.camera, reader.control_hz, reader.task_label
            )
        for rows, block in samples.iter_observation_batches(reader, inputs, self.features, plane, hoi=hoi):
            if self.actions:
                for name, values in encode_actions(reader.targets[rows], self.actions, arm_fk=self.fk).items():
                    samples.check_finite(f"canonical {name}", values, rows, error=ValueError)
                    block[name] = values
            if self.root is None:
                self.root, self.arrays = zarr_dataset.create_store(self.staging, block, inputs.camera, reader)
            if block.keys() != self.arrays.keys() or any(len(v) != len(rows) for v in block.values()):
                raise ValueError("incomplete feature batch")
            for key, values in block.items():
                self.arrays[key].append(values)
        keep = inputs.reasons == ""
        source["observation_warning_rows"] = {k: int(v[keep].sum()) for k, v in inputs.warned.items()}
        source["rejections"] = dict(Counter(inputs.reasons[~keep].tolist()))
        if not keep.any():
            raise RawDataError(f"no usable rows after feature conversion {source['rejections']}")
        ranges = reader.selected_ranges(keep)
        if hoi is not None:
            indices = inputs.image_rows[keep]
            aligned = set(spec.fields) - {"camera_intrinsic", "camera_extrinsic"}
            source["annotations"] = dict.fromkeys(sorted(aligned), geometry_id(indices, hoi.poses[indices]))
        return source, ranges, plane, objects

    def _hoi_source(self, reader, source):
        if not self.spec.hoi:
            return None, None
        hoi = None
        if not self.repair and "cloud" in reader.datasets:
            settings = reader.parameter("actual_processing", "object_pointcloud")
            if not isinstance(settings, dict):
                raise RawDataError("invalid recorded object_pointcloud settings")
            with schema.raw_input():
                layout, source["hoi"] = parse_object_processing(settings)
        else:
            hoi = reader.read_hoi()
            layout = object_layout(hoi.template)
            source["hoi"] = hoi.tracking
        if self.objects is not None and layout != self.objects:
            raise RawDataError("inconsistent HOI object layout")
        if source["hoi"]["repair_gaps"] != self.repair:
            raise RawDataError("HOI repair mode mismatch, export repaired annotations separately with --repaired-hoi")
        return hoi, layout

    def finish(self):
        root = self.root
        if root is None:
            raise ValueError(f"no Raw sources left after selection: {self.manifest['rejected_episodes']}")
        size = self.arrays["rgb"].shape[1:3] if self.spec.rgb else None
        meta = self.features.processing_metadata(self.plane, rgb_shape=size)
        meta.update({k: action_metadata(k) for k in self.actions})
        if self.spec.depth:
            meta["depth"]["depth_scale_m_per_unit"] = root.attrs["depth_scale_m_per_unit"]
        first = next(iter(self.sources.values()))
        if self.objects is not None:
            if any(s["hoi"] != first["hoi"] for s in self.sources.values()):
                raise ValueError("inconsistent HOI processing, export separately")
            meta["object_pointcloud"].update(self.objects | first["hoi"])
        if self.spec.tactile_fields:
            flags = first["tactile_calibration"]
            if any(s["tactile_calibration"] != flags for s in self.sources.values()):
                flags = {"mixed": True}
                logger.warning("触觉校准条件混用，请核对 source_metadata。")
            for key in self.spec.tactile_fields:
                meta[key].update(flags)
        lengths = [end - start for _, start, end in self.segments]
        root.attrs.update(
            **self.manifest,
            source_episodes=[name for name, _, _ in self.segments],
            source_row_ranges=[[start, end] for _, start, end in self.segments],
            source_metadata=self.sources,
            data_processing=meta,
        )
        root.create_dataset("meta/episode_ends", data=np.cumsum(lengths, dtype=np.int64))
        return lengths
