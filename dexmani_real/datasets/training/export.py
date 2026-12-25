import os
from collections import Counter
from pathlib import Path
from tempfile import TemporaryDirectory
import numpy as np
import zarr
from more_itertools import all_equal
from dexmani_real.actions import ACTION_FIELDS, action_metadata
from dexmani_real.datasets.raw import schema
from dexmani_real.datasets.raw.actions import row_ranges
from dexmani_real.datasets.raw.reader import RawEpisodeReader
from dexmani_real.datasets.raw.schema import RawDataError, require_raw
from dexmani_real.datasets.training import samples, zarr_dataset
from dexmani_real.geometry.sampling import geometry_id
from dexmani_real.kinematics.forward import XArm7Kinematics
from dexmani_real.observations.features import ObservationFeatures
from dexmani_real.observations.spec import ObservationSpec, object_layout, parse_object_processing
from dexmani_real.utils import logger, reject_if, require
from dexmani_real.utils.io import publish

def export_zarr(input_root, output_path, runtime, *, fields, supervision="human", holdout=None, sessions=(), include=None,
                reviewed_prefixes=None, repaired_hoi=False):
    reviewed = reviewed_prefixes or {}
    target = Path(output_path).expanduser().absolute()
    reject_if(os.path.lexists(target), target, FileExistsError)
    selected, excluded = zarr_dataset.select_episodes(input_root, sessions=sessions, include=include)
    require(not reviewed.keys() - selected.keys(), "reviewed prefix refers to an unselected source")
    require(supervision in zarr_dataset.SUPERVISION_SOURCES, f"unknown supervision mode: {supervision!r}")
    fields = zarr_dataset.resolve_fields(fields, repaired_hoi=repaired_hoi, reviewed_prefixes=reviewed)
    held = zarr_dataset.holdout_ids(holdout) if holdout is not None else set()
    actions = tuple(k for k in ACTION_FIELDS if k in fields)
    spec = ObservationSpec(tuple(k for k in fields if k not in ACTION_FIELDS))
    manifest: dict = {"fields": list(fields), "reviewed_prefixes": reviewed}
    if actions:
        manifest["supervision"] = supervision
    if held:
        manifest["holdout_ids"] = sorted(held)
    rejected = []
    target.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix=f".{target.name}.tmp-", dir=target.parent, ignore_cleanup_errors=True) as staging:
        writer = TrainingZarrWriter(staging, ObservationFeatures(spec, runtime), actions, repaired_hoi)
        ids = set()
        for name, path in selected.items():
            required = include is not None or name in reviewed
            try:
                with RawEpisodeReader(path, tactile=spec.tactile_fields.values()) as reader:
                    if reader.episode_id in held:
                        require(not required, f"requested source {name} is in the holdout")
                        excluded.add(name)
                        continue
                    reject_if(reader.episode_id in ids, f"duplicate Raw episode identity: {path}")
                    source, ranges = writer.append(reader, reviewed.get(name), manifest.get("supervision"))
                ids.add(reader.episode_id)
                writer.sources[name] = source
                writer.segments.extend((name, start, end) for start, end in ranges)
                logger.info("%s 保留 %s 段，剔除 %s", name, len(ranges), source["rejections"])
            except RawDataError as exc:
                if required:
                    raise RawDataError(f"required Raw {name}: {exc}") from exc
                rejected.append({"episode": name, "reason": str(exc)})
                logger.warning("Rejected Raw %s: %s", path, exc)
                writer.rollback()
        manifest.update(rejected_episodes=rejected, excluded_episodes=sorted(excluded))
        lengths = writer.finish(manifest)
        publish(staging, target)
    total = sum(lengths)
    logger.info("已发布 %s，共 %d 段、%d 帧", target, len(lengths), total)
    return dict(manifest, path=str(target), total_frames=total, segment_lengths=lengths)

class TrainingZarrWriter:
    """ManiUniCon ReplayBuffer 的追加与回退。Raw 关闭后提交段边界，中途失败回到上个完整段。"""
    def __init__(self, staging, features, actions, repair):
        self.staging, self.features = staging, features
        self.actions, self.repair = actions, repair
        self.fk = features.arm_fk
        if "action_ee" in self.actions and self.fk is None:
            self.fk = XArm7Kinematics()
        self.sources: dict[str, dict] = {}
        self.segments: list[tuple[str, int, int]] = []
        self.objects = self.plane = None
        self.root = None
        self.arrays: dict[str, zarr.Array] = {}

    def rollback(self):
        count = sum(b - a for _, a, b in self.segments)
        if not count:
            self.root, self.plane, self.objects, self.arrays = None, None, None, {}
        for column in self.arrays.values():
            if len(column) != count:
                column.resize((count, *column.shape[1:]))

    def append(self, reader, stop, supervision):
        spec, source = self.features.spec, reader.source_metadata()
        reasons = zarr_dataset.select_training_rows(reader, source, supervision=supervision, reviewed_stop=stop)
        if spec.tactile_fields:
            source["tactile_calibration"] = reader.read_tactile_calibration()
        plane = reader.table_plane if spec.scene and self.features.runtime.pointcloud.remove_table else None
        require_raw(not self.sources or plane == self.plane, "inconsistent recorded table calibration")
        hoi, objects = self._hoi_source(reader, source)
        inputs = samples.align_episode(reader, self.features, reasons, hoi)
        if self.sources:
            zarr_dataset.check_episode_layout(self.root, self.arrays, inputs.camera, reader)
        if inputs.camera:
            self.features.configure_camera(inputs.camera, plane)
        for rows, images in samples.frame_batches(inputs):
            block = samples.feature_batch(inputs, rows, images, actions=self.actions, arm_fk=self.fk)
            if self.root is None:
                self.root, self.arrays = zarr_dataset.create_store(self.staging, block, inputs.camera, reader)
            for key, values in block.items():
                self.arrays[key].append(values)
        keep = inputs.reasons == ""
        source["rejections"] = dict(Counter(inputs.reasons[~keep].tolist()))
        if not keep.any():
            raise RawDataError(f"no usable rows after feature conversion {source['rejections']}")
        ranges = row_ranges(keep, breaks=reader.boundaries.breaks)
        if hoi is not None:
            indices = inputs.image_rows[keep]
            aligned = set(spec.fields) - {"camera_intrinsic", "camera_extrinsic"}
            source["annotations"] = dict.fromkeys(sorted(aligned), geometry_id(indices, hoi.poses[indices]))
        self.plane, self.objects = plane, objects
        return source, ranges

    def _hoi_source(self, reader, source):
        if not self.features.spec.hoi:
            return None, None
        hoi = None
        if not self.repair and "cloud" in reader.datasets:
            settings = reader.parameter("actual_processing", "object_pointcloud")
            require_raw(isinstance(settings, dict), "invalid recorded object_pointcloud settings")
            with schema.raw_input():
                layout, source["hoi"] = parse_object_processing(settings)
        else:
            hoi = reader.read_hoi()
            layout = object_layout(hoi.template)
            source["hoi"] = hoi.tracking
        require_raw(self.objects is None or layout == self.objects, "inconsistent HOI object layout")
        reject_if(source["hoi"]["repair_gaps"] != self.repair, "HOI repair mode mismatch", RawDataError)
        return hoi, layout

    def finish(self, manifest):
        root, spec = self.root, self.features.spec
        if root is None:
            raise ValueError(f"no Raw sources left after selection: {manifest['rejected_episodes']}")
        size = self.arrays["rgb"].shape[1:3] if spec.rgb else None
        meta = self.features.processing_metadata(self.plane, rgb_shape=size)
        meta.update({k: action_metadata(k) for k in self.actions})
        if spec.depth:
            meta["depth"]["depth_scale_m_per_unit"] = root.attrs["depth_scale_m_per_unit"]
        first = next(iter(self.sources.values()))
        if self.objects is not None:
            require(all_equal(s["hoi"] for s in self.sources.values()), "inconsistent HOI processing, export separately")
            meta["object_pointcloud"].update(self.objects | first["hoi"])
        if spec.tactile_fields:
            flags = first["tactile_calibration"]
            if not all_equal(s["tactile_calibration"] for s in self.sources.values()):
                flags = {"mixed": True}
                logger.warning("触觉校准条件混用，请核对 source_metadata。")
            for key in spec.tactile_fields:
                meta[key].update(flags)
        lengths = [end - start for _, start, end in self.segments]
        count = sum(lengths)
        require(self.arrays.keys() == set(manifest["fields"]), "incomplete Zarr columns", RuntimeError)
        require(all(len(c) == count for c in self.arrays.values()), "inconsistent Zarr column lengths", RuntimeError)
        root.create_dataset("meta/episode_ends", data=np.cumsum(lengths, dtype=np.int64), chunks=(256, ))
        manifest.update(source_metadata=self.sources, data_processing=meta)
        manifest["source_episodes"] = [key for key, _, _ in self.segments]
        manifest["source_row_ranges"] = [[start, end] for _, start, end in self.segments]
        root.attrs.update(manifest)
        return lengths
