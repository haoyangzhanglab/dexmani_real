import math
import os
from collections import Counter
from pathlib import Path
from tempfile import TemporaryDirectory
import numpy as np
import zarr
from more_itertools import all_equal
from dexmani_real import SCHEMA_VERSION
from dexmani_real.actions import ACTION_FIELDS, TRAINING_ACTION_SEMANTICS, action_metadata
from dexmani_real.datasets.raw import schema
from dexmani_real.datasets.raw.actions import row_ranges
from dexmani_real.datasets.raw.reader import RawEpisodeReader, discover_episode_dirs
from dexmani_real.datasets.raw.schema import RawDataError, interruption_reason, require_raw
from dexmani_real.datasets.training.samples import AlignedRows
from dexmani_real.geometry.sampling import geometry_id
from dexmani_real.kinematics import robot_model
from dexmani_real.kinematics.forward import XArm7Kinematics
from dexmani_real.observations import features as obs
from dexmani_real.utils import logger, reject_if, require, same_control_period
from dexmani_real.utils.io import publish

# 固定导出顺序，避免命令行参数顺序影响数据清单。模型输入顺序由检查点决定。
FEATURE_FIELDS = ("joint_state", *ACTION_FIELDS, *(k for k in obs.OBSERVATION_FIELDS if k != "joint_state"))

SUPERVISION_SOURCES = {"human": {"teleop": b"teleop", "dagger_intervention": b"expert"}, "policy": {"policy_rollout": b"policy"}}

def select_episodes(source, *, sessions, include):
    episodes = {} if source is None else {p.name: p for p in discover_episode_dirs(source)}
    names = {".", ".."}
    for name, root in sessions:
        require(name.strip() and name not in names and "/" not in name and "\0" not in name, f"invalid session {name!r}")
        names.add(name)
        episodes.update({f"{name}/{p.name}": p for p in discover_episode_dirs(root)})
    requested = set(include) if include is not None else episodes.keys()
    require(requested, "export has no selected episodes")
    if unknown := requested - episodes.keys():
        raise ValueError(f"unknown source ID(s): {sorted(unknown)}")
    paths = {key: path.resolve() for key, path in episodes.items()}
    counts = Counter(paths.values())  # 未选中的别名也不能指向已选中的轮次。
    require(all(counts[paths[key]] == 1 for key in requested), "duplicate Raw directory")
    return {k: p for k, p in episodes.items() if k in requested}, episodes.keys() - requested

def resolve_fields(fields, *, repaired_hoi, reviewed_prefixes):
    selected = set(fields)
    require(selected and selected.issubset(FEATURE_FIELDS), "invalid export fields")
    require(not repaired_hoi or "object_pointcloud" in selected, "--repaired-hoi requires object_pointcloud")
    require(not reviewed_prefixes or not repaired_hoi, "--repaired-hoi can use frames outside --reviewed-prefix")
    return tuple(name for name in FEATURE_FIELDS if name in selected)

def select_training_rows(reader, source, *, supervision, reviewed_stop):
    """观测导出可省略动作回执。DAgger 始终限定专家实际控制的区间。"""
    collection = source["collection_source"]
    issue = interruption_reason(source)
    if reviewed_stop is None:
        reject_if(issue, f"{issue}. Review the complete prefix before selecting it", RawDataError)
    else:
        require(issue and type(reviewed_stop) is int and 0 < reviewed_stop <= reader.num_ticks, "invalid reviewed prefix")
        failure = source["failure_tick"]
        require_raw(failure is None or reviewed_stop <= failure, "reviewed prefix crosses a failed submission")
    if supervision is not None or collection == "dagger_intervention":
        owner = SUPERVISION_SOURCES[supervision or "human"].get(collection)
        require_raw(owner is not None, f"{collection} is outside --supervision {supervision}")
        reasons = reader.rejection.copy()
        reasons[(reasons == "") & (reader.actions["source"] != owner)] = "other_owner"
    else:
        reasons = np.full(reader.num_ticks, "", "U48")
    if reviewed_stop is not None:
        reasons[reviewed_stop:] = "outside_prefix"
    return reasons

STORAGE_CHUNK_BYTES, STORAGE_CHUNK_MAX_ROWS = 1024 * 1024, 128

CANONICAL_FORMAT = "dexmani.real.canonical"

def check_episode_layout(root, arrays, camera, reader):
    attrs = root.attrs
    require_raw(reader.task_label == attrs["task_name"] and same_control_period(1 / reader.control_hz, attrs["dt"]),
                "task/dt mismatch")
    if "depth" in arrays:
        same = math.isclose(camera.require_depth().scale_m, attrs["depth_scale_m_per_unit"], rel_tol=1e-6)
        require_raw(same, "depth_scale_m_per_unit must be uniform")
    for name in arrays.keys() & {"rgb", "depth"}:
        require_raw(arrays[name].shape[1:3] == (camera.color.height, camera.color.width), f"inconsistent {name} shape")

def create_store(staging, block, camera, reader):
    root = zarr.open_group(str(staging), mode="w")
    attrs = {"format": CANONICAL_FORMAT, "schema_version": SCHEMA_VERSION, "dt": 1 / reader.control_hz}
    attrs.update(task_name=reader.task_label, action_space="joint")
    if block.keys() & ACTION_FIELDS:
        attrs.update(TRAINING_ACTION_SEMANTICS)
    if "fingertip_xyz" in block:
        attrs["fingertip_link_names"] = list(robot_model.XHAND_FINGERTIP_LINK_NAMES)
    if block.keys() & {"rgb", "depth"}:
        attrs["image_geometry"] = "pinhole"
    if "depth" in block:
        attrs["depth_scale_m_per_unit"] = camera.require_depth().scale_m
    root.attrs.update(attrs)
    data, arrays = root.create_group("data"), {}
    compressor = zarr.get_codec({"id": "zstd", "level": 3})
    for name, values in block.items():
        shape, row_bytes = values.shape[1:], values.nbytes // len(values)
        chunk_rows = max(1, min(STORAGE_CHUNK_MAX_ROWS, STORAGE_CHUNK_BYTES // row_bytes))
        arrays[name] = data.create_dataset(name, shape=(0, *shape), chunks=(chunk_rows, *shape), dtype=values.dtype,
                                           compressor=compressor)
    return root, arrays

def holdout_ids(path) -> set[str]:
    root = zarr.open_group(str(Path(path).expanduser()), mode="r")
    attrs = root.attrs
    require(attrs.get("format") == CANONICAL_FORMAT and attrs.get("schema_version") == SCHEMA_VERSION, f"{path}: incompatible Zarr")
    sources, names = attrs["source_metadata"], attrs["source_episodes"]
    require(sources and set(names) == sources.keys(), "invalid holdout sources")
    # 同一轮可有多段。两份来源清单同时截短时，仍需用实际段数交叉核对。
    ends = root["meta/episode_ends"]
    require(len(names) == len(attrs["source_row_ranges"]) and ends.shape == (len(names), ), "invalid holdout segments")
    ids = {source["episode_id"] for source in sources.values()}
    require(len(ids) == len(sources) and all(isinstance(i, str) and i for i in ids), "invalid Raw identities")
    return ids

def export_zarr(input_root, output_path, runtime, *, fields, supervision="human", holdout=None, sessions=(), include=None,
                reviewed_prefixes=None, repaired_hoi=False):
    reviewed, target = reviewed_prefixes or {}, Path(output_path).expanduser().absolute()
    reject_if(os.path.lexists(target), target, FileExistsError)
    selected, excluded = select_episodes(input_root, sessions=sessions, include=include)
    require(not reviewed.keys() - selected.keys(), "reviewed prefix refers to an unselected source")
    require(supervision in SUPERVISION_SOURCES, f"unknown supervision mode: {supervision!r}")
    fields = resolve_fields(fields, repaired_hoi=repaired_hoi, reviewed_prefixes=reviewed)
    held = holdout_ids(holdout) if holdout is not None else set()
    actions = tuple(k for k in ACTION_FIELDS if k in fields)
    spec = obs.ObservationSpec(tuple(k for k in fields if k not in ACTION_FIELDS))
    manifest: dict = {"fields": list(fields), "reviewed_prefixes": reviewed}
    if actions:
        manifest["supervision"] = supervision
    if held:
        manifest["holdout_ids"] = sorted(held)
    rejected = []
    target.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix=f".{target.name}.tmp-", dir=target.parent, ignore_cleanup_errors=True) as staging:
        writer = TrainingZarrWriter(staging, obs.ObservationFeatures(spec, runtime), actions, supervision, repaired_hoi)
        for name, path in selected.items():
            required = include is not None or name in reviewed
            try:
                if not writer.append(name, path, held=held, stop=reviewed.get(name)):
                    require(not required, f"requested source {name} is in the holdout")
                    excluded.add(name)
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
    def __init__(self, staging, features, actions, supervision, repair):
        self.staging, self.features, self.actions, self.repair = staging, features, actions, repair
        self.supervision = supervision if actions else None
        self.fk = features.arm_fk or (XArm7Kinematics() if "action_ee" in actions else None)
        self.episode_ids: set[str] = set()
        self.sources: dict[str, dict] = {}
        self.segments: list[tuple[str, int, int]] = []
        self.root = self.objects = self.plane = None
        self.arrays: dict[str, zarr.Array] = {}

    def rollback(self):
        count = sum(b - a for _, a, b in self.segments)
        if not count:
            self.root, self.plane, self.objects, self.arrays = None, None, None, {}
        for column in self.arrays.values():
            if len(column) != count:
                column.resize((count, *column.shape[1:]))

    def append(self, name, path, *, held, stop) -> bool:
        """留出集跳过。只有读完并关闭 Raw 后，才能把本轮纳入完整片段。"""
        with RawEpisodeReader(path, tactile=self.features.spec.tactile_fields.values()) as reader:
            if reader.episode_id in held:
                return False
            reject_if(reader.episode_id in self.episode_ids, f"duplicate Raw episode identity: {path}")
            source, ranges = self._write_source(reader, stop)
        self.episode_ids.add(reader.episode_id)
        self.sources[name] = source
        self.segments.extend((name, start, end) for start, end in ranges)
        logger.info("%s 保留 %s 段，剔除 %s", name, len(ranges), source["rejections"])
        return True

    def _write_source(self, reader, stop):
        spec, source = self.features.spec, reader.source_metadata()
        reasons = select_training_rows(reader, source, supervision=self.supervision, reviewed_stop=stop)
        if spec.tactile_fields:
            source["tactile_calibration"] = reader.read_tactile_calibration()
        plane = reader.table_plane if spec.scene and self.features.runtime.pointcloud.remove_table else None
        require_raw(not self.sources or plane == self.plane, "inconsistent recorded table calibration")
        hoi, objects = self._hoi_source(reader, source)
        inputs = AlignedRows(reader, self.features, reasons, hoi)
        if self.sources:
            check_episode_layout(self.root, self.arrays, inputs.camera, reader)
        if inputs.camera:
            self.features.configure_camera(inputs.camera, plane)
        for rows, images in inputs.frame_batches():
            block = inputs.feature_batch(rows, images, actions=self.actions, arm_fk=self.fk)
            if self.root is None:
                self.root, self.arrays = create_store(self.staging, block, inputs.camera, reader)
            for key, values in block.items():
                self.arrays[key].append(values)
        keep = reasons == ""
        source["rejections"] = dict(Counter(reasons[~keep].tolist()))
        require_raw(keep.any(), f"no usable rows after feature conversion {source['rejections']}")
        ranges = row_ranges(keep, breaks=reader.boundaries.breaks)
        if hoi is not None:
            indices, aligned = inputs.image_rows[keep], set(spec.fields) - {"camera_intrinsic", "camera_extrinsic"}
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
                layout, source["hoi"] = obs.parse_object_processing(settings)
        else:
            hoi = reader.read_hoi()
            layout, source["hoi"] = obs.object_layout(hoi.template), hoi.tracking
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
        manifest.update(source_metadata=self.sources, data_processing=meta, source_episodes=[s[0] for s in self.segments],
                        source_row_ranges=[[a, b] for _, a, b in self.segments])
        root.attrs.update(manifest)
        return lengths
