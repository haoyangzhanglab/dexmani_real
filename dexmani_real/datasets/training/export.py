import math
import os
from pathlib import Path
from tempfile import TemporaryDirectory
import numpy as np
import zarr
from more_itertools import all_equal
from dexmani_real.actions import ACTION_FIELDS, TRAINING_ACTION_SEMANTICS, action_metadata
from dexmani_real.datasets.raw import schema
from dexmani_real.datasets.raw.actions import row_ranges
from dexmani_real.datasets.raw.reader import RawEpisodeReader, discover_episode_dirs
from dexmani_real.datasets.raw.schema import RawDataError, require_raw
from dexmani_real.datasets.training.quality import SUPERVISION_SOURCES, training_mask
from dexmani_real.datasets.training.samples import AlignedRows
from dexmani_real.geometry.sampling import geometry_id
from dexmani_real.kinematics import robot_model
from dexmani_real.kinematics.forward import XArm7Kinematics
from dexmani_real.observations import features as obs
from dexmani_real.robots.xhand.feedback import TACTILE_CHANNELS
from dexmani_real.utils import logger, reject_if, require, same_control_period
from dexmani_real.utils.io import publish, write_json

# 固定导出顺序，避免命令行参数顺序影响数据清单。模型输入顺序由检查点决定。
FEATURE_FIELDS = ("joint_state", *ACTION_FIELDS, *(k for k in obs.OBSERVATION_FIELDS if k != "joint_state"))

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
    selected = {k: p for k, p in episodes.items() if k in requested}
    return selected, episodes.keys() - requested

STORAGE_CHUNK_BYTES, STORAGE_CHUNK_MAX_ROWS = 1024 * 1024, 128

CANONICAL_FORMAT = "dexmani.real.canonical"

def check_episode_layout(root, arrays, reader):
    attrs = root.attrs
    require_raw(reader.task_label == attrs["task_name"] and same_control_period(1 / reader.control_hz, attrs["dt"]),
                "task/dt mismatch")
    if "depth" in arrays:
        same = math.isclose(reader.camera.require_depth().scale_m, attrs["depth_scale_m_per_unit"], rel_tol=1e-6)
        require_raw(same, "depth_scale_m_per_unit must be uniform")
    for name in arrays.keys() & {"rgb", "depth"}:
        require_raw(arrays[name].shape[1:3] == (reader.camera.color.height, reader.camera.color.width),
                    f"inconsistent {name} shape")

def create_store(staging, block, reader):
    root = zarr.open_group(str(staging), mode="w")
    attrs = {"format": CANONICAL_FORMAT, "dt": 1 / reader.control_hz, "task_name": reader.task_label, "action_space": "joint"}
    if block.keys() & ACTION_FIELDS:
        attrs.update(TRAINING_ACTION_SEMANTICS)
    if "fingertip_xyz" in block:
        attrs["fingertip_link_names"] = list(robot_model.XHAND_FINGERTIP_LINK_NAMES)
    if block.keys() & {"rgb", "depth"}:
        attrs["image_geometry"] = "pinhole"
    if "depth" in block:
        attrs["depth_scale_m_per_unit"] = reader.camera.require_depth().scale_m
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
    require(attrs.get("format") == CANONICAL_FORMAT, f"{path}: incompatible Zarr")
    sources, names = attrs["source_metadata"], attrs["source_episodes"]
    require(sources and set(names) == sources.keys(), "invalid holdout sources")
    # 同一轮可有多段。两份来源清单同时截短时，仍需用实际段数交叉核对。
    ends = root["meta/episode_ends"]
    require(len(names) == len(attrs["source_row_ranges"]) and ends.shape == (len(names), ), "invalid holdout segments")
    ids = {source["episode_id"] for source in sources.values()}
    require(len(ids) == len(sources) and all(isinstance(i, str) and i for i in ids), "invalid Raw identities")
    return ids

def export_zarr(input_root, output_path, runtime, *, fields, supervision=None, holdout=None, sessions=(), include=None):
    target = Path(output_path).expanduser().absolute()
    reject_if(os.path.lexists(target), target, FileExistsError)
    selected, excluded = select_episodes(input_root, sessions=sessions, include=include)
    require(supervision is None or supervision in SUPERVISION_SOURCES, f"unknown supervision mode: {supervision!r}")
    require(fields and set(fields).issubset(FEATURE_FIELDS), "invalid export fields")
    fields = tuple(k for k in FEATURE_FIELDS if k in fields)
    held = holdout_ids(holdout) if holdout is not None else set()
    actions = tuple(k for k in ACTION_FIELDS if k in fields)
    spec = obs.ObservationSpec(tuple(k for k in fields if k not in actions))
    if actions and supervision is None:
        supervision = "human"
    target.parent.mkdir(parents=True, exist_ok=True)
    report_path = target.with_suffix(".export_report.json")
    with TemporaryDirectory(prefix=f".{target.name}.tmp-", dir=target.parent, ignore_cleanup_errors=True) as staging:
        writer = TrainingZarrWriter(staging, obs.ObservationFeatures(spec, runtime), actions)
        decisions = _write_episodes(writer, selected, excluded, held, supervision=supervision, required=include is not None)
        rejected = decisions["rejected_episodes"]
        report = dict(decisions, accepted_episodes=list(writer.sources), output=str(target), total_frames=writer.total_frames)
        write_json(report, report_path)
        logger.info("验收 %d 轮，拒绝 %d 轮，报告 %s", len(writer.sources), len(rejected), report_path)
        if rejected and include is not None:
            first = rejected[0]
            raise RawDataError(f"required Raw rejected: {first['episode']}: {first['reason']}")
        manifest = dict(decisions, fields=list(fields), holdout_ids=sorted(held))
        lengths = writer.finish(manifest)
        publish(staging, target)
    logger.info("已发布 %s，共 %d 段、%d 帧", target, len(lengths), writer.total_frames)
    return dict(manifest, path=str(target), total_frames=writer.total_frames, segment_lengths=lengths)

def _write_episodes(writer, selected, excluded, held, *, supervision, required):
    """按选择顺序验收。只有写完的来源才占用 episode_id，显式指定的来源不能跳过。"""
    accepted: dict[str, str] = {}
    rejected, skipped = [], []
    for name, path in selected.items():
        reader = None
        try:
            with RawEpisodeReader(path, tactile=TACTILE_CHANNELS) as reader:
                episode_id = reader.episode_id
                if episode_id in held:
                    require_raw(not required, "requested source is in the holdout")
                    excluded.add(name)
                    continue
                if previous := accepted.get(episode_id):
                    raise RawDataError(f"duplicate Raw episode identity: {previous} ({selected[previous]})")
                mask = training_mask(reader, writer.features.runtime, supervision)
                if mask is None:
                    require_raw(not required, "no_expert_intervention")
                    skipped.append({"episode": name, "episode_id": episode_id, "reason": "no_expert_intervention"})
                    logger.info("[SKIP] %s  no_expert_intervention", name)
                    continue
                writer.append(name, reader, mask)
                accepted[episode_id] = name
        except RawDataError as exc:
            stamp = exc.timestamp_ns
            if stamp is None and reader and exc.tick is not None and 0 <= exc.tick < reader.num_ticks:
                stamp = int(reader.ticks["control_ns"][exc.tick])
            rejected.append({
                "episode": name, "path": str(path), "episode_id": reader.episode_id if reader else None, "reason": str(exc),
                "device": exc.device, "tick": exc.tick, "timestamp_ns": stamp
            })
            logger.warning("[REJECT] %s  %s  tick=%s", name, exc, exc.tick)
    return {
        "supervision": supervision, "rejected_episodes": rejected, "skipped_episodes": skipped,
        "excluded_episodes": sorted(excluded)
    }

class TrainingZarrWriter:
    """整轮写完才登记来源和监督区间。某批次失败时撤销本轮已写入的所有列。"""
    def __init__(self, staging, features, actions):
        self.staging, self.features, self.actions = staging, features, actions
        self.fk = features.arm_fk
        if "action_ee" in actions and self.fk is None:
            self.fk = XArm7Kinematics()
        self.sources: dict[str, dict] = {}
        self.segments: list[tuple[str, int, int]] = []
        self.total_frames = 0
        self.root = self.plane = None
        self.arrays: dict[str, zarr.Array] = {}

    def append(self, name, reader, mask):
        source = reader.source_metadata.copy()
        spec = self.features.spec
        if self.root is not None:
            check_episode_layout(self.root, self.arrays, reader)
        require_raw(reader.hand_enabled or not self.actions, "action labels require XHand")
        require_raw(set(spec.tactile_fields.values()) <= set(reader.tactile_channels), "requested tactile channel was not recorded")
        if spec.tactile_fields:
            source["tactile_calibration"] = reader.read_tactile_calibration()
        plane = reader.table_plane if spec.scene and self.features.runtime.pointcloud.remove_table else None
        require_raw(not self.sources or plane == self.plane, "inconsistent recorded table calibration")
        hoi = self._hoi_source(reader, source) if spec.hoi else None
        rows = np.flatnonzero(mask)
        ranges = row_ranges(mask, breaks=reader.boundaries.breaks)
        inputs = AlignedRows(reader, self.features, rows, hoi)
        if spec.needs_images:
            self.features.configure_camera(reader.calibrated_camera if spec.cloud_field else reader.camera, plane)
        if hoi is not None:
            indices = inputs.image_rows
            aligned = set(spec.fields) - {"camera_intrinsic", "camera_extrinsic"}
            source["annotations"] = dict.fromkeys(sorted(aligned), geometry_id(indices, hoi.poses[indices]))

        self.root, self.arrays = self._write_batches(inputs)
        self.plane = plane
        self.sources[name] = source
        self.segments.extend((name, a, b) for a, b in ranges)
        self.total_frames += len(rows)
        logger.info("[ACCEPT] %s  %d frames", name, len(rows))

    def _write_batches(self, inputs):
        # 首轮失败时尚未接纳任何列，后续首个有效批次会重建暂存目录。
        root, arrays = self.root, self.arrays
        try:
            for block in inputs.batches(actions=self.actions, arm_fk=self.fk):
                if root is None:
                    root, arrays = create_store(self.staging, block, inputs.reader)
                for key, values in block.items():
                    arrays[key].append(values)
        except RawDataError:
            for column in self.arrays.values():
                if len(column) != self.total_frames:
                    column.resize((self.total_frames, *column.shape[1:]))
            raise
        return root, arrays

    def _hoi_source(self, reader, source):
        hoi = None
        if "cloud" in reader.datasets:
            settings = reader.parameter("actual_processing", "object_pointcloud")
            require_raw(isinstance(settings, dict), "invalid recorded object_pointcloud settings")
            with schema.raw_input():
                source["hoi"] = obs.parse_object_processing(settings)
        else:
            hoi = reader.read_hoi()
            source["hoi"] = obs.object_processing(hoi.template, hoi.tracking_config)
        if self.sources:
            require_raw(source["hoi"] == next(iter(self.sources.values()))["hoi"], "inconsistent HOI processing")
        return hoi

    def finish(self, manifest):
        root, spec = self.root, self.features.spec
        if root is None:
            issues = manifest["rejected_episodes"] or manifest["skipped_episodes"]
            reason = issues[0]["reason"] if issues else "all sources excluded"
            raise RawDataError(f"no Raw sources left after selection: {reason}")
        size = self.arrays["rgb"].shape[1:3] if spec.rgb else None
        meta = self.features.processing_metadata(self.plane, rgb_shape=size)
        meta.update({k: action_metadata(k) for k in self.actions})
        if spec.depth:
            meta["depth"]["depth_scale_m_per_unit"] = root.attrs["depth_scale_m_per_unit"]
        first = next(iter(self.sources.values()))
        if spec.hoi:
            meta["object_pointcloud"].update(first["hoi"])
        if spec.tactile_fields:
            flags = first["tactile_calibration"]
            if not all_equal(s["tactile_calibration"] for s in self.sources.values()):
                flags = {"mixed": True}
                logger.warning("触觉校准条件混用，请核对 source_metadata。")
            for key in spec.tactile_fields:
                meta[key].update(flags)
        lengths = [end - start for _, start, end in self.segments]
        ends = np.cumsum(lengths, dtype=np.int64)
        require(self.arrays.keys() == set(manifest["fields"]), "incomplete Zarr columns", RuntimeError)
        require(all(len(c) == ends[-1] for c in self.arrays.values()), "inconsistent Zarr column lengths", RuntimeError)
        root.create_dataset("meta/episode_ends", data=ends, chunks=(256, ))
        manifest.update(source_metadata=self.sources, data_processing=meta, source_episodes=[s[0] for s in self.segments],
                        source_row_ranges=[[a, b] for _, a, b in self.segments])
        root.attrs.update(manifest)
        return lengths
