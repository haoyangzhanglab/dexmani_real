import math
import os
from pathlib import Path
from tempfile import TemporaryDirectory
import numpy as np
import zarr
from dexmani_real.actions import ACTION_FIELDS, TRAINING_ACTION_SEMANTICS, action_metadata
from dexmani_real.datasets.raw.reader import RawEpisodeReader, discover_episode_dirs
from dexmani_real.datasets.raw.schema import RawDataError, require_raw
from dexmani_real.datasets.training.quality import SUPERVISION_SOURCES, sample_age_limits, training_mask
from dexmani_real.datasets.training.samples import AlignedRows
from dexmani_real.kinematics import robot_model
from dexmani_real.kinematics.forward import XArm7Kinematics
from dexmani_real.observations import features as obs
from dexmani_real.robots.xhand.feedback import TACTILE_CHANNELS
from dexmani_real.utils import logger, reject_if, require
from dexmani_real.utils.io import publish, write_json

# 固定导出顺序，避免命令行参数顺序影响数据清单。模型输入顺序由检查点决定。
FEATURE_FIELDS = ("joint_state", *ACTION_FIELDS, *(k for k in obs.OBSERVATION_FIELDS if k != "joint_state"))

def select_episodes(source, *, sessions, include):
    episodes = {} if source is None else {path.name: path for path in discover_episode_dirs(source)}
    session_names = {".", ".."}
    for name, root in sessions:
        require(
            name.strip() and name not in session_names and "/" not in name and "\0" not in name,
            f"invalid session {name!r}",
        )
        session_names.add(name)
        episodes.update({f"{name}/{path.name}": path for path in discover_episode_dirs(root)})

    excluded = set()
    if include is not None:
        requested = set(include)
        if unknown := requested - episodes.keys():
            raise ValueError(f"unknown source ID(s): {sorted(unknown)}")
        excluded = episodes.keys() - requested
        episodes = {name: path for name, path in episodes.items() if name in requested}
    require(episodes, "export has no selected episodes")
    return episodes, excluded

STORAGE_CHUNK_BYTES, STORAGE_CHUNK_MAX_ROWS = 1024 * 1024, 128

CANONICAL_FORMAT = "dexmani.real.canonical"

def check_episode_layout(root, arrays, reader):
    attrs = root.attrs
    require_raw(
        reader.task_label == attrs["task_name"] and math.isclose(1 / reader.control_hz, attrs["dt"], rel_tol=1e-6),
        "task/dt mismatch",
    )
    if "depth" in arrays:
        same_scale = math.isclose(reader.camera.require_depth().scale_m, attrs["depth_scale_m_per_unit"], rel_tol=1e-6)
        require_raw(same_scale, "depth_scale_m_per_unit must be uniform")
    for name in arrays.keys() & {"rgb", "depth"}:
        require_raw(
            arrays[name].shape[1:3] == (reader.camera.color.height, reader.camera.color.width),
            f"inconsistent {name} shape",
        )

def create_store(staging, block, reader):
    root = zarr.open_group(str(staging), mode="w")
    attrs = {
        "format": CANONICAL_FORMAT,
        "dt": 1 / reader.control_hz,
        "task_name": reader.task_label,
        "action_space": "joint",
    }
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
        row_shape, row_bytes = values.shape[1:], values.nbytes // len(values)
        chunk_rows = max(1, min(STORAGE_CHUNK_MAX_ROWS, STORAGE_CHUNK_BYTES // row_bytes))
        arrays[name] = data.create_dataset(
            name, shape=(0, *row_shape), chunks=(chunk_rows, *row_shape),
            dtype=values.dtype, compressor=compressor,
        )
    return root, arrays

def holdout_ids(path) -> set[str]:
    root = zarr.open_group(str(Path(path).expanduser()), mode="r")
    attrs = root.attrs
    require(attrs.get("format") == CANONICAL_FORMAT, f"{path}: incompatible Zarr")
    sources, segment_sources = attrs["source_metadata"], attrs["source_episodes"]
    require(sources and set(segment_sources) == sources.keys(), "invalid holdout sources")

    # 同一轮可有多段。用实际段数交叉核对，避免两份清单同时截短却通过验收。
    segment_ends = root["meta/episode_ends"]
    require(
        len(segment_sources) == len(attrs["source_row_ranges"]) and segment_ends.shape == (len(segment_sources), ),
        "invalid holdout segments",
    )

    episode_ids = {source["episode_id"] for source in sources.values()}
    require(
        len(episode_ids) == len(sources) and all(isinstance(uid, str) and uid for uid in episode_ids),
        "invalid Raw identities",
    )
    return episode_ids

def export_zarr(
    input_root, output_path, runtime, *, fields,
    supervision=None, holdout=None, sessions=(), include=None,
):
    target = Path(output_path).expanduser().absolute()
    reject_if(os.path.lexists(target), target, FileExistsError)
    selected, excluded = select_episodes(input_root, sessions=sessions, include=include)
    require(supervision is None or supervision in SUPERVISION_SOURCES, f"unknown supervision mode: {supervision!r}")
    require(fields and set(fields).issubset(FEATURE_FIELDS), "invalid export fields")

    fields = tuple(key for key in FEATURE_FIELDS if key in fields)
    held_ids = holdout_ids(holdout) if holdout is not None else set()
    action_fields = tuple(key for key in ACTION_FIELDS if key in fields)
    spec = obs.ObservationSpec(tuple(key for key in fields if key not in action_fields), runtime)
    if action_fields and supervision is None:
        supervision = "human"

    target.parent.mkdir(parents=True, exist_ok=True)
    report_path = target.with_name(target.name + ".export_report.json")
    with TemporaryDirectory(prefix=f".{target.name}.tmp-", dir=target.parent, ignore_cleanup_errors=True) as staging:
        writer = TrainingZarrWriter(staging, obs.ObservationFeatures(spec), action_fields)
        decisions = _write_episodes(
            writer, selected, excluded, held_ids,
            supervision=supervision, required=include is not None,
        )

        # 指定来源验收失败时也要保留报告，只有完整数据才发布到目标路径。
        rejected = decisions["rejected_episodes"]
        report = dict(
            decisions,
            accepted_episodes=list(writer.sources),
            output=str(target),
            total_frames=writer.total_frames,
            max_sample_age_s=writer.max_age,
        )
        write_json(report, report_path)
        logger.info("验收 %d 轮，拒绝 %d 轮，报告 %s", len(writer.sources), len(rejected), report_path)
        if rejected and include is not None:
            first = rejected[0]
            raise RawDataError(f"required Raw rejected: {first['episode']}: {first['reason']}")

        manifest = dict(decisions, fields=list(fields), holdout_ids=sorted(held_ids))
        segment_lengths = writer.finish(manifest)
        publish(staging, target)

    logger.info("已发布 %s，共 %d 段、%d 帧", target, len(segment_lengths), writer.total_frames)
    return dict(manifest, path=str(target), total_frames=writer.total_frames, segment_lengths=segment_lengths)

def _write_episodes(writer, selected, excluded, held, *, supervision, required):
    """按发现顺序验收。只有写完的来源才占用 episode_id，显式指定的来源不能跳过。"""
    name_by_id: dict[str, str] = {}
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
                if previous_name := name_by_id.get(episode_id):
                    raise RawDataError(f"duplicate Raw episode identity: {previous_name} ({selected[previous_name]})")

                mask = training_mask(reader, writer.max_age, supervision)
                if mask is None:
                    require_raw(not required, "no_expert_intervention")
                    skipped.append({"episode": name, "episode_id": episode_id, "reason": "no_expert_intervention"})
                    logger.info("[SKIP] %s  no_expert_intervention", name)
                    continue

                writer.append(name, reader, mask)
                name_by_id[episode_id] = name

        except RawDataError as exc:
            stamp_ns = exc.timestamp_ns
            if stamp_ns is None and reader and exc.tick is not None and 0 <= exc.tick < reader.num_ticks:
                stamp_ns = int(reader.ticks["control_ns"][exc.tick])
            rejected.append({
                "episode": name,
                "path": str(path),
                "episode_id": reader.episode_id if reader else None,
                "reason": str(exc),
                "device": exc.device,
                "tick": exc.tick,
                "timestamp_ns": stamp_ns,
            })
            logger.warning("[REJECT] %s  %s  tick=%s", name, exc, exc.tick)

    return {
        "supervision": supervision,
        "rejected_episodes": rejected,
        "skipped_episodes": skipped,
        "excluded_episodes": sorted(excluded),
    }

class TrainingZarrWriter:
    """整轮写完才登记来源和监督区间。某批次失败时撤销本轮已写入的所有列。"""

    def __init__(self, staging, features, actions):
        self.staging, self.features, self.actions = staging, features, actions
        self.max_age = sample_age_limits(features.spec.runtime)
        self.fk = features.arm_fk
        if "action_ee" in actions and self.fk is None:
            self.fk = XArm7Kinematics()

        self.sources: dict[str, dict] = {}
        self.segments: list[tuple[str, int, int]] = []
        self.total_frames = 0
        self.root = self.plane = self.hoi_processing = None
        self.hoi_template = None
        self.arrays: dict[str, zarr.Array] = {}

    def append(self, name, reader, mask):
        source = reader.source_metadata.copy()
        spec = self.features.spec
        if self.root is not None:
            check_episode_layout(self.root, self.arrays, reader)

        raw_ticks = np.flatnonzero(mask)
        if self.actions:
            require_raw(reader.hand_enabled, "action labels require XHand")
            reader.check_label_targets(raw_ticks)
        if spec.tactile_fields:
            channels = set(spec.tactile_fields.values())
            require_raw(channels.issubset(reader.tactile_channels), "requested tactile channel was not recorded")
            source["tactile_calibration"] = reader.read_tactile_calibration()

        plane = reader.table_plane if spec.scene and spec.runtime.pointcloud.remove_table else None
        require_raw(not self.sources or plane == self.plane, "inconsistent recorded table calibration")

        hoi, hoi_processing = _hoi_source(reader) if spec.hoi else (None, None)
        require_raw(not self.sources or hoi_processing == self.hoi_processing, "inconsistent HOI processing")
        if hoi is not None:
            require_raw(
                self.hoi_template is None or hoi.matches_template(self.hoi_template),
                "inconsistent HOI template",
            )
            # 标注帧参与动态观测的时间对齐，固定相机参数不受影响。
            aligned_fields = set(spec.fields) - {"camera_intrinsic", "camera_extrinsic"}
            source["annotations"] = dict.fromkeys(sorted(aligned_fields), hoi.annotation_id)

        raw_ranges = reader.boundaries.row_ranges(mask)
        inputs = AlignedRows(reader, self.features, raw_ticks, hoi)
        if spec.needs_images:
            self.features.configure_camera(reader.calibrated_camera if spec.cloud_field else reader.camera, plane)
        self.root, self.arrays = self._write_batches(inputs)

        self.plane, self.hoi_processing = plane, hoi_processing
        if hoi is not None:
            self.hoi_template = hoi.template
        self.sources[name] = source
        self.segments.extend((name, start, stop) for start, stop in raw_ranges)
        self.total_frames += len(raw_ticks)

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

    def finish(self, manifest):
        root, spec = self.root, self.features.spec
        if root is None:
            issues = manifest["rejected_episodes"] or manifest["skipped_episodes"]
            reason = issues[0]["reason"] if issues else "all sources excluded"
            raise RawDataError(f"no Raw sources left after selection: {reason}")

        rgb_shape = self.arrays["rgb"].shape[1:3] if spec.rgb else None
        processing = self.features.processing_metadata(self.plane, rgb_shape=rgb_shape)
        processing.update({key: action_metadata(key) for key in self.actions})
        if spec.depth:
            processing["depth"]["depth_scale_m_per_unit"] = root.attrs["depth_scale_m_per_unit"]
        if self.hoi_processing is not None:
            processing["object_pointcloud"].update(self.hoi_processing)

        if spec.tactile_fields:
            calibrations = (source["tactile_calibration"] for source in self.sources.values())
            calibration = next(calibrations)
            if any(flags != calibration for flags in calibrations):
                calibration = {"mixed": True}
                logger.warning("触觉校准条件混用，请核对 source_metadata。")
            for key in spec.tactile_fields:
                processing[key].update(calibration)

        # Zarr 的段尾按拼接后的训练行计数，来源区间仍用 Raw 行号。
        segment_lengths = [stop - start for _, start, stop in self.segments]
        segment_ends = np.cumsum(segment_lengths, dtype=np.int64)
        require(self.arrays.keys() == set(manifest["fields"]), "incomplete Zarr columns", RuntimeError)
        require(
            all(len(column) == segment_ends[-1] for column in self.arrays.values()),
            "inconsistent Zarr column lengths", RuntimeError,
        )
        root.create_dataset("meta/episode_ends", data=segment_ends, chunks=(256, ))
        manifest.update(
            source_metadata=self.sources,
            data_processing=processing,
            source_episodes=[segment[0] for segment in self.segments],
            source_row_ranges=[[start, stop] for _, start, stop in self.segments],
        )
        root.attrs.update(manifest)
        return segment_lengths

def _hoi_source(reader):
    if "cloud" in reader.datasets:
        settings = reader.parameter("actual_processing", "object_pointcloud")
        require_raw(isinstance(settings, dict), "invalid recorded object_pointcloud settings")
        names, config = settings.get("object_names"), settings.get("tracking_config")
        require_raw(
            isinstance(names, list) and names
            and all(isinstance(n, str) and n.strip() for n in names)
            and len(set(names)) == len(names),
            "invalid object names",
        )
        require_raw(isinstance(config, dict), "invalid object tracking config")
        return None, {"object_names": names, "tracking_config": config}

    hoi = reader.read_hoi()
    return hoi, obs.object_processing(hoi)
