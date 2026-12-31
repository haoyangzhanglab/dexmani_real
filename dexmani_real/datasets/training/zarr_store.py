import math
import re
from pathlib import Path
import numpy as np
import zarr
from dexmani_real.actions import action_metadata
from dexmani_real.datasets.raw.hoi_annotations import require_mesh_digests
from dexmani_real.datasets.raw.schema import RawDataError, require_raw
from dexmani_real.datasets.training import CANONICAL_FORMAT
from dexmani_real.datasets.training.samples import MAX_BATCH_FRAMES, AlignedRows
from dexmani_real.kinematics.forward import XArm7Kinematics
from dexmani_real.observations.features import object_processing
from dexmani_real.observations.spec import DYNAMIC_OBSERVATIONS, FEEDBACK_CHECK, TACTILE_CHANNEL_BY_FIELD
from dexmani_real.robots.xhand.feedback import FINGER_COUNT
from dexmani_real.utils import require

STORAGE_CHUNK_BYTES = 1024 * 1024

def check_episode_layout(root, arrays, reader, depth_scale):
    attrs = root.attrs
    require_raw(
        reader.task_label == attrs["task_name"]
        and math.isclose(1 / reader.control_hz, attrs["dt"], rel_tol=1e-6),
        "task/dt mismatch",
    )
    if "depth" in arrays:
        same_scale = math.isclose(reader.camera.require_depth().scale_m, depth_scale, rel_tol=1e-6)
        require_raw(same_scale, "depth_scale_m_per_unit must be uniform")

    for name in arrays.keys() & {"rgb", "depth"}:
        require_raw(
            arrays[name].shape[1:3] == reader.camera.color.image_shape,
            f"inconsistent {name} shape",
        )

def create_store(staging, reader):
    root = zarr.open_group(str(staging), mode="w")
    root.attrs.update(format=CANONICAL_FORMAT, dt=1 / reader.control_hz, task_name=reader.task_label)
    root.create_group("data")
    root.create_group("meta")
    return root

def create_columns(root, block, inputs, *, rows):
    compressor = zarr.get_codec({"id": "zstd", "level": 3})
    for name, values in block.items():
        row_shape = values.shape[1:]
        row_bytes = values.nbytes // len(values)
        chunk_rows = min(MAX_BATCH_FRAMES, STORAGE_CHUNK_BYTES // row_bytes)
        if name == "point_cloud":
            chunk_rows = min(chunk_rows, inputs.image_batch_size)
        group = root["meta" if name in inputs.timing else "data"]
        yield name, group.create_dataset(
            name,
            shape=(rows, *row_shape),
            chunks=(max(1, chunk_rows), *row_shape),
            dtype=values.dtype,
            compressor=compressor,
        )

def _object_settings(settings: dict) -> dict:
    require_raw(isinstance(settings, dict), "invalid recorded object_pointcloud settings")
    names, config = settings.get("object_names"), settings.get("tracking_config")
    require_raw(
        isinstance(names, list)
        and names
        and all(isinstance(name, str) and name.strip() for name in names)
        and len(set(names)) == len(names),
        "invalid object names",
    )
    require_mesh_digests(names, config)
    digest = settings.get("template_sha256")
    require_raw(isinstance(digest, str) and re.fullmatch("[0-9a-f]{64}", digest), "invalid template_sha256")
    return {"object_names": names, "template_sha256": digest, "tracking_config": config}

def read_episode_index(root):
    require(root.attrs["format"] == CANONICAL_FORMAT, "expected a Real Zarr")
    processing = root.attrs["data_processing"]
    require(
        processing["alignment"].get("feedback_check") == FEEDBACK_CHECK,
        "unexpected feedback check, re-export Zarr",
    )

    episodes, episode_ends = root.attrs["episodes"], root["meta/episode_ends"][:]
    require(episodes and episode_ends.shape == (len(episodes),), "invalid episode count")
    ids = {episode["episode_id"] for episode in episodes}
    require(
        len(ids) == len(episodes) and all(isinstance(uid, str) and uid for uid in ids),
        "invalid Raw identities",
    )

    # Raw 区间按轮计拍，Zarr 轮末索引按全局训练行累加。
    raw_ranges = np.asarray([episode["raw_range"] for episode in episodes])
    require(
        raw_ranges.shape == (len(episodes), 2)
        and raw_ranges.dtype.kind in "iu"
        and (raw_ranges[:, 0] >= 0).all()
        and (raw_ranges[:, 1] > raw_ranges[:, 0]).all()
        and np.array_equal(np.cumsum(raw_ranges[:, 1] - raw_ranges[:, 0]), episode_ends),
        "Raw ranges disagree with episode boundaries",
    )

    return episodes, episode_ends

def read_tactile_clock(root, rows: slice, *, total: int) -> np.ndarray | None:
    """核对选段内各指的采样时间，返回对应的控制参考时间。"""
    data = root["data"]
    channels = [channel for field, channel in TACTILE_CHANNEL_BY_FIELD.items() if field in data]
    if not channels:
        return None

    meta = root["meta"]

    def read(key, *shape):
        column = meta.get(key)
        require(
            column is not None and column.shape == (total, *shape) and column.dtype == np.int64,
            f"invalid meta/{key}",
        )
        return column[rows]

    reference = read("reference_ns")
    source = read("source_ns")
    require((read("hand_sample_sequence") > 0).all(), "invalid meta/hand_sample_sequence")
    require((source > 0).all(), "invalid meta/source_ns")
    require((reference <= read("cutoff_ns")).all(), "meta/reference_ns exceeds cutoff_ns")
    for channel in channels:
        key = f"tactile_{channel}_timestamp_ns"
        stamps = read(key, FINGER_COUNT)
        require(
            ((source[:, None] <= stamps) & (stamps <= reference[:, None])).all(),
            f"meta/{key} outside [source_ns, reference_ns]",
        )
    return reference

def holdout_ids(path) -> set[str]:
    episodes, _ = read_episode_index(zarr.open_group(str(Path(path).expanduser()), mode="r"))
    return {episode["episode_id"] for episode in episodes}

class TrainingZarrWriter:
    """整轮写完才登记来源和监督区间。Raw 验收失败时回滚本轮，写盘或程序错误中止导出。"""

    def __init__(self, staging, features, actions):
        self.staging = staging
        self.features = features
        self.actions = actions
        self.fk = features.arm_fk
        if "action_ee" in actions and self.fk is None:
            self.fk = XArm7Kinematics()

        self.episodes: list[dict] = []
        self.depth_scale = None
        self.total_frames = 0
        self.root = None
        self.plane = None
        self.hoi_processing = None
        self.arrays: dict[str, zarr.Array] = {}

    def append(self, name, reader, raw_ticks):
        source = {
            "name": name,
            "episode_id": reader.episode_id,
            "collection_source": reader.source_metadata["collection_source"],
            "raw_range": [int(raw_ticks[0]), int(raw_ticks[-1]) + 1],
        }
        spec = self.features.spec
        if self.root is not None:
            check_episode_layout(self.root, self.arrays, reader, self.depth_scale)

        targets = reader.label_targets(raw_ticks) if self.actions else None

        plane = reader.table_plane if spec.scene and spec.runtime.pointcloud.remove_table else None
        if self.plane is not None and plane != self.plane:
            raise RawDataError("inconsistent recorded table calibration")

        hoi, hoi_processing = _hoi_source(reader) if spec.hoi else (None, None)
        if self.hoi_processing is not None and hoi_processing != self.hoi_processing:
            raise RawDataError("inconsistent HOI template or tracking settings")
        if hoi is not None:
            # 标注帧只影响动态观测的时间对齐。
            aligned_fields = DYNAMIC_OBSERVATIONS.intersection(spec.fields)
            source["annotations"] = dict.fromkeys(sorted(aligned_fields), hoi.annotation_id)

        inputs = AlignedRows(reader, self.features, raw_ticks, hoi=hoi, targets=targets)
        if spec.needs_images:
            self.features.configure_camera(
                reader.calibrated_camera if spec.cloud_field else reader.camera,
                plane,
            )
        self.root, self.arrays = self._write_batches(inputs)

        self.plane = plane
        self.hoi_processing = hoi_processing
        if spec.depth and self.depth_scale is None:
            self.depth_scale = reader.camera.require_depth().scale_m
        self.episodes.append(source)
        self.total_frames += len(raw_ticks)

    def _write_batches(self, inputs):
        # 首轮失败时尚未接纳任何列，后续首个有效批次会重建暂存目录。
        root, arrays = self.root, self.arrays
        episode_end = self.total_frames + len(inputs.rows)
        groups = [inputs.batches(actions=self.actions, arm_fk=self.fk, offset=self.total_frames)]
        if self.features.spec.needs_images:
            groups.append(inputs.image_batches())

        try:
            if root is None:
                root, arrays = create_store(self.staging, inputs.reader), {}
            else:
                for column in arrays.values():
                    column.resize((episode_end, *column.shape[1:]))

            # 状态和图像批次大小可不同，但必须写满同一段训练行。
            for batches in groups:
                start = self.total_frames
                for count, block in batches:
                    if start == 0:
                        arrays.update(create_columns(root, block, inputs, rows=episode_end))
                    stop = start + count
                    for key, values in block.items():
                        arrays[key][start:stop] = values
                    start = stop
                require(start == episode_end, "incomplete Zarr episode", RuntimeError)
        except RawDataError:
            for column in self.arrays.values():
                column.resize((self.total_frames, *column.shape[1:]))
            raise
        return root, arrays

    def finish(self, *, supervision, holdout_ids) -> None:
        root = self.root
        assert root is not None
        spec = self.features.spec
        rgb_shape = self.arrays["rgb"].shape[1:3] if spec.rgb else None
        processing = self.features.processing_metadata(self.plane, rgb_shape=rgb_shape)
        processing.update({key: action_metadata(key) for key in self.actions})
        if spec.depth:
            processing["depth"]["depth_scale_m_per_unit"] = self.depth_scale
        if self.hoi_processing is not None:
            processing["object_pointcloud"].update(self.hoi_processing)

        lengths = [row["raw_range"][1] - row["raw_range"][0] for row in self.episodes]
        episode_ends = np.cumsum(lengths, dtype=np.int64)
        require(
            set(root["data"]) == processing.keys() - {"alignment"},
            "incomplete Zarr columns",
            RuntimeError,
        )
        root.create_dataset("meta/episode_ends", data=episode_ends, chunks=(256,))
        root.attrs.update(
            supervision=supervision,
            holdout_ids=holdout_ids,
            episodes=self.episodes,
            data_processing=processing,
        )

def _hoi_source(reader):
    if "cloud" in reader.datasets:
        return None, _object_settings(reader.parameter("actual_processing", "object_pointcloud"))

    hoi = reader.read_hoi()
    return hoi, object_processing(hoi)
