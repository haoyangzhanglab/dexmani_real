import math
from pathlib import Path
import numpy as np
import zarr
from dexmani_real.actions import ACTION_SPECS, TRAINING_ACTION_SEMANTICS, action_metadata
from dexmani_real.datasets.raw.schema import RawDataError, require_raw
from dexmani_real.datasets.training import samples
from dexmani_real.kinematics import robot_model
from dexmani_real.kinematics.forward import XArm7Kinematics
from dexmani_real.observations.features import object_processing
from dexmani_real.observations.spec import CAMERA_PARAMETERS
from dexmani_real.utils import logger, require

STORAGE_CHUNK_BYTES = 1024 * 1024
STORAGE_CHUNK_MAX_ROWS = 128
CANONICAL_FORMAT = "dexmani.real.canonical"

def check_episode_layout(root, arrays, reader):
    attrs = root.attrs
    require_raw(
        reader.task_label == attrs["task_name"] and math.isclose(1 / reader.control_hz, attrs["dt"], rel_tol=1e-6),
        "task/dt mismatch",
    )
    if "depth" in arrays:
        same_scale = math.isclose(
            reader.camera.require_depth().scale_m, attrs["depth_scale_m_per_unit"], rel_tol=1e-6,
        )
        require_raw(same_scale, "depth_scale_m_per_unit must be uniform")

    for name in arrays.keys() & {"rgb", "depth"}:
        require_raw(
            arrays[name].shape[1:3] == (reader.camera.color.height, reader.camera.color.width),
            f"inconsistent {name} shape",
        )

def create_store(staging, block, reader, *, rows):
    root = zarr.open_group(str(staging), mode="w")
    attrs = {
        "format": CANONICAL_FORMAT,
        "dt": 1 / reader.control_hz,
        "task_name": reader.task_label,
        "action_space": "joint",
    }
    if block.keys() & ACTION_SPECS.keys():
        attrs.update(TRAINING_ACTION_SEMANTICS)
    if "fingertip_xyz" in block:
        attrs["fingertip_link_names"] = list(robot_model.XHAND_FINGERTIP_LINK_NAMES)
    if block.keys() & {"rgb", "depth"}:
        attrs["image_geometry"] = "pinhole"
    if "depth" in block:
        attrs["depth_scale_m_per_unit"] = reader.camera.require_depth().scale_m
    root.attrs.update(attrs)

    data = root.create_group("data")
    arrays = {}
    compressor = zarr.get_codec({"id": "zstd", "level": 3})
    # 仅这三项计入图像批次预算。首轮可能很短，按帧大小估算常规批次。
    image_bytes = sum(block[key][0].nbytes for key in ("rgb", "depth", "point_cloud") if key in block)
    for name, values in block.items():
        row_shape = values.shape[1:]
        row_bytes = values.nbytes // len(values)
        chunk_rows = min(STORAGE_CHUNK_MAX_ROWS, STORAGE_CHUNK_BYTES // row_bytes)
        if image_bytes and name in samples.POINT_CLOUD_FIELDS:
            # 点云块跨越多个图像批次时，每次追加都要重新压缩整块。
            chunk_rows = min(chunk_rows, samples.PROCESSING_BYTES // image_bytes)
        arrays[name] = data.create_dataset(
            name,
            shape=(rows, *row_shape),
            chunks=(max(1, chunk_rows), *row_shape),
            dtype=values.dtype,
            compressor=compressor,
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
        len(segment_sources) == len(attrs["source_row_ranges"]) and segment_ends.shape == (len(segment_sources),),
        "invalid holdout segments",
    )

    episode_ids = {source["episode_id"] for source in sources.values()}
    require(
        len(episode_ids) == len(sources) and all(isinstance(uid, str) and uid for uid in episode_ids),
        "invalid Raw identities",
    )
    return episode_ids

class TrainingZarrWriter:
    """整轮写完才登记来源和监督区间。Raw 验收失败时回滚本轮，写盘或程序错误中止导出。"""

    def __init__(self, staging, features, actions):
        self.staging = staging
        self.features = features
        self.actions = actions
        self.fk = features.arm_fk
        if "action_ee" in actions and self.fk is None:
            self.fk = XArm7Kinematics()

        self.sources: dict[str, dict] = {}
        self.segments: list[tuple[str, int, int]] = []
        self.total_frames = 0
        self.root = None
        self.plane = None
        self.hoi_processing = None
        self.hoi_template = None
        self.arrays: dict[str, zarr.Array] = {}

    def append(self, name, reader, mask):
        source = reader.source_metadata.copy()
        spec = self.features.spec
        if self.root is not None:
            check_episode_layout(self.root, self.arrays, reader)

        raw_ticks = np.flatnonzero(mask)
        targets = reader.label_targets(raw_ticks) if self.actions else None

        if spec.tactile_fields:
            channels = set(spec.tactile_fields.values())
            require_raw(channels.issubset(reader.tactile_channels), "requested tactile channel was not recorded")
            source["tactile_calibration"] = reader.read_tactile_calibration()

        plane = reader.table_plane if spec.scene and spec.runtime.pointcloud.remove_table else None
        if self.plane is not None and plane != self.plane:
            raise RawDataError("inconsistent recorded table calibration")

        hoi, hoi_processing = _hoi_source(reader) if spec.hoi else (None, None)
        if self.hoi_processing is not None and hoi_processing != self.hoi_processing:
            raise RawDataError("inconsistent HOI processing")
        if hoi is not None:
            if self.hoi_template is not None and not hoi.matches_template(self.hoi_template):
                raise RawDataError("inconsistent HOI template")

            # 标注帧只影响动态观测的时间对齐。
            aligned_fields = set(spec.fields).difference(CAMERA_PARAMETERS)
            source["annotations"] = dict.fromkeys(sorted(aligned_fields), hoi.annotation_id)

        raw_ranges = reader.boundaries.row_ranges(mask)
        inputs = samples.AlignedRows(reader, self.features, raw_ticks, hoi, targets)
        if spec.needs_images:
            self.features.configure_camera(reader.calibrated_camera if spec.cloud_field else reader.camera, plane)
        self.root, self.arrays = self._write_batches(inputs)

        self.plane = plane
        self.hoi_processing = hoi_processing
        if hoi is not None:
            self.hoi_template = hoi.template
        self.sources[name] = source
        self.segments.extend((name, start, stop) for start, stop in raw_ranges)
        self.total_frames += len(raw_ticks)

    def _write_batches(self, inputs):
        # 首轮失败时尚未接纳任何列，后续首个有效批次会重建暂存目录。
        root, arrays = self.root, self.arrays
        start = self.total_frames
        end = start + len(inputs.rows)
        try:
            batches = inputs.batches(actions=self.actions, arm_fk=self.fk)
            for index, (count, block) in enumerate(batches):
                if root is None:
                    root, arrays = create_store(self.staging, block, inputs.reader, rows=end)
                elif index == 0:
                    for column in arrays.values():
                        column.resize((end, *column.shape[1:]))

                stop = start + count
                for key, column in arrays.items():
                    column[start:stop] = block[key]
                start = stop

            require(start == end, "incomplete Zarr episode", RuntimeError)
        except RawDataError:
            for column in self.arrays.values():
                if len(column) != self.total_frames:
                    column.resize((self.total_frames, *column.shape[1:]))
            raise
        return root, arrays

    def finish(self, manifest):
        root = self.root
        if root is None:
            return []
        spec = self.features.spec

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
            "inconsistent Zarr column lengths",
            RuntimeError,
        )
        root.create_dataset("meta/episode_ends", data=segment_ends, chunks=(256,))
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
            isinstance(names, list)
            and names
            and all(isinstance(name, str) and name.strip() for name in names)
            and len(set(names)) == len(names),
            "invalid object names",
        )
        require_raw(isinstance(config, dict), "invalid object tracking config")
        return None, {"object_names": names, "tracking_config": config}

    hoi = reader.read_hoi()
    return hoi, object_processing(hoi)
