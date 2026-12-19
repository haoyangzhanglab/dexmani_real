"""从 Raw 读取所选模态，按批次构造训练特征。这里不写入训练集。"""

from itertools import islice

import numpy as np

from dexmani_real.geometry.camera import camera_features, init_undistort_maps, pinhole_depth, pinhole_rgb
from dexmani_real.perception.features import RGBD_FIELDS, RobotFeatures
from dexmani_real.perception.hoi import transform_task_points
from dexmani_real.perception.pointcloud import PointCloudProcessor
from dexmani_real.storage import schema
from dexmani_real.storage.schema import RawDataError

PROCESSING_BYTES = 16 * 1024 * 1024
MAX_BATCH_FRAMES = 128


def read_inputs(reader, timing, features: RobotFeatures, keep):
    """按所选模态打开列并核对对应来源。仅导出动作时不读实测关节。"""
    fields = features.fields
    columns = {name: reader[name] for name in features.joint_inputs}
    joints = schema.ACTION_TARGET_FIELDS if features.has_actions else features.joint_inputs
    clocks = [f"{schema.JOINT_DEVICE[name]}_ns" for name in joints]
    for name, channel in features.tactile_fields.items():
        columns[name] = reader[schema.TACTILE_DATASETS[channel]]
        clocks.append(f"tactile_{channel}_ns")
    images = not RGBD_FIELDS.isdisjoint(fields)
    if images or "object_pointcloud" in fields:
        clocks.append("camera_ns")
    reader.check_source_clocks(timing, clocks, keep=keep)

    intrinsic = reader.camera_matrix if "camera_intrinsic" in fields else None
    transform = reader.camera_extrinsic if "camera_extrinsic" in fields else None
    camera = None
    if images:
        if "point_cloud" in fields or "object_pointcloud" in fields:
            camera = reader.calibrated_camera
        else:
            camera = reader.read_camera(include_depth="depth" in fields, include_extrinsics=False)
        _ = camera.color.has_distortion
    for name, vector in camera_features(intrinsic=intrinsic, base_from_color=transform).items():
        columns[name] = np.broadcast_to(vector, (len(timing), vector.size))
    return camera, columns


def check_finite(name, values, rows, *, error=RawDataError):
    valid = np.isfinite(values).reshape(len(values), -1).all(axis=1)
    if not valid.all():
        raise error(f"{name}: nonfinite values at row {rows[valid.argmin()]}")


def _training_fields(block, features, rows):
    """区分无效实测值和计算出的无效特征。后者须中止本次导出。"""
    for name in features.fk_inputs:
        check_finite(name, block[name], rows)
    block.update(features.measured(block))
    if features.has_actions:
        block.update(features.actions(block.pop("targets")))
    output = {name: block[name] for name in features.fields}
    for name, values in output.items():
        # 相机参数在广播前检查，物体点云在变换时检查。
        if values.dtype.kind == "f" and name not in ("camera_intrinsic", "camera_extrinsic", "object_pointcloud"):
            error = RawDataError if name in features.tactile_fields or name == "joint_state" else ValueError
            check_finite(f"canonical {name}", values, rows, error=error)
        if name in ("point_cloud", "hand_pointcloud", "object_pointcloud"):
            empty = ~values[..., :3].any(axis=(1, 2))
            if empty.any():
                raise ValueError(f"canonical {name}: all XYZ are zero at row {rows[empty.argmax()]}")
    return output


def _camera_rows(reader, timing, keep, camera, fields, processor):
    """视频逐行核对 PTS。重复来源复用首帧 RGB 和点云，深度按行读取。返回的字典随迭代更新。"""
    maps = init_undistort_maps(camera.color) if "rgb" in fields or "depth" in fields else None
    depth = reader["depth"] if "depth" in fields else None
    frames = None
    if "rgb" in fields or processor is not None:
        sequence = timing["camera_sequence"]
        needed = None if keep.all() else np.isin(sequence, sequence[keep])
        frames = reader.iter_camera_frames(timing, include_depth=processor is not None, needed=needed)

    latest: dict[str, np.ndarray] = {}
    for i, use in enumerate(keep):
        frame = next(frames) if frames is not None else None
        if frame is not None:
            latest.clear()
            if "rgb" in fields:
                latest["rgb"] = pinhole_rgb(frame["rgb"], maps)
            if processor is not None:
                points = processor.process(frame["depth"], frame["rgb"])
                if not len(points):
                    raise RawDataError(f"point_cloud unavailable at row {i}")
                latest["point_cloud"] = points
        if use and depth is not None:
            raw = frame["depth"] if frame is not None and processor is not None else depth[i]
            latest["depth"] = pinhole_depth(raw, maps)
        yield latest if use else None


def feature_batches(reader, timing, sources, camera, features, pointcloud, table_plane, *, keep, hoi_template=None):
    """逐块产出策略特征。相机输出缓冲仅在下一次迭代前有效。"""
    fields = features.fields
    processor = None
    specs: dict[str, np.dtype] = {}
    if "rgb" in fields:
        specs["rgb"] = np.dtype((np.uint8, (*reader.image_shape, 3)))
    if "depth" in fields:
        specs["depth"] = np.dtype((np.uint16, reader.image_shape))
    if "point_cloud" in fields:
        processor = PointCloudProcessor(camera, pointcloud, table_plane)
        specs["point_cloud"] = np.dtype((np.float32, (pointcloud.num_points, 6)))

    row_bytes = sum(src.nbytes for src in sources.values()) // len(timing)
    row_bytes += sum(spec.itemsize for spec in specs.values())
    if "hand_pointcloud" in fields:
        row_bytes += features.points.nbytes
    if hoi_template is not None:
        row_bytes += hoi_template["points_local"].nbytes
    batch_size = min(len(timing), MAX_BATCH_FRAMES, max(1, PROCESSING_BYTES // row_bytes))
    starts = range(0, len(timing), batch_size)
    # 视频仍按 Raw 行顺序解码，输出缓冲只需容纳一批中最多的入选行。
    capacity = np.add.reduceat(keep, starts).max() if specs else 0
    video = {name: np.empty(capacity, dtype=spec) for name, spec in specs.items()}
    images = _camera_rows(reader, timing, keep, camera, fields, processor)
    for start in starts:
        end = min(len(timing), start + batch_size)
        if video:
            batch = islice(images, end - start)
            for i, image in enumerate(frame for frame in batch if frame is not None):
                for name, buffer in video.items():
                    buffer[i] = image[name]
        selected = keep[start:end]
        rows = start + np.flatnonzero(selected)
        if not len(rows):
            continue
        block = {name: source[start:end] for name, source in sources.items()}
        if not selected.all():
            block = {name: values[selected] for name, values in block.items()}
        block.update({name: buffer[: len(rows)] for name, buffer in video.items()})
        if hoi_template is not None:
            block["object_pointcloud"] = transform_task_points(
                hoi_template, block.pop("object_pose_camera"), reader.camera_extrinsic
            )
        yield len(rows), _training_fields(block, features, rows)
