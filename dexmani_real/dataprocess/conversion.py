"""从 Raw 读取所选模态，按批次构造训练特征。这里不写入训练集。"""

import numpy as np

from dexmani_real.geometry.camera import camera_features, init_undistort_maps, pinhole_depth, pinhole_rgb
from dexmani_real.perception.features import RGBD_FIELDS, RobotFeatures
from dexmani_real.perception.hoi import transform_task_points
from dexmani_real.perception.pointcloud import PointCloudProcessor
from dexmani_real.storage import schema
from dexmani_real.storage.schema import RawDataError

PROCESSING_BYTES = 16 * 1024 * 1024
MAX_BATCH_FRAMES = 128


def input_columns(features: RobotFeatures):
    """动作依赖提交目标与设备时钟，不要求读取实测关节。"""
    fields = features.fields
    columns = {name: name for name in features.joint_inputs}
    if "depth" in fields:
        columns["depth"] = "depth"
    joints = schema.ACTION_TARGET_FIELDS if features.has_actions else features.joint_inputs
    clocks = {f"{schema.JOINT_DEVICE[name]}_ns" for name in joints}
    for name, channel in features.tactile_fields.items():
        columns[name] = schema.TACTILE_DATASETS[channel]
        clocks.add(f"tactile_{channel}_ns")
    if "object_pointcloud" in fields or not RGBD_FIELDS.isdisjoint(fields):
        clocks.add("camera_ns")
    return columns, sorted(clocks)


def read_camera_inputs(reader, fields):
    """先校验所需的 Raw 标定，再计算策略特征。无相机依赖的实验不访问相机元数据。"""
    intrinsic = reader.camera_matrix if "camera_intrinsic" in fields else None
    transform = reader.camera_extrinsic if "camera_extrinsic" in fields else None
    camera = None
    if not RGBD_FIELDS.isdisjoint(fields):
        if "point_cloud" in fields or "object_pointcloud" in fields:
            camera = reader.calibrated_camera
        else:
            camera = reader.read_camera(include_depth="depth" in fields, include_extrinsics=False)
        _ = camera.color.has_distortion
    parameters = camera_features(intrinsic=intrinsic, base_from_color=transform)
    return camera, {name: np.broadcast_to(v, (reader.num_frames, v.size)) for name, v in parameters.items()}


def action_features(targets, submitted, starts, features: RobotFeatures):
    """只对新提交做 FK。每段从完整提交开始，段内缺失行复用最近一次目标。"""
    if submitted.all():
        return features.actions(targets)
    missing = starts[~submitted[starts]]
    if missing.size:
        raise RawDataError(f"Raw actions require a complete joint target at segment start row {missing[0]}")
    indices = submitted.cumsum() - 1
    return {name: array[indices] for name, array in features.actions(targets[submitted]).items()}


def check_finite(name, values, start, *, error=RawDataError):
    valid = np.isfinite(values).reshape(len(values), -1).all(axis=1)
    if not valid.all():
        raise error(f"{name}: nonfinite values at row {start + valid.argmin()}")


def _video_batch(frames, video, block, maps, processor, start, count):
    """逐控制行消费视频，只对新来源矫正 RGB 和重建点云。"""
    for i in range(count):
        frame = next(frames)
        if frame is None:
            # 跨批次重复时，上一整块的末行仍在缓冲区中。
            for buffer in video.values():
                buffer[i] = buffer[i - 1]
            continue
        if "rgb" in video:
            video["rgb"][i] = pinhole_rgb(frame["rgb"], maps)
        if processor is not None:
            # 同时导出深度时复用当前批次。只导出点云时按来源解压一帧。
            raw = block["depth"][i] if "depth" in block else frame["depth"]
            points = processor.process(raw, frame["rgb"])
            if not len(points):
                raise RawDataError(f"point_cloud unavailable at row {start + i}")
            video["point_cloud"][i] = points
    block.update({name: buffer[:count] for name, buffer in video.items()})


def _training_fields(block, features, start):
    """区分无效实测值和计算出的无效特征。后者须中止本次导出。"""
    for name in features.fk_inputs:
        check_finite(name, block[name], start)
    block.update(features.measured(block))
    output = {name: block[name] for name in features.fields}
    for name, values in output.items():
        # 相机参数在广播前检查，物体点云在变换时检查。
        if values.dtype.kind == "f" and name not in ("camera_intrinsic", "camera_extrinsic", "object_pointcloud"):
            error = RawDataError if name in features.tactile_fields or name == "joint_state" else ValueError
            check_finite(f"canonical {name}", values, start, error=error)
        if name in ("point_cloud", "hand_pointcloud", "object_pointcloud"):
            empty = ~values[..., :3].any(axis=(1, 2))
            if empty.any():
                raise ValueError(f"canonical {name}: all XYZ are zero at row {start + int(empty.argmax())}")
    return output


def feature_batches(reader, timing, sources, camera, features, pointcloud, table_plane, *, hoi_template=None):
    """逐块产出策略特征。视频缓冲仅在下一次迭代前有效，按来源去重跨越批次边界。"""
    fields = features.fields
    processor = None
    video_specs: dict[str, np.dtype] = {}
    maps = init_undistort_maps(camera.color) if "rgb" in fields or "depth" in fields else None
    if "rgb" in fields:
        video_specs["rgb"] = np.dtype((np.uint8, (*reader.image_shape, 3)))
    if "point_cloud" in fields:
        processor = PointCloudProcessor(camera, pointcloud, table_plane)
        video_specs["point_cloud"] = np.dtype((np.float32, (pointcloud.num_points, 6)))

    # nbytes 是逻辑大小，HDF5 和广播视图都无需实际读取。仅关节时不访问图像元数据。
    row_bytes = sum(src.nbytes for src in sources.values()) // len(timing)
    row_bytes += sum(spec.itemsize for spec in video_specs.values())
    if "hand_pointcloud" in fields:
        row_bytes += features.points.nbytes
    if hoi_template is not None:
        row_bytes += hoi_template["points_local"].nbytes
    batch_size = min(len(timing), MAX_BATCH_FRAMES, max(1, PROCESSING_BYTES // row_bytes))
    video = {name: np.empty(batch_size, dtype=spec) for name, spec in video_specs.items()}
    frames = (
        reader.iter_camera_frames(timing, include_depth=processor is not None and "depth" not in fields)
        if video
        else None
    )
    for start in range(0, len(timing), batch_size):
        end = min(len(timing), start + batch_size)
        block = {name: source[start:end] for name, source in sources.items()}
        if hoi_template is not None:
            block["object_pointcloud"] = transform_task_points(
                hoi_template, block.pop("object_pose_camera"), reader.camera_extrinsic
            )
        if frames is not None:
            _video_batch(frames, video, block, maps, processor, start, end - start)
        if "depth" in fields and maps is not None:
            for i, depth in enumerate(block["depth"]):
                block["depth"][i] = pinhole_depth(depth, maps)

        yield start, end, _training_fields(block, features, start)
        del block
