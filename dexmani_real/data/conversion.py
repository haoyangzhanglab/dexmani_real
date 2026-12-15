"""从 Raw 读取所选模态，按批次构造训练特征。这里不写入训练集。"""

from contextlib import contextmanager

import numpy as np
from av.error import EOFError as VideoEOFError
from av.error import InvalidDataError

from dexmani_real.data import schema
from dexmani_real.data.schema import RawDataError
from dexmani_real.geometry.camera import camera_features, init_undistort_maps, pinhole_depth, pinhole_rgb
from dexmani_real.perception.features import RGBD_FIELDS, RobotFeatures
from dexmani_real.perception.hoi import transform_task_points
from dexmani_real.perception.pointcloud import PointCloudProcessor

PROCESSING_BYTES = 64 * 1024 * 1024
MAX_BATCH_FRAMES = 128


def input_columns(features: RobotFeatures):
    """动作依赖提交目标与设备时钟，不要求读取实测关节。"""
    fields = features.fields
    columns = {name: name for name in features.joint_inputs}
    if "depth" in fields or "point_cloud" in fields:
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
    with raw_input():
        intrinsic = reader.camera_matrix if "camera_intrinsic" in fields else None
        transform = reader.camera_extrinsic if "camera_extrinsic" in fields else None
        camera = None
        if not RGBD_FIELDS.isdisjoint(fields):
            cloud = "point_cloud" in fields
            camera = reader.read_camera(include_depth=cloud or "depth" in fields, include_extrinsics=cloud)
            _ = camera.color.has_distortion  # 仅支持已有解投影/去畸变实现的模型。
            if cloud and camera.T_xarm_base_from_color is None:
                raise RawDataError("point_cloud requires camera extrinsics")
    parameters = camera_features(intrinsic=intrinsic, base_from_color=transform)
    return camera, {key: np.broadcast_to(x, (reader.num_frames, x.size)) for key, x in parameters.items()}


def action_features(reader, timing, features: RobotFeatures):
    """一次读取低维动作。只对新提交做 FK，段首必须有提交，因而索引不会跨段。"""
    if not features.has_actions:
        return {}
    with raw_input():
        targets, submitted = reader.read_actions(timing)
    if submitted.all():
        return features.actions(targets)
    starts = reader.segment_starts
    missing = starts[~submitted[starts]]
    if missing.size:
        raise RawDataError(f"Raw actions require a complete joint target at segment start row {missing[0]}")
    indices = submitted.cumsum() - 1
    return {name: array[indices] for name, array in features.actions(targets[submitted]).items()}


@contextmanager
def raw_input():
    """仅包围输入读取和输入校验，不包含输出写入或模型计算。"""
    try:
        yield
    except RawDataError:
        raise
    except (KeyError, ValueError, FileNotFoundError, InvalidDataError, VideoEOFError) as exc:
        raise RawDataError(str(exc)) from exc
    except OSError as exc:
        # HDF5 内容损坏；权限、磁盘等系统错误仍由调用方处理。
        if exc.errno is None and any(
            detail in str(exc).lower()
            for detail in (
                "file signature not found",
                "truncated file",
                "bad byte number in an address",
                "inflate() failed",
                "filter returned failure",
                "checksum",
            )
        ):
            raise RawDataError(str(exc)) from exc
        raise


def check_finite(name, values, start, *, error=RawDataError):
    valid = np.isfinite(values).reshape(len(values), -1).all(axis=1)
    if not valid.all():
        raise error(f"{name}: nonfinite values at row {start + valid.argmin()}")


def _video_batch(images, video, block, maps, processor, start, count):
    """逐控制行消费视频，只对新来源矫正 RGB 和重建点云。"""
    for i in range(count):
        with raw_input():
            rgb = next(images)
        if rgb is None:
            # 跨批次重复时，上一整块的末行仍在缓冲区中。
            for buffer in video.values():
                buffer[i] = buffer[i - 1]
            continue
        if "rgb" in video:
            video["rgb"][i] = pinhole_rgb(rgb, maps)
        if "point_cloud" in video:
            points = processor.process(block["depth"][i], rgb)
            if not len(points):
                raise RawDataError(f"point_cloud unavailable at row {start + i}")
            video["point_cloud"][i] = points
    block.update({name: buffer[:count] for name, buffer in video.items()})


def _training_fields(block, features, start):
    """区分无效实测值和计算出的无效特征。后者须中止本次导出。"""
    for name in features.joint_inputs:
        check_finite(name, block[name], start)
    block.update(features.measured(block))
    output = {name: block[name] for name in features.fields}
    for name, values in output.items():
        error = RawDataError if name in features.tactile_fields else ValueError
        if values.dtype.kind == "f":
            check_finite(f"canonical {name}", values, start, error=error)
        if name in ("point_cloud", "hand_pointcloud", "object_pointcloud"):
            empty = ~values[..., :3].any(axis=(1, 2))
            if empty.any():
                raise error(f"canonical {name}: all XYZ are zero at row {start + int(empty.argmax())}")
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
    images = reader.iter_rgb_frames(timing, skip_repeats=True) if video else None
    for start in range(0, len(timing), batch_size):
        end = min(len(timing), start + batch_size)
        with raw_input():
            block = {name: source[start:end] for name, source in sources.items()}
        if hoi_template is not None:
            block["object_pointcloud"] = transform_task_points(
                hoi_template, block.pop("object_pose_camera"), reader.camera_extrinsic
            )
        if images is not None:
            _video_batch(images, video, block, maps, processor, start, end - start)
        if "depth" in fields and maps is not None:
            for i, depth in enumerate(block["depth"]):
                block["depth"][i] = pinhole_depth(depth, maps)

        yield start, end, _training_fields(block, features, start)
        del block
