"""从 Raw 读取所选模态，按批次构造训练特征。这里不写入训练集。"""

from itertools import islice

import numpy as np

from dexmani_real.geometry.camera import DepthProjector, camera_features, init_undistort_maps, pinhole_rgb
from dexmani_real.perception.features import RGBD_FIELDS, RobotFeatures
from dexmani_real.perception.hoi import transform_task_points
from dexmani_real.perception.pointcloud import PointCloudProcessor
from dexmani_real.storage import schema
from dexmani_real.storage.schema import RawDataError

PROCESSING_BYTES = 16 * 1024 * 1024
MAX_BATCH_FRAMES = 128


def read_inputs(reader, features: RobotFeatures):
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
    timing = reader.read_timing(source_clocks=clocks)

    intrinsic = reader.camera_matrix if "camera_intrinsic" in fields else None
    transform = reader.camera_extrinsic if "camera_extrinsic" in fields else None
    camera = None
    if images:
        if "point_cloud" in fields or "object_pointcloud" in fields:
            camera = reader.calibrated_camera
        else:
            camera = reader.read_camera(include_depth="depth" in fields, include_extrinsics=False)
        with schema.raw_input():
            _ = camera.color.has_distortion
    for name, vector in camera_features(intrinsic=intrinsic, base_from_color=transform).items():
        columns[name] = np.broadcast_to(vector, (len(timing), vector.size))
    return timing, camera, columns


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


def _camera_rows(reader, timing, keep, camera, fields, processor, image_rows, *, strict):
    """按视频顺序只转换一次。回补后可能再次用到旧锚点，最后一次引用时释放。"""
    need_rgb = "rgb" in fields or processor is not None
    maps = init_undistort_maps(camera.color) if need_rgb else None
    projector = processor.projector if processor is not None else None
    if projector is None and "depth" in fields:
        projector = DepthProjector(camera)
    last_use = np.full(len(keep), -1, dtype=np.intp)
    np.maximum.at(last_use, image_rows[keep], np.flatnonzero(keep))
    needed = last_use >= 0
    if need_rgb:
        frames = reader.iter_camera_frames(timing, include_depth=projector is not None, needed=needed)
    else:
        depth = reader["depth"]
        frames = ({"depth": depth[i]} if read else None for i, read in enumerate(needed))

    pending: dict[int, dict] = {}
    for i, frame in enumerate(frames):
        # 即使过滤了当前控制行也要核对 PTS，它还可能是后续行的配图。
        if frame is not None:
            image = {}
            if need_rgb:
                rgb = pinhole_rgb(frame["rgb"], maps)
                if "rgb" in fields:
                    image["rgb"] = rgb
            if projector is not None:
                projection = projector.project(frame["depth"])
                if "depth" in fields:
                    image["depth"] = projection.color_counts()
                if processor is not None:
                    points = processor.process_projected(projection, rgb)
                    if len(points):
                        image["point_cloud"] = points
                    elif strict:
                        raise RawDataError(f"point_cloud unavailable at row {i}")
                    else:
                        image.clear()
            pending[i] = image
        if not keep[i]:
            yield None
            continue
        src = image_rows[i]
        yield pending.pop(src) if i == last_use[src] else pending[src]


def feature_batches(
    reader, timing, sources, camera, features, pointcloud, table_plane, *, keep, hoi, image_rows, strict=False
):
    """逐块返回实际写入的 Raw 行号与特征。相机缓冲在下一次迭代前有效。"""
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
    if hoi is not None:
        row_bytes += hoi.template["points_local"].nbytes
    batch_size = min(len(timing), MAX_BATCH_FRAMES, max(1, PROCESSING_BYTES // row_bytes))
    starts = range(0, len(timing), batch_size)
    # 视频仍按 Raw 行顺序解码，输出缓冲只需容纳一批中最多的入选行。
    video = {name: np.empty(batch_size, dtype=spec) for name, spec in specs.items()}
    images = _camera_rows(reader, timing, keep, camera, fields, processor, image_rows, strict=strict)
    for start in starts:
        end = min(len(timing), start + batch_size)
        selected = keep[start:end]
        if video:
            selected = np.zeros(end - start, dtype=bool)
            count = 0
            for i, image in enumerate(islice(images, end - start)):
                if image:
                    selected[i] = True
                    for name, buffer in video.items():
                        buffer[count] = image[name]
                    count += 1
        rows = start + np.flatnonzero(selected)
        if not len(rows):
            continue
        block = {name: source[start:end] for name, source in sources.items()}
        if not selected.all():
            block = {name: values[selected] for name, values in block.items()}
        block.update({name: buffer[: len(rows)] for name, buffer in video.items()})
        if hoi is not None:
            block["object_pointcloud"] = transform_task_points(hoi.template, hoi.poses[rows], reader.camera_extrinsic)
        yield rows, _training_fields(block, features, rows)
