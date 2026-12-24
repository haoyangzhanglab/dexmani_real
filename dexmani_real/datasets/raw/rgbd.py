from collections.abc import Collection
from fractions import Fraction
from pathlib import Path

import av
import numpy as np
from av.error import EOFError as VideoEOFError
from av.error import InvalidDataError

from dexmani_real.datasets.raw.schema import RawDataError, numeric_metadata_scalar, raw_input, require_raw
from dexmani_real.geometry import camera as geom
from dexmani_real.geometry.pose import validate_rigid_transform
from dexmani_real.utils import reject_if

# 视频使用微秒时间基，HDF5 保留原始纳秒。
RGB_TIME_BASE = Fraction(1, 1_000_000)


def rgb_pts(elapsed_ns: int) -> int:
    """相对首帧的时间就近取整到微秒，避免逐帧舍入累积误差。"""
    return (elapsed_ns + 500) // 1000


def camera_metadata(camera: geom.CameraSnapshot) -> dict[str, str | float | list[float]]:
    mode = "rgb" if camera.depth is None else geom.NATIVE_RGBD
    values: dict = {"camera_serial": camera.serial, "camera_payload_mode": mode}
    streams = {"color": camera.color}
    if camera.depth is not None:
        streams["depth"] = camera.depth.intrinsics
        values["depth_scale"] = camera.depth.scale_m
        values["camera_T_color_from_depth"] = camera.depth.T_color_from_depth.reshape(-1).tolist()
    for name, k in streams.items():
        values[f"camera_{name}_width"] = k.width
        values[f"camera_{name}_height"] = k.height
        values[f"camera_{name}_intrinsics"] = k.matrix().reshape(-1).tolist()
        values[f"camera_{name}_distortion_model"] = k.distortion_model
        values[f"camera_{name}_distortion_coeffs"] = list(k.distortion_coeffs)
    if camera.T_xarm_base_from_color is not None:
        values["camera_T_xarm_base_from_color"] = camera.T_xarm_base_from_color.reshape(-1).tolist()
    return values


def image_shape(meta, stream: str) -> tuple[int, int]:
    """视频使用彩色分辨率，原生深度只在投影到彩色相机后才共享该分辨率。"""
    height, width = (np.asarray(meta[f"camera_{stream}_{axis}"]).item() for axis in ("height", "width"))
    if any(type(size) is not int or size <= 0 for size in (height, width)):
        raise RawDataError(f"Raw {stream} dimensions must be positive integers")
    return height, width


def color_extrinsic(meta) -> np.ndarray:
    return np.asarray(meta["camera_T_xarm_base_from_color"]).reshape(4, 4)


@raw_input()
def camera_parameters(meta, fields: Collection[str], camera: geom.CameraSnapshot | None) -> dict[str, np.ndarray]:
    """优先复用投影时已校验的标定。单独导出矩阵时可以没有视频或畸变信息。"""
    intrinsic = transform = None
    if "camera_intrinsic" in fields:
        intrinsic = camera.color.matrix() if camera else geom.parse_camera_matrix(meta["camera_color_intrinsics"])
    if "camera_extrinsic" in fields:
        transform = camera.T_xarm_base_from_color if camera else None
        if transform is None:
            transform = validate_rigid_transform(color_extrinsic(meta), label="camera_T_xarm_base_from_color")
    return geom.camera_features(intrinsic=intrinsic, base_from_color=transform)


def intrinsics(meta, stream: str) -> geom.CameraIntrinsics:
    key = f"camera_{stream}_"
    height, width = image_shape(meta, stream)
    matrix = geom.parse_camera_matrix(meta[key + "intrinsics"])
    (fx, _, cx), (_, fy, cy), _ = matrix.tolist()
    model, coeffs = meta[key + "distortion_model"], np.asarray(meta[key + "distortion_coeffs"]).tolist()
    calibration = geom.CameraIntrinsics(width, height, fx, fy, cx, cy, model, coeffs)
    # 提前拒绝无法校正的畸变模型，避免解码整段视频后才发现。
    _ = calibration.has_distortion
    return calibration


def depth_calibration(meta) -> geom.DepthCalibration:
    mode = meta["camera_payload_mode"]
    require_raw(mode == geom.NATIVE_RGBD, f"expected {geom.NATIVE_RGBD}")
    transform = np.asarray(meta["camera_T_color_from_depth"]).reshape(4, 4)
    return geom.DepthCalibration(intrinsics(meta, "depth"), numeric_metadata_scalar(meta, "depth_scale"), transform)


def validate_camera_clocks(rows: np.ndarray) -> None:
    """允许复用同一张彩色图或深度图。帧号重复时必须沿用首次接收时间。"""
    if not np.array_equal(rows["timestamp_ns"], np.minimum(rows["rgb_timestamp_ns"], rows["depth_timestamp_ns"])):
        raise RawDataError("camera timestamp must be the earlier RGB-D source")
    # 原生时钟为 uint64。主机发布时间已检查为正，统一到无符号域，避免溢出或丢失纳秒精度。
    published = rows["available_ns"].astype(np.uint64)
    for identity, clock in (("color_frame_number", "rgb_timestamp_ns"), ("depth_frame_number", "depth_timestamp_ns")):
        ids, ts = rows[identity], rows[clock]
        require_raw(ids[0] >= 0 and (np.diff(ids) >= 0).all(), f"invalid {identity}")
        require_raw((ts[1:] >= ts[:-1]).all() and (ts <= published).all(), f"inconsistent camera clock {clock}")
        require_raw(np.array_equal(np.diff(ids) == 0, np.diff(ts) == 0), f"inconsistent camera clock {clock}")


def decode_frames(path: Path, camera: np.ndarray, *, color_shape: tuple[int, int], depth, needed):
    """按原生帧组而非视频帧编号迭代，未选中时跳过颜色转换和深度解压。"""
    try:
        with av.open(str(path), "r") as video:
            require_raw(video.streams.video, f"Raw {path}: missing video stream")
            stream = video.streams.video[0]
            reject_if(stream.time_base != RGB_TIME_BASE, f"invalid RGB clock: {path}", RawDataError)
            stream.thread_type, stream.thread_count = "AUTO", 4
            yield from _pair_frames(video.decode(stream), camera, path, color_shape, depth, needed)
    except (FileNotFoundError, InvalidDataError, VideoEOFError) as exc:
        raise RawDataError(f"{path}: {exc}") from exc


def _pair_frames(frames, camera, path, color_shape, depth, needed):
    first_ns = int(camera["rgb_timestamp_ns"][0])
    last_number = frame = rgb = None
    for i, capture in enumerate(camera):
        # RealSense 可能把一帧 RGB 配给相邻两帧深度。视频只保存每个彩色帧一次。
        if capture["color_frame_number"] != last_number:
            last_number, frame = capture["color_frame_number"], next(frames, None)
            pts = rgb_pts(int(capture["rgb_timestamp_ns"]) - first_ns)
            if frame is None or frame.pts != pts or (frame.height, frame.width) != color_shape:
                raise RawDataError(f"{path}: missing or mismatched RGB frame {i}")
            rgb = None
        require_raw(i + 1 != len(camera) or next(frames, None) is None, f"{path}: extra RGB frames")
        if needed is not None and not needed[i]:
            yield None
            continue
        if rgb is None:
            assert frame is not None
            rgb = frame.to_ndarray(format="rgb24")
        row = {"sequence_id": int(capture["sequence"]), "timestamp_ns": int(capture["timestamp_ns"]), "rgb": rgb}
        if depth is not None:
            row["depth"] = depth[i]
        yield row
