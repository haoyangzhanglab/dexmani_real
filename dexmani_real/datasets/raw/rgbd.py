from fractions import Fraction
from pathlib import Path
import av
import numpy as np
from av.error import EOFError as VideoEOFError
from av.error import InvalidDataError
from dexmani_real.datasets.raw.schema import RawDataError, numeric_metadata_scalar, raw_input, require_raw
from dexmani_real.geometry import camera as geom
from dexmani_real.utils import reject_if

RGB_TIME_BASE = Fraction(1, 1_000_000)  # 视频使用微秒时间基，HDF5 保留原始纳秒。

def rgb_pts(elapsed_ns: int) -> int:  # 相对首帧的时间就近取整到微秒，避免逐帧舍入累积误差。
    return (elapsed_ns + 500) // 1000

def camera_metadata(camera: geom.CameraSnapshot) -> dict[str, str | float | list[float]]:
    mode = "rgb" if camera.depth is None else geom.NATIVE_RGBD
    values: dict = {"camera_serial": camera.serial, "camera_payload_mode": mode}
    streams = {"color": camera.color}
    if camera.depth is not None:
        streams["depth"], values["depth_scale"] = camera.depth.intrinsics, camera.depth.scale_m
        values["camera_T_color_from_depth"] = camera.depth.T_color_from_depth.reshape(-1).tolist()
    for name, k in streams.items():
        values[f"camera_{name}_width"], values[f"camera_{name}_height"] = k.width, k.height
        values[f"camera_{name}_intrinsics"] = k.matrix().reshape(-1).tolist()
        values[f"camera_{name}_distortion_model"] = k.distortion_model
        values[f"camera_{name}_distortion_coeffs"] = list(k.distortion_coeffs)
    if camera.T_xarm_base_from_color is not None:
        values["camera_T_xarm_base_from_color"] = camera.T_xarm_base_from_color.reshape(-1).tolist()
    return values

def _intrinsics(meta, stream: str) -> geom.CameraIntrinsics:
    key = f"camera_{stream}_"
    width, height = (np.asarray(meta[key + axis]).item() for axis in ("width", "height"))
    matrix = np.asarray(meta[key + "intrinsics"]).reshape(3, 3)
    require_raw(matrix.dtype.kind in "fiu", "camera intrinsics must contain numeric values")
    (fx, _, cx), (_, fy, cy), _ = matrix
    model, coeffs = meta[key + "distortion_model"], np.asarray(meta[key + "distortion_coeffs"]).tolist()
    intrinsics = geom.CameraIntrinsics(width, height, fx, fy, cx, cy, model, coeffs)
    require_raw(np.allclose(matrix, intrinsics.matrix(), rtol=0, atol=1e-9), "expected pinhole matrix")
    return intrinsics

def recorded_camera(meta) -> geom.CameraSnapshot:
    require_raw(meta["camera_payload_mode"] == geom.NATIVE_RGBD, f"expected {geom.NATIVE_RGBD}")
    transform = np.asarray(meta["camera_T_color_from_depth"]).reshape(4, 4)
    depth = geom.DepthCalibration(_intrinsics(meta, "depth"), numeric_metadata_scalar(meta, "depth_scale"), transform)
    extrinsic = meta.get("camera_T_xarm_base_from_color")
    base_from_color = np.asarray(extrinsic).reshape(4, 4) if extrinsic is not None else None
    return geom.CameraSnapshot(meta["camera_serial"], _intrinsics(meta, "color"), depth, base_from_color)

def validate_camera_clocks(rows: np.ndarray) -> None:
    """允许复用同一张彩色图或深度图。帧号重复时必须沿用首次接收时间。"""
    require_raw(np.array_equal(rows["timestamp_ns"], np.minimum(rows["rgb_timestamp_ns"], rows["depth_timestamp_ns"])),
                "RGB-D clock")
    published = rows["available_ns"].astype(np.uint64)  # 发布时间已校验为正，统一到 uint64 保留纳秒精度。
    for identity, clock in (("color_frame_number", "rgb_timestamp_ns"), ("depth_frame_number", "depth_timestamp_ns")):
        ids, ts = rows[identity], rows[clock]
        step = np.diff(ids)
        require_raw(ids[0] >= 0 and (step >= 0).all(), f"invalid {identity}")
        paired = np.array_equal(step == 0, ts[1:] == ts[:-1])
        require_raw(paired and (ts[1:] >= ts[:-1]).all() and (ts <= published).all(), f"inconsistent camera clock {clock}")

def decode_frames(path: Path, camera: np.ndarray, color_shape: tuple[int, int], depth, needed):
    """按相机帧组迭代，未选中时仍核对视频和深度载荷。"""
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
        if capture["color_frame_number"] != last_number:  # RealSense 可能把一帧 RGB 配给相邻两帧深度。视频只保存每个彩色帧一次。
            last_number, frame = capture["color_frame_number"], next(frames, None)
            pts = rgb_pts(int(capture["rgb_timestamp_ns"]) - first_ns)
            require_raw(frame and frame.pts == pts and (frame.height, frame.width) == color_shape, f"{path}: invalid RGB frame {i}")
            rgb = None
        with raw_input():
            depth_frame = depth[i]
        if not needed[i]:
            yield None
            continue
        if rgb is None:
            assert frame is not None
            rgb = frame.to_ndarray(format="rgb24")
        yield {
            "sequence_id": int(capture["sequence"]), "timestamp_ns": int(capture["timestamp_ns"]), "rgb": rgb, "depth": depth_frame
        }
    require_raw(next(frames, None) is None, f"{path}: extra RGB frames")
