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

def rgb_pts(elapsed_ns: int) -> int:
    # 按相对首帧的时间取整，避免逐帧舍入累积误差。
    return (elapsed_ns + 500) // 1000

def camera_metadata(camera: geom.CameraSnapshot) -> dict[str, str | float | list[float]]:
    mode = "rgb" if camera.depth is None else geom.NATIVE_RGBD
    values: dict = {"camera_serial": camera.serial, "camera_payload_mode": mode}
    streams = {"color": camera.color}
    if camera.depth is not None:
        streams["depth"], values["depth_scale"] = camera.depth.intrinsics, camera.depth.scale_m
        values["camera_T_color_from_depth"] = camera.depth.T_color_from_depth.reshape(-1).tolist()

    for name, intrinsics in streams.items():
        values[f"camera_{name}_width"], values[f"camera_{name}_height"] = intrinsics.width, intrinsics.height
        values[f"camera_{name}_intrinsics"] = intrinsics.matrix().reshape(-1).tolist()
        values[f"camera_{name}_distortion_model"] = intrinsics.distortion_model
        values[f"camera_{name}_distortion_coeffs"] = list(intrinsics.distortion_coeffs)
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
    color_from_depth = np.asarray(meta["camera_T_color_from_depth"]).reshape(4, 4)
    depth = geom.DepthCalibration(_intrinsics(meta, "depth"), numeric_metadata_scalar(meta, "depth_scale"), color_from_depth)

    extrinsic = meta.get("camera_T_xarm_base_from_color")
    base_from_color = np.asarray(extrinsic).reshape(4, 4) if extrinsic is not None else None
    return geom.CameraSnapshot(meta["camera_serial"], _intrinsics(meta, "color"), depth, base_from_color)

def validate_camera_clocks(rows: np.ndarray) -> None:
    """允许复用同一张彩色图或深度图。帧号重复时必须沿用首次接收时间。"""
    require_raw(
        np.array_equal(rows["timestamp_ns"], np.minimum(rows["rgb_timestamp_ns"], rows["depth_timestamp_ns"])),
        "RGB-D clock",
    )

    # 发布时间已校验为正，统一到 uint64 保留纳秒精度。
    published_ns = rows["available_ns"].astype(np.uint64)
    for identity, clock in (("color_frame_number", "rgb_timestamp_ns"), ("depth_frame_number", "depth_timestamp_ns")):
        frame_ids, received_ns = rows[identity], rows[clock]
        frame_step = np.diff(frame_ids)
        require_raw(frame_ids[0] >= 0 and (frame_step >= 0).all(), f"invalid {identity}")
        repeats_match = np.array_equal(frame_step == 0, received_ns[1:] == received_ns[:-1])
        require_raw(
            repeats_match and (received_ns[1:] >= received_ns[:-1]).all() and (received_ns <= published_ns).all(),
            f"inconsistent camera clock {clock}",
        )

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
    first_rgb_ns = int(camera["rgb_timestamp_ns"][0])
    last_color_number = frame = rgb = None
    for row, capture in enumerate(camera):
        # 相邻深度帧可共用同一张 RGB，视频只保存一次。
        if capture["color_frame_number"] != last_color_number:
            last_color_number, frame = capture["color_frame_number"], next(frames, None)
            expected_pts = rgb_pts(int(capture["rgb_timestamp_ns"]) - first_rgb_ns)
            require_raw(
                frame and frame.pts == expected_pts and (frame.height, frame.width) == color_shape,
                f"{path}: invalid RGB frame {row}",
            )
            rgb = None

        with raw_input():
            depth_frame = depth[row]
        if not needed[row]:
            yield None
            continue

        if rgb is None:
            assert frame is not None
            rgb = frame.to_ndarray(format="rgb24")
        yield {
            "sequence_id": int(capture["sequence"]),
            "timestamp_ns": int(capture["timestamp_ns"]),
            "rgb": rgb,
            "depth": depth_frame,
        }
    require_raw(next(frames, None) is None, f"{path}: extra RGB frames")
