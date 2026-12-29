from contextlib import contextmanager
from fractions import Fraction
from pathlib import Path
import av
import numpy as np
from av.error import EOFError as VideoEOFError
from av.error import InvalidDataError
from dexmani_real.datasets.raw.schema import RawDataError, numeric_metadata_scalar, raw_input, require_raw
from dexmani_real.geometry import camera as geom

RGB_TIME_BASE = Fraction(1, 1_000_000)  # 视频使用微秒时间基，HDF5 保留原始纳秒。

def rgb_pts(elapsed_ns: int) -> int:
    # 按相对首帧的时间取整，避免逐帧舍入累积误差。
    return (elapsed_ns + 500) // 1000

def _intrinsics(meta, stream: str) -> geom.CameraIntrinsics:
    key = f"camera_{stream}_"
    width, height = (np.asarray(meta[key + axis]).item() for axis in ("width", "height"))
    K = np.reshape(meta[key + "intrinsics"], (3, 3))
    require_raw(K.dtype.kind in "fiu", "camera intrinsics must contain numeric values")

    (fx, _, cx), (_, fy, cy), _ = K
    model = meta[key + "distortion_model"]
    coeffs = np.asarray(meta[key + "distortion_coeffs"]).tolist()
    intrinsics = geom.CameraIntrinsics(width, height, fx, fy, cx, cy, model, coeffs)
    require_raw(np.allclose(K, intrinsics.matrix(), rtol=0, atol=1e-9), "expected pinhole matrix")
    return intrinsics

def recorded_camera(meta) -> geom.CameraSnapshot:
    require_raw(meta["camera_payload_mode"] == geom.NATIVE_RGBD, f"expected {geom.NATIVE_RGBD}")
    T_color_from_depth = np.reshape(meta["camera_T_color_from_depth"], (4, 4))
    depth = geom.DepthCalibration(
        _intrinsics(meta, "depth"),
        numeric_metadata_scalar(meta, "depth_scale"),
        T_color_from_depth,
    )

    extrinsic = meta.get("camera_T_xarm_base_from_color")
    T_base_from_color = np.reshape(extrinsic, (4, 4)) if extrinsic is not None else None
    return geom.CameraSnapshot(meta["camera_serial"], _intrinsics(meta, "color"), depth, T_base_from_color)

def validate_camera_clocks(rows: np.ndarray) -> None:
    """允许复用同一张彩色图或深度图。帧号重复时必须沿用首次接收时间。"""
    require_raw(
        np.array_equal(rows["timestamp_ns"], np.minimum(rows["rgb_timestamp_ns"], rows["depth_timestamp_ns"])),
        "RGB-D clock",
    )

    # 发布时间已校验为正，用同字节序的无符号视图避免与帧时间比较时升为浮点数。
    published_ns = rows["available_ns"].view("<u8")
    for frame_key, time_key in (
        ("color_frame_number", "rgb_timestamp_ns"),
        ("depth_frame_number", "depth_timestamp_ns"),
    ):
        frame_ids, received_ns = rows[frame_key], rows[time_key]
        require_raw(frame_ids[0] >= 0 and (frame_ids[1:] >= frame_ids[:-1]).all(), f"invalid {frame_key}")

        repeats_match = np.array_equal(frame_ids[1:] == frame_ids[:-1], received_ns[1:] == received_ns[:-1])
        require_raw(
            repeats_match
            and (received_ns[1:] >= received_ns[:-1]).all()
            and (received_ns <= published_ns).all(),
            f"inconsistent camera clock {time_key}",
        )

@contextmanager
def _rgb_frames(path: Path):
    try:
        with av.open(str(path), "r") as video:
            require_raw(video.streams.video, f"Raw {path}: missing video stream")
            stream = video.streams.video[0]
            require_raw(stream.time_base == RGB_TIME_BASE, f"invalid RGB clock: {path}")
            stream.thread_type, stream.thread_count = "AUTO", 4
            yield video.decode(stream)
    except (FileNotFoundError, InvalidDataError, VideoEOFError) as exc:
        raise RawDataError(f"{path}: {exc}") from exc

def decode_frames(path: Path, camera: np.ndarray, color_shape: tuple[int, int], depth, needed, *, needs_rgb: bool):
    """即使不取 RGB 数组，仍解码并核对整段视频和深度载荷。"""
    first_rgb_ns = int(camera["rgb_timestamp_ns"][0])
    last_color_number = None
    with _rgb_frames(path) as frames:
        for row, capture in enumerate(camera):
            # 相邻深度帧可共用同一张 RGB，视频只保存一次。
            if capture["color_frame_number"] != last_color_number:
                last_color_number = capture["color_frame_number"]
                decoded = next(frames, None)
                expected_pts = rgb_pts(int(capture["rgb_timestamp_ns"]) - first_rgb_ns)
                if decoded is None or decoded.pts != expected_pts or (decoded.height, decoded.width) != color_shape:
                    raise RawDataError(f"{path}: invalid RGB frame {row}")
                frame, rgb = decoded, None

            with raw_input():
                depth_frame = depth[row]
            if not needed[row]:
                yield None
                continue

            if needs_rgb and rgb is None:
                rgb = frame.to_ndarray(format="rgb24")
            yield {
                "sequence_id": int(capture["sequence"]),
                "timestamp_ns": int(capture["timestamp_ns"]),
                "rgb": rgb,
                "depth": depth_frame,
            }

        require_raw(next(frames, None) is None, f"{path}: extra RGB frames")
