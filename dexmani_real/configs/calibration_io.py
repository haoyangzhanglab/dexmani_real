"""读取设备标定。坐标统一到机械臂基座系，平移单位为米。"""

import json
from collections.abc import Callable
from functools import cache
from pathlib import Path

import numpy as np

from dexmani_real.geometry.camera import NATIVE_RGBD
from dexmani_real.geometry.pose import validate_rigid_transform
from dexmani_real.paths import CAMERAS_PATH, PROJECT_DIR
from dexmani_real.utils.io import write_json


def _read_camera_calibrations(path: Path, *, missing_ok: bool) -> dict:
    try:
        cameras = json.loads(path.read_text(encoding="utf-8"))
    except FileNotFoundError:
        if missing_ok:
            return {}
        raise
    if not isinstance(cameras, dict):
        raise TypeError("camera calibration JSON must be an object keyed by serial")
    return cameras


def load_camera_transforms(
    path: str | Path | None, *, serial: str | None = None, optional: bool = False
) -> Callable[[str], np.ndarray | None]:
    """一次实验只读一份标定。指定相机时提前核对，自动选相机时等实际序列号。"""
    missing_ok = optional and path is None
    source = CAMERAS_PATH if path is None else Path(path).expanduser()
    cameras = _read_camera_calibrations(source, missing_ok=missing_ok)

    @cache
    def lookup(key: str) -> np.ndarray | None:
        if missing_ok and key not in cameras:
            return None
        return validate_rigid_transform(cameras[key]["T_base_from_camera"], label=f"camera {key} T_base_from_camera")

    if serial is not None:
        lookup(serial)
    elif not cameras and not missing_ok:
        raise ValueError(f"No camera calibrations in {source}")
    return lookup


def save_camera_calibration(
    T_base_from_camera: np.ndarray,
    serial: str,
    json_path: Path,
    *,
    calibration_capture: dict[str, object],
    check_abort: Callable[[], None],
) -> None:
    """保存来自已连接相机、经求解器验证的外参及标定信息。"""
    cameras = _read_camera_calibrations(json_path, missing_ok=True)
    cameras[serial] = {"T_base_from_camera": T_base_from_camera.tolist(), "calibration_capture": calibration_capture}
    write_json(cameras, json_path, check_abort=check_abort)


def resolve_table_plane_path(value: str | Path | None) -> Path:
    if value is None:
        raise RuntimeError("runtime table calibration has no table_plane_path")
    if not isinstance(value, (str, Path)) or not str(value).strip():
        raise ValueError("table_plane_path must be a non-empty path")
    path = Path(value).expanduser()
    if not path.is_absolute():
        path = PROJECT_DIR / path
    return path.resolve()


def load_table_plane(path: str | Path | None) -> tuple[float, float, float, float]:
    plane_path = resolve_table_plane_path(path)
    data = json.loads(plane_path.read_text(encoding="utf-8"))
    if data.get("depth_geometry") != NATIVE_RGBD:
        raise ValueError(f"{plane_path}: native depth required, rerun scripts/calibrate_table_plane.py")
    plane = np.asarray([data[k] for k in "abcd"], dtype=np.float64)
    if plane.shape != (4,) or not np.isfinite(plane).all():
        raise ValueError("table plane must contain four finite coefficients")
    norm = np.linalg.norm(plane[:3])
    if norm <= 1e-9 or plane[2] / norm <= 0:
        raise ValueError("table plane must have an upward non-zero normal")
    # 法向长度已在浮点精度内等于 1 时，直接复用原系数。
    if abs(norm - 1.0) > np.finfo(float).eps:
        plane = plane / norm
    a, b, c, d = plane
    return float(a), float(b), float(c), float(d)


def load_vr_transform(path: str | Path) -> np.ndarray:
    """从有限朝向角构造机器人基座对齐旋转。"""
    payload = json.loads(Path(path).read_text(encoding="utf-8"))
    theta_deg = float(payload["theta_deg"])
    if not np.isfinite(theta_deg):
        raise ValueError("VR heading must be finite")
    # R_z(-theta) 将 VR FLU 前向映射到机器人基座 +X。
    theta = np.deg2rad(theta_deg)
    cosine, sine = np.cos(theta), np.sin(theta)
    return np.array([[cosine, sine, 0], [-sine, cosine, 0], [0, 0, 1]])
