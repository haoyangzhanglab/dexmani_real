"""读取设备标定。坐标统一到机械臂基座系，平移单位为米。"""

import json
import math
from collections.abc import Callable
from functools import cache
from numbers import Real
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
    cameras = _read_camera_calibrations(json_path, missing_ok=True)
    cameras[serial] = {"T_base_from_camera": T_base_from_camera.tolist(), "calibration_capture": calibration_capture}
    write_json(cameras, json_path, check_abort=check_abort)


def resolve_table_plane_path(value: str | Path | None) -> Path:
    if value is None:
        raise RuntimeError("runtime table calibration has no table_plane_path")
    path = Path(value).expanduser()
    return (PROJECT_DIR / path).resolve()


def load_table_plane(path: str | Path | None) -> tuple[float, float, float, float]:
    plane_path = resolve_table_plane_path(path)
    data = json.loads(plane_path.read_text(encoding="utf-8"))
    if not isinstance(data, dict) or data.get("depth_geometry") != NATIVE_RGBD:
        raise ValueError(f"{plane_path}: native depth required, rerun scripts/calibrate_table_plane.py")
    return normalize_table_plane([data.get(k) for k in "abcd"])


def normalize_table_plane(abcd: object) -> tuple[float, float, float, float]:
    if not isinstance(abcd, (list, tuple)) or len(abcd) != 4:
        raise ValueError("table plane must contain four numeric coefficients")
    if any(isinstance(x, bool) or not isinstance(x, Real) for x in abcd):
        raise ValueError("table plane coefficients must be numeric")
    a, b, c, d = abcd
    try:
        norm = math.hypot(a, b, c)
        if not math.isfinite(norm) or norm <= 1e-9:
            raise ValueError("table plane must have a finite non-zero normal")
        # 单位法向重复读写时保留原系数，避免舍入误差不断改变归档和检查点。
        if abs(norm - 1.0) > 4 * math.ulp(1.0):
            a, b, c, d = a / norm, b / norm, c / norm, d / norm
        if not math.isfinite(d) or c <= 0:
            raise ValueError("table plane must have an upward normal and a finite offset")
    except OverflowError as exc:
        raise ValueError("table plane coefficients must be finite") from exc
    return a, b, c, d


def load_vr_transform(path: str | Path) -> np.ndarray:
    payload = json.loads(Path(path).read_text(encoding="utf-8"))
    theta_deg = float(payload["theta_deg"])
    if not np.isfinite(theta_deg):
        raise ValueError("VR heading must be finite")
    # R_z(-theta) 将 VR FLU 前向映射到机器人基座 +X。
    theta = np.deg2rad(theta_deg)
    cosine, sine = np.cos(theta), np.sin(theta)
    return np.array([[cosine, sine, 0], [-sine, cosine, 0], [0, 0, 1]])
