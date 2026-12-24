import json
import math
from functools import cache
from numbers import Real
from pathlib import Path

import numpy as np

from dexmani_real.geometry.camera import NATIVE_RGBD
from dexmani_real.geometry.pose import validate_rigid_transform
from dexmani_real.utils import reject_if, require


def read_camera_calibrations(path: Path, *, missing_ok: bool) -> dict:
    if missing_ok and not path.exists():
        return {}
    cameras = json.loads(path.read_text(encoding="utf-8"))
    require(isinstance(cameras, dict), "camera calibration JSON must be an object keyed by serial", TypeError)
    return cameras


def load_camera_transforms(path: Path, *, serial=None, optional=False):
    """一次实验只读一份标定。指定相机时提前核对，自动选相机时等实际序列号。"""
    cameras = read_camera_calibrations(path, missing_ok=optional)

    @cache
    def lookup(key: str) -> np.ndarray | None:
        if optional and key not in cameras:
            return None
        return validate_rigid_transform(cameras[key]["T_base_from_camera"], label=f"camera {key} T_base_from_camera")

    if serial is not None:
        lookup(serial)
    elif not cameras and not optional:
        raise ValueError(f"No camera calibrations in {path}")
    return lookup


def load_table_plane(plane_path: Path) -> tuple[float, float, float, float]:
    data = json.loads(plane_path.read_text(encoding="utf-8"))
    if not isinstance(data, dict) or data.get("depth_geometry") != NATIVE_RGBD:
        raise ValueError(f"{plane_path}: native depth required, rerun scripts/calibrate_table_plane.py")
    return normalize_table_plane([data.get(k) for k in "abcd"])


def normalize_table_plane(abcd: object) -> tuple[float, float, float, float]:
    if not isinstance(abcd, (list, tuple)) or len(abcd) != 4:
        raise ValueError("expected four plane coefficients")
    reject_if(any(isinstance(x, bool) or not isinstance(x, Real) for x in abcd), "non-numeric table plane")
    a, b, c, d = abcd
    try:
        norm = math.hypot(a, b, c)
        reject_if(not math.isfinite(norm) or norm <= 1e-09, "table plane must have a finite non-zero normal")
        # 单位法向重复读写时保留原系数，避免舍入误差不断改变归档和检查点。
        if abs(norm - 1.0) > 4 * math.ulp(1.0):
            a, b, c, d = a / norm, b / norm, c / norm, d / norm
        reject_if(not math.isfinite(d) or c <= 0, "table plane must have an upward normal and a finite offset")
    except OverflowError as exc:
        raise ValueError("table plane coefficients must be finite") from exc
    return a, b, c, d


def load_vr_transform(path: Path) -> np.ndarray:
    payload = json.loads(path.read_text(encoding="utf-8"))
    theta_deg = float(payload["theta_deg"])
    require(np.isfinite(theta_deg), "VR heading must be finite")
    # R_z(-theta) 将 VR FLU 前向映射到机器人基座 +X。
    theta = np.deg2rad(theta_deg)
    cosine, sine = np.cos(theta), np.sin(theta)
    return np.array([[cosine, sine, 0], [-sine, cosine, 0], [0, 0, 1]])
