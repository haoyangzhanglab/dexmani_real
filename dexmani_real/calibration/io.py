import json
import math
from collections.abc import Callable
from dataclasses import replace
from functools import cache
from pathlib import Path
import numpy as np
from pydantic import StrictFloat, TypeAdapter
from dexmani_real.configs import RULES
from dexmani_real.configs.real import RealConfig
from dexmani_real.geometry.camera import NATIVE_RGBD, CameraSnapshot
from dexmani_real.geometry.pose import validate_rigid_transform
from dexmani_real.utils import reject_if, require

def read_camera_calibrations(path: Path, *, missing_ok: bool) -> dict:
    if missing_ok and not path.exists():
        return {}
    cameras = json.loads(path.read_text(encoding="utf-8"))
    require(isinstance(cameras, dict), "camera calibration JSON must be an object keyed by serial", TypeError)
    return cameras

def load_camera_transforms(
    path: Path,
    *,
    serial=None,
    optional=False,
) -> Callable[[CameraSnapshot], CameraSnapshot]:
    """一次实验只读一份标定。指定相机时提前核对，自动选相机时等实际序列号。"""
    cameras = read_camera_calibrations(path, missing_ok=optional)

    @cache
    def lookup(key: str) -> np.ndarray | None:
        if optional and key not in cameras:
            return None
        return validate_rigid_transform(
            cameras[key]["T_base_from_camera"],
            label=f"camera {key} T_base_from_camera",
        )

    def apply(snapshot: CameraSnapshot) -> CameraSnapshot:
        return replace(snapshot, T_xarm_base_from_color=lookup(snapshot.serial))

    if serial is not None:
        lookup(serial)
    reject_if(not cameras and not optional, f"No camera calibrations in {path}")
    return apply

def load_pointcloud_plane(runtime: RealConfig) -> tuple[float, float, float, float] | None:
    if not runtime.pointcloud.remove_table:
        return None
    return _read_plane(runtime.environment.calibration_root)[0]

def _read_plane(root: Path):
    path = root / "table_plane.json"
    data = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(data, dict) or data.get("depth_geometry") != NATIVE_RGBD:
        raise ValueError(f"{path}: native depth required, rerun scripts/calibrate_table_plane.py")
    return normalize_table_plane([data.get(k) for k in "abcd"]), data

def load_home_plane(root: Path, config) -> np.ndarray:
    """每次 HOME 复核桌面拟合和标定时使用的相机外参。"""
    plane, data = _read_plane(root)
    require(plane[2] >= math.cos(math.radians(config.max_tilt_deg)), "HOME table tilt exceeds calibration limit")
    fit = data["fit"]
    require(config.min_inlier_ratio <= fit["inlier_ratio"] <= 1, "invalid table inlier ratio")
    require(0 <= fit["rms_residual_m"] <= config.inlier_distance_m, "invalid table residual")

    serial = data["camera_serial"]
    cameras = read_camera_calibrations(root / "cameras.json", missing_ok=False)
    require(serial in cameras, "unknown table camera")
    calibrated = validate_rigid_transform(data["T_base_from_camera"], label="table camera")
    current = validate_rigid_transform(cameras[serial]["T_base_from_camera"], label="current camera")
    require(np.allclose(current, calibrated, rtol=0, atol=1e-8), "camera extrinsics changed, recalibrate table")
    return np.asarray(plane)

_PLANE = TypeAdapter(tuple[StrictFloat, StrictFloat, StrictFloat, StrictFloat], config=RULES)

def normalize_table_plane(abcd: object) -> tuple[float, float, float, float]:
    a, b, c, d = _PLANE.validate_python(abcd)
    norm = math.hypot(a, b, c)
    require(1e-9 < norm < math.inf and c > 0, "expected an upward, nonzero table normal")

    # 重读单位平面时保留原系数，避免归档和检查点间的舍入漂移。
    if abs(norm - 1.0) <= 4 * math.ulp(1.0):
        return a, b, c, d

    offset = d / norm
    require(math.isfinite(offset), "invalid table offset")
    return a / norm, b / norm, c / norm, offset

def load_vr_transform(path: Path) -> np.ndarray:
    theta_deg = float(json.loads(path.read_text(encoding="utf-8"))["theta_deg"])
    require(np.isfinite(theta_deg), "VR heading must be finite")

    # 标定时朝向基座 +X，因此从 VR 转到基座系要绕 Z 轴旋转 -θ。
    theta_rad = np.deg2rad(theta_deg)
    cosine, sine = np.cos(theta_rad), np.sin(theta_rad)
    return np.array([
        [cosine, sine, 0],
        [-sine, cosine, 0],
        [0, 0, 1],
    ])
