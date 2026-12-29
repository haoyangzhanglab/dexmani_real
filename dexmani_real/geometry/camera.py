from dataclasses import dataclass
from typing import Annotated
import numpy as np
from pydantic import StrictFloat, StringConstraints
from pydantic.dataclasses import dataclass as validated
from dexmani_real.configs import RULES, Count, Positive
from dexmani_real.geometry.pose import validate_rigid_transform
from dexmani_real.utils import reject_if, require, require_value

NATIVE_RGBD = "native_depth_rgbd"

@validated(config=RULES, frozen=True)
class CameraIntrinsics:
    width: Count
    height: Count
    fx: Positive
    fy: Positive
    ppx: StrictFloat
    ppy: StrictFloat
    distortion_model: Annotated[str, StringConstraints(pattern=r"^distortion\.(none|brown_conrady)$")]
    distortion_coeffs: tuple[StrictFloat, StrictFloat, StrictFloat, StrictFloat, StrictFloat]

    @property
    def has_distortion(self) -> bool:
        return self.distortion_model != "distortion.none" and any(self.distortion_coeffs)

    def matrix(self) -> np.ndarray:
        return np.array([
            [self.fx, 0.0, self.ppx],
            [0.0, self.fy, self.ppy],
            [0.0, 0.0, 1.0],
        ], dtype=np.float64)

@dataclass(frozen=True)
class DepthCalibration:
    intrinsics: CameraIntrinsics
    scale_m: float
    T_color_from_depth: np.ndarray

    def __post_init__(self) -> None:
        reject_if(not np.isfinite(self.scale_m) or self.scale_m <= 0, "depth scale must be finite and positive")
        transform = validate_rigid_transform(self.T_color_from_depth, label="T_color_from_depth")
        object.__setattr__(self, "T_color_from_depth", transform)

    def meters(self, raw: np.ndarray) -> np.ndarray:
        intrinsics = self.intrinsics
        reject_if(
            raw.dtype != np.uint16 or raw.shape != (intrinsics.height, intrinsics.width),
            "invalid native uint16 depth",
        )
        return np.multiply(raw, self.scale_m, dtype=np.float32)

@dataclass(frozen=True)
class CameraSnapshot:
    """相机固定参数。纯 RGB 模式没有深度标定，未标定手眼时仍可投影到彩色系。"""

    serial: str
    color: CameraIntrinsics
    depth: DepthCalibration | None
    T_xarm_base_from_color: np.ndarray | None

    def __post_init__(self):
        require(isinstance(self.serial, str) and self.serial.strip(), "camera serial must be nonempty")
        if self.T_xarm_base_from_color is not None:
            transform = validate_rigid_transform(self.T_xarm_base_from_color, label="T_xarm_base_from_color")
            object.__setattr__(self, "T_xarm_base_from_color", transform)

    def require_depth(self) -> DepthCalibration:
        return require_value(self.depth, "native depth calibration required")

    @property
    def T_xarm_base_from_depth(self) -> np.ndarray:
        base_from_color = require_value(self.T_xarm_base_from_color, "depth in base requires camera extrinsics")
        return base_from_color @ self.require_depth().T_color_from_depth
