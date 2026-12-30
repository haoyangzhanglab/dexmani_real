from typing import Annotated
import numpy as np
from pydantic import PlainSerializer, PlainValidator, StrictFloat, StringConstraints, TypeAdapter
from pydantic.dataclasses import dataclass
from dexmani_real.configs import RULES, Count, Name, Positive
from dexmani_real.geometry.pose import validate_rigid_transform
from dexmani_real.utils import reject_if, require_value

NATIVE_RGBD = "native_depth_rgbd"
RigidTransform = Annotated[
    np.ndarray,
    PlainValidator(lambda value: validate_rigid_transform(value, label="camera transform")),
    PlainSerializer(lambda matrix: matrix.tolist(), return_type=list),
]

@dataclass(config=RULES, frozen=True)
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

@dataclass(config=RULES, frozen=True)
class DepthCalibration:
    intrinsics: CameraIntrinsics
    scale_m: Positive
    T_color_from_depth: RigidTransform

    def meters(self, raw: np.ndarray) -> np.ndarray:
        intrinsics = self.intrinsics
        reject_if(
            raw.dtype != np.uint16 or raw.shape != (intrinsics.height, intrinsics.width),
            "invalid native uint16 depth",
        )
        return np.multiply(raw, self.scale_m, dtype=np.float32)

@dataclass(config=RULES, frozen=True)
class CameraSnapshot:
    """相机固定参数。纯 RGB 模式没有深度标定，未标定手眼时仍可投影到彩色系。"""

    serial: Name
    color: CameraIntrinsics
    depth: DepthCalibration | None
    T_xarm_base_from_color: RigidTransform | None

    def require_depth(self) -> DepthCalibration:
        return require_value(self.depth, "native depth calibration required")

    @property
    def T_xarm_base_from_depth(self) -> np.ndarray:
        base_from_color = require_value(self.T_xarm_base_from_color, "depth in base requires camera extrinsics")
        return base_from_color @ self.require_depth().T_color_from_depth

CAMERA_SNAPSHOT: TypeAdapter[CameraSnapshot | None] = TypeAdapter(CameraSnapshot | None)
