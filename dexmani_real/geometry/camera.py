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
    """以像素为单位的焦距和主点。Brown–Conrady 系数按 (k1, k2, p1, p2, k3) 排列。"""

    width: Count
    height: Count

    fx: Positive
    fy: Positive
    ppx: StrictFloat
    ppy: StrictFloat

    distortion_model: Annotated[str, StringConstraints(pattern=r"^distortion\.(none|brown_conrady)$")]
    distortion_coeffs: tuple[StrictFloat, StrictFloat, StrictFloat, StrictFloat, StrictFloat]

    @property
    def image_shape(self) -> tuple[int, int]:
        return self.height, self.width

    def opencv_distortion(self) -> np.ndarray | None:
        if self.distortion_model == "distortion.none" or not any(self.distortion_coeffs):
            return None
        return np.asarray(self.distortion_coeffs)

    def matrix(self) -> np.ndarray:
        return np.array([
            [self.fx, 0.0, self.ppx],
            [0.0, self.fy, self.ppy],
            [0.0, 0.0, 1.0],
        ], dtype=np.float64)

@dataclass(config=RULES, frozen=True)
class DepthCalibration:
    """原生深度标定。Z_d = raw × scale_m，零计数表示缺测。"""

    intrinsics: CameraIntrinsics
    scale_m: Positive
    T_color_from_depth: RigidTransform

    def meters(self, raw: np.ndarray) -> np.ndarray:
        reject_if(
            raw.dtype != np.uint16 or raw.shape != self.intrinsics.image_shape,
            "invalid native uint16 depth",
        )
        return np.multiply(raw, self.scale_m, dtype=np.float32)

@dataclass(config=RULES, frozen=True)
class CameraSnapshot:
    """纯 RGB 采集可省略深度标定。深度到彩色的投影不依赖手眼外参。"""

    serial: Name
    color: CameraIntrinsics
    depth: DepthCalibration | None
    T_xarm_base_from_color: RigidTransform | None

    def require_depth(self) -> DepthCalibration:
        return require_value(self.depth, "native depth calibration required")

    @property
    def T_xarm_base_from_depth(self) -> np.ndarray:
        base_from_color = require_value(
            self.T_xarm_base_from_color, "depth in base requires camera extrinsics",
        )
        return base_from_color @ self.require_depth().T_color_from_depth

CAMERA_SNAPSHOT: TypeAdapter[CameraSnapshot | None] = TypeAdapter(CameraSnapshot | None)
