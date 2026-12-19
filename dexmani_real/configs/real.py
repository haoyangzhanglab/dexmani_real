"""实验配置的直接组装与可信本地 Python 文件入口。"""

from __future__ import annotations

import runpy
from dataclasses import asdict, dataclass, field
from pathlib import Path
from pprint import pprint
from typing import TYPE_CHECKING

import numpy as np

from dexmani_real.configs.calibration_io import load_table_plane
from dexmani_real.configs.control import EnvironmentConfig, MotionConfig
from dexmani_real.configs.deploy import ExecutionConfig
from dexmani_real.configs.perception import DEFAULT_HAND_NUM_POINTS, PointCloudConfig
from dexmani_real.configs.sensor import CameraConfig, VRConfig
from dexmani_real.configs.teleop import HandRetargetingConfig, JogConfig, TeleopConfig
from dexmani_real.configs.xarm7 import ArmConfig
from dexmani_real.configs.xhand import MAX_COMMAND_HZ, HandConfig

if TYPE_CHECKING:
    from cordvip_geometry import TrackingConfig


@dataclass(frozen=True)
class RealConfig:
    execution: ExecutionConfig = field(default_factory=ExecutionConfig)
    arm: ArmConfig = field(default_factory=ArmConfig)
    hand: HandConfig = field(default_factory=HandConfig)
    motion: MotionConfig = field(default_factory=MotionConfig)
    teleop: TeleopConfig = field(default_factory=TeleopConfig)
    jog: JogConfig = field(default_factory=JogConfig)
    vr: VRConfig = field(default_factory=VRConfig)
    camera: CameraConfig = field(default_factory=CameraConfig)
    pointcloud: PointCloudConfig = field(default_factory=PointCloudConfig)
    hand_num_points: int = DEFAULT_HAND_NUM_POINTS
    hand_retargeting: HandRetargetingConfig = field(default_factory=HandRetargetingConfig)
    environment: EnvironmentConfig = field(default_factory=EnvironmentConfig)
    # 只在使用物体跟踪时加载可选后端。None 使用该后端的默认设置。
    hoi_tracking: TrackingConfig | None = None

    def load_pointcloud_plane(self) -> tuple[float, float, float, float] | None:
        return load_table_plane(self.environment.table_plane_path) if self.pointcloud.remove_table else None

    def validate_robot(self, *, hand_target_hz: float | None = None) -> None:
        """连接前检查设备和 HOME 环境。仅连续下发手部目标的模式传入频率。"""
        self.arm.validate()
        self.hand.validate()
        for box in self.environment.static_boxes:
            vectors = np.asarray((box.center_xyz_m, box.size_xyz_m), dtype=float)
            if vectors.shape != (2, 3) or not np.isfinite(vectors).all() or np.any(vectors[1] <= 0):
                raise ValueError("static collision boxes require finite XYZ centers and positive XYZ sizes")
        if self.hand.enabled and hand_target_hz is not None and hand_target_hz > MAX_COMMAND_HZ:
            raise ValueError(f"XHand targets exceed the documented {MAX_COMMAND_HZ} Hz upper bound")


def load_config(path: str | Path | None = None) -> RealConfig:
    """省略路径使用默认值；实验文件直接导出 CONFIG，不连接设备或读取标定。"""
    if path is None:
        return RealConfig()
    path = Path(path).expanduser()
    if path.suffix != ".py":
        raise ValueError("experiment config must be a Python .py file")
    config = runpy.run_path(str(path)).get("CONFIG")
    if not isinstance(config, RealConfig):
        raise TypeError(f"{path} must define CONFIG: RealConfig")
    # 业务校验和序列化由实际使用或归档该配置的边界负责。
    return config


def print_config(runtime: RealConfig, options: dict, sections: tuple[str, ...]) -> None:
    """仅显示当前入口的命令行参数和配置，未加载检查点时保留声明值。"""
    values = asdict(runtime)
    pprint({"session": options, **{name: values[name] for name in sections}}, sort_dicts=False, width=120, compact=True)
