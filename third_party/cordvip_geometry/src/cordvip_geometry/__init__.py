"""物体重建和 RGB-D 位姿跟踪；导入不加载模型。"""

from typing import TYPE_CHECKING

from .camera import RGBDFrame
from .mesh import load_mesh, scale_mesh

if TYPE_CHECKING:
    from .foundationpose import TrackingFailure
    from .tracking import SceneResult, SceneTracker, TrackingConfig


def __getattr__(name):
    if name == "TrackingFailure":
        from .foundationpose import TrackingFailure

        return TrackingFailure
    if name in {"SceneResult", "SceneTracker", "TrackingConfig"}:
        from . import tracking

        return getattr(tracking, name)
    raise AttributeError(name)


__all__ = [
    "RGBDFrame",
    "SceneResult",
    "SceneTracker",
    "TrackingConfig",
    "TrackingFailure",
    "load_mesh",
    "scale_mesh",
]
