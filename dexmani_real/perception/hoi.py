"""HOI 任务模板、坐标变换与在线/离线跟踪。"""

from __future__ import annotations

import json
from collections.abc import Mapping, Sequence
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np

from dexmani_real.config.perception import HOI_NUM_POINTS, HOITrackingConfig
from dexmani_real.geometry.sampling import validate_point_segments

if TYPE_CHECKING:
    from cordvip_geometry import RGBDFrame, SceneTracker, TrackingConfig


METRIC_MESH_PATH = Path("mesh/mesh_m.obj")
TRACKING_MESH_NAME = "mesh_tracking.obj"


def tracking_mesh_path(task: Path, name: str) -> Path:
    source = task / name / METRIC_MESH_PATH
    path = source.with_name(TRACKING_MESH_NAME)
    if not path.is_file():
        raise FileNotFoundError(f"缺少跟踪网格 {path}，请先运行 prepare_task.py")
    if path.stat().st_mtime_ns != source.stat().st_mtime_ns:
        raise ValueError(f"跟踪网格已过期 {path}，请重新运行 prepare_task.py")
    return path


def task_objects(task):
    """读取有序任务对象，补齐默认 Prompt。"""
    task = Path(task)
    objects = json.loads((task / "task.json").read_text())["objects"]
    if not objects:
        raise ValueError("任务必须包含非空且不重复的对象")
    names = set()
    for obj in objects:
        name = obj["name"]
        if (
            not isinstance(name, str)
            or name in ("", ".", "..")
            or "\0" in name
            or Path(name).name != name
        ):
            raise ValueError(f"非法对象名：{name!r}")
        if name in names:
            raise ValueError(f"重复对象名：{name!r}")
        names.add(name)
        obj.setdefault("prompt", name)
    return objects


def load_task_template(task: str | Path) -> dict[str, np.ndarray]:
    """读取固定点序的任务模板。"""
    with np.load(Path(task) / "hoi/template.npz", allow_pickle=False) as saved:
        template = {key: saved[key] for key in ("object_names", "offsets", "points_local")}
    validate_task_template(template)
    return template


def load_tracking_inputs(
    task: Path, names: Sequence[str],
) -> tuple[dict[str, Path], dict[str, str]]:
    """按模板顺序读取跟踪网格与提示词。"""
    prompts_by_name = {obj["name"]: obj["prompt"] for obj in task_objects(task)}
    if set(names) != prompts_by_name.keys():
        raise ValueError("模板对象与任务对象不对应")
    mesh_paths = {name: tracking_mesh_path(task, name) for name in names}
    prompts = {name: prompts_by_name[name] for name in names}
    return mesh_paths, prompts


def load_hoi_task(
    task: str | Path,
) -> tuple[dict[str, np.ndarray], dict[str, Path], dict[str, str]]:
    """加载已校验的模板及按模板顺序排列的跟踪输入。"""
    task = Path(task)
    template = load_task_template(task)
    mesh_paths, prompts = load_tracking_inputs(task, template["object_names"].tolist())
    return template, mesh_paths, prompts


def validate_task_template(template: Mapping[str, np.ndarray]) -> None:
    """校验任务模板的固定点数和对象分段。"""
    validate_point_segments(
        template["points_local"], template["object_names"], template["offsets"],
        num_points=HOI_NUM_POINTS, label="HOI template",
    )


def transform_task_points(template, poses_camera, base_from_camera):
    """将 [..., objects, 4, 4] 位姿变换为 [..., 1024, 3] 基座系点云。"""
    offsets = template["offsets"]
    # 在线与离线采用相同位姿精度。
    poses_camera = np.asarray(poses_camera, dtype=np.float32)
    points = np.empty((*poses_camera.shape[:-3], HOI_NUM_POINTS, 3), dtype=np.float32)
    for index in range(len(offsets) - 1):
        transform = base_from_camera @ poses_camera[..., index, :, :]
        segment = slice(offsets[index], offsets[index + 1])
        points[..., segment, :] = (
            template["points_local"][segment] @ transform[..., :3, :3].swapaxes(-1, -2)
            + transform[..., None, :3, 3]
        )
    if not np.isfinite(points).all():
        raise ValueError("HOI 变换产生非有限坐标")
    return points


@dataclass(frozen=True)
class HOIFrameResult:
    """各对象按模板顺序排列，位姿从物体局部坐标系变换到相机系。"""

    object_pose_camera: np.ndarray
    object_valid: np.ndarray
    quality: tuple[dict[str, float | int | None], ...]
    failures: dict[str, str]

    @property
    def valid(self) -> bool:
        return bool(self.object_valid.all())


def track_hoi_frame(
    tracker: SceneTracker,
    frame: RGBDFrame,
    template: Mapping[str, np.ndarray],
    prompts: dict[str, str],
    *,
    initialize: bool = False,
) -> HOIFrameResult:
    """按模板顺序返回逐物体结果；initialize 仅用于 episode 首帧。"""
    names = template["object_names"]
    poses = np.full((len(names), 4, 4), np.nan, dtype=np.float32)
    scene = tracker.initialize(frame, prompts) if initialize else tracker.track(frame)
    valid = np.zeros(len(names), dtype=bool)
    for index, name in enumerate(names):
        pose = scene.poses.get(name)
        if pose is not None:
            poses[index] = pose
            valid[index] = True
    return HOIFrameResult(poses, valid, tuple(scene.quality[name] for name in names), scene.failures)


def prepare_tracking_config(config: HOITrackingConfig, workspace: Path, prompts: dict[str, str]) -> TrackingConfig:
    """转换实验配置并检查所选跟踪器的本地输入。"""
    from cordvip_geometry.tracking import TrackingConfig, check_tracking_resources

    if not isinstance(config, HOITrackingConfig):
        raise TypeError("tracking_config must be HOITrackingConfig")
    effective = TrackingConfig(**asdict(config))
    check_tracking_resources(workspace, effective, prompts)
    return effective
