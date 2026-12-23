"""HOI 任务模板、坐标变换与在线/离线跟踪。"""

from __future__ import annotations

import hashlib
import json
from collections.abc import Mapping
from dataclasses import asdict
from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np

from dexmani_real.configs.perception import HOI_NUM_POINTS
from dexmani_real.geometry.camera import DepthProjector, pinhole_rgb
from dexmani_real.geometry.sampling import transform_point_segments, validate_point_segments
from dexmani_real.paths import PROJECT_DIR
from dexmani_real.utils.validation import positive_number

if TYPE_CHECKING:
    from cordvip_geometry import TrackingConfig

METRIC_MESH_PATH = Path("mesh/mesh_m.obj")
TRACKING_MESH_NAME = "mesh_tracking.obj"
CLOUD_DTYPE = np.dtype(
    [
        ("request_sequence", "u8"),
        ("object_pointcloud", "f4", (HOI_NUM_POINTS, 3)),
        ("sequence_id", "i8"),
        ("timestamp_ns", "i8"),
    ]
)


def tracking_frame(projector: DepthProjector, row, *, source_sequence: int):
    """离线标注和在线跟踪共用彩色针孔网格，深度为米制 Z_c。"""
    from cordvip_geometry import RGBDFrame

    rgb = pinhole_rgb(row["rgb"], projector.maps)
    return RGBDFrame(
        rgb=rgb if rgb.flags.writeable else rgb.copy(),
        depth_m=projector.project(row["depth"]).color_z_m,
        K=projector.color.matrix(),
        distortion_model="distortion.none",
        distortion_coeffs=(0.0,) * 5,
        source_sequence=source_sequence,
        timestamp_ns=row["timestamp_ns"],
    )


def tracking_mesh_path(task: Path, name: str) -> Path:
    path = task / name / METRIC_MESH_PATH.with_name(TRACKING_MESH_NAME)
    if not path.is_file():
        raise FileNotFoundError(f"缺少跟踪网格 {path}，请先运行 prepare_task.py")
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
        if not isinstance(name, str) or name in ("", ".", "..") or "\0" in name or Path(name).name != name:
            raise ValueError(f"非法对象名：{name!r}")
        if name in names:
            raise ValueError(f"重复对象名：{name!r}")
        names.add(name)
        obj.setdefault("prompt", name)
    return objects


def load_hoi_task(task: Path) -> tuple[dict[str, np.ndarray], dict[str, Path], dict[str, str]]:
    """网格和提示词一律按模板顺序排列，不依赖 task.json 的顺序。"""
    with np.load(task / "hoi/template.npz", allow_pickle=False) as saved:
        template = {key: saved[key] for key in ("object_names", "offsets", "points_local")}
    validate_task_template(template)
    names = template["object_names"].tolist()
    prompts = {obj["name"]: obj["prompt"] for obj in task_objects(task)}
    if set(names) != prompts.keys():
        raise ValueError("模板对象与任务对象不对应")
    meshes = {name: tracking_mesh_path(task, name) for name in names}
    return template, meshes, {name: prompts[name] for name in names}


class HOITrackingTask:
    """部署和离线标注共用任务配置。仅在执行跟踪的进程中创建模型。"""

    def __init__(self, directory: str | Path, config: TrackingConfig | None):
        from cordvip_geometry import TrackingConfig

        self.directory = Path(directory).expanduser().resolve()
        self.template, self.mesh_paths, self.prompts = load_hoi_task(self.directory)
        self.config = config or TrackingConfig()

    def settings(self, max_age_s: float, *, repair_gaps: bool = False) -> dict:
        from cordvip_geometry.tracking import normalized_prompts

        return {
            "tracking_config": asdict(self.config) | {"prompts": normalized_prompts(self.prompts)},
            "hold_max_age_s": max_age_s,
            "repair_gaps": repair_gaps,
        }

    def check_resources(self) -> None:
        from cordvip_geometry.tracking import check_tracking_resources

        check_tracking_resources(PROJECT_DIR, self.config)

    def create_tracker(self):
        from cordvip_geometry import SceneTracker

        return SceneTracker(self.mesh_paths, workspace=PROJECT_DIR, config=self.config)


def validate_task_template(template: Mapping[str, np.ndarray]) -> None:
    """校验任务模板的固定点数和对象分段。"""
    validate_point_segments(
        template["points_local"],
        template["object_names"],
        template["offsets"],
        num_points=HOI_NUM_POINTS,
        label="HOI template",
    )


def geometry_id(*arrays: np.ndarray) -> str:
    """只标识可独立重算的几何数据，忽略文件封装差异。"""
    digest = hashlib.sha256()
    for array in arrays:
        digest.update(np.ascontiguousarray(array).data)
    return digest.hexdigest()


def parse_object_processing(field: dict) -> tuple[dict, dict]:
    """从在线录制或模型元数据提取模板与跟踪设置。"""
    names, template = field.get("object_names"), field.get("template_id")
    if (
        not isinstance(names, list)
        or not names
        or not all(isinstance(name, str) and name.strip() for name in names)
        or len(set(names)) != len(names)
        or not isinstance(template, str)
        or not template.strip()
    ):
        raise ValueError("object_pointcloud 对象顺序或模板标识无效")
    config, repair = field.get("tracking_config"), field.get("repair_gaps")
    if not isinstance(config, dict) or not isinstance(repair, bool) or "hold_max_age_s" not in field:
        raise ValueError("object_pointcloud 跟踪配置或修复模式无效")
    return {"object_names": names, "template_id": template}, {
        "tracking_config": config,
        "hold_max_age_s": positive_number("object_pointcloud.hold_max_age_s", field["hold_max_age_s"]),
        "repair_gaps": repair,
    }


def object_layout(template: Mapping[str, np.ndarray]) -> dict:
    """训练与部署共用模板的对象顺序、分段和点序。"""
    return {
        "object_names": template["object_names"].tolist(),
        "template_id": geometry_id(template["offsets"].astype("<i8", copy=False), template["points_local"]),
    }


def transform_task_points(template, poses_camera, base_from_camera):
    """将 [..., objects, 4, 4] 位姿变换为 [..., 1024, 3] 基座系点云。"""
    # 在线与离线采用相同位姿精度。
    base_from_objects = np.asarray(base_from_camera)[..., None, :, :] @ np.asarray(poses_camera, dtype=np.float32)
    points = transform_point_segments(template["points_local"], template["offsets"], base_from_objects)
    if not np.isfinite(points).all():
        raise ValueError("HOI 变换产生非有限坐标")
    return points
