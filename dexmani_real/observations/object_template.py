from collections.abc import Mapping
from pathlib import Path
import numpy as np
from dexmani_real.configs.real import HOI_NUM_POINTS
from dexmani_real.geometry.sampling import transform_point_segments, validate_point_segments
from dexmani_real.utils import require

def load_object_template(path: Path) -> tuple[dict[str, np.ndarray], dict[str, str]]:
    with np.load(path, allow_pickle=False) as saved:
        require("mesh_sha256" in saved, f"{path} 缺少网格摘要，请运行 scripts/hoi/prepare_task.py")
        template = {key: saved[key] for key in ("object_names", "offsets", "points_local")}
        digests = saved["mesh_sha256"].tolist()
    validate_task_template(template)
    return template, dict(zip(template["object_names"].tolist(), digests, strict=True))

def validate_task_template(template: Mapping[str, np.ndarray]) -> None:
    validate_point_segments(
        template["points_local"], template["object_names"], template["offsets"],
        num_points=HOI_NUM_POINTS,
        label="HOI template",
    )

def transform_task_points(template, poses_camera, base_from_camera):
    """将 [..., objects, 4, 4] 位姿变换为 [..., 1024, 3] 基座系点云。"""
    # 在线与离线采用相同位姿精度。
    base_from_objects = base_from_camera @ np.asarray(poses_camera, dtype=np.float32)
    points = transform_point_segments(template["points_local"], template["offsets"], base_from_objects)
    require(np.isfinite(points).all(), "HOI 变换产生非有限坐标")
    return points
