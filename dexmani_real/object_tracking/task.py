import json
from collections.abc import Mapping
from dataclasses import asdict
from pathlib import Path
import numpy as np
from dexmani_real.configs.real import HOI_NUM_POINTS, RealConfig
from dexmani_real.geometry.camera import DepthProjector, pinhole_rgb
from dexmani_real.geometry.sampling import transform_point_segments, validate_point_segments
from dexmani_real.paths import PROJECT_DIR
from dexmani_real.utils import require

METRIC_MESH_PATH, TRACKING_MESH_NAME = Path("mesh/mesh_m.obj"), "mesh_tracking.obj"

def tracking_frame(projector: DepthProjector, row, *, source_sequence: int):
    from cordvip_geometry import RGBDFrame
    rgb = pinhole_rgb(row["rgb"], projector.maps)
    depth, k = projector.project(row["depth"]).color_z_m, projector.color.matrix()
    color = np.require(rgb, requirements=["W"])
    return RGBDFrame(color, depth, k, "distortion.none", (0.0, ) * 5, source_sequence, row["timestamp_ns"])

def tracking_mesh_path(task: Path, name: str) -> Path:
    path = task / name / METRIC_MESH_PATH.with_name(TRACKING_MESH_NAME)
    require(path.is_file(), f"缺少跟踪网格 {path}，请先运行 scripts/hoi/prepare_task.py", FileNotFoundError)
    return path

def task_objects(task):
    task = Path(task)
    objects = json.loads((task / "task.json").read_text())["objects"]
    require(objects, "任务必须包含非空且不重复的对象")
    names = set()
    for obj in objects:
        name = obj["name"]
        if not isinstance(name, str) or name in ("", ".", "..") or "\0" in name or Path(name).name != name:
            raise ValueError(f"非法对象名：{name!r}")
        require(name not in names, f"重复对象名：{name!r}")
        names.add(name)
        obj.setdefault("prompt", name)
    return objects

def load_hoi_task(task: Path) -> tuple[dict[str, np.ndarray], dict[str, Path], dict[str, str]]:
    """网格和提示词一律按模板顺序排列，不依赖 task.json 的顺序。"""
    with np.load(task / "hoi/template.npz", allow_pickle=False) as saved:
        template = {key: saved[key] for key in ("object_names", "offsets", "points_local")}
    validate_task_template(template)
    names, prompts = template["object_names"].tolist(), {obj["name"]: obj["prompt"] for obj in task_objects(task)}
    require(set(names) == prompts.keys(), "模板对象与任务对象不对应")
    meshes = {name: tracking_mesh_path(task, name) for name in names}
    return template, meshes, {name: prompts[name] for name in names}

class HOITrackingTask:
    """部署和离线标注共用任务配置。仅在执行跟踪的进程中创建模型。"""
    def __init__(self, directory: str | Path, runtime: RealConfig, *, repair_gaps=False):
        from cordvip_geometry import TrackingConfig
        from cordvip_geometry.tracking import normalized_prompts
        self.template, self.mesh_paths, self.prompts = load_hoi_task(Path(directory).expanduser().resolve())
        self.config = runtime.hoi_tracking or TrackingConfig()
        self.hold_max_age_s = runtime.execution.hoi_max_age_s
        self.repair_window_s = runtime.hoi_repair_window_s if repair_gaps else None
        config = asdict(self.config) | {"prompts": normalized_prompts(self.prompts)}
        if repair_gaps:
            config["repair_window_s"] = self.repair_window_s
        self.settings = {"tracking_config": config, "hold_max_age_s": self.hold_max_age_s, "repair_gaps": repair_gaps}

    def check_resources(self) -> None:
        from cordvip_geometry.tracking import check_tracking_resources
        check_tracking_resources(PROJECT_DIR, self.config)

    def create_tracker(self):
        from cordvip_geometry import SceneTracker
        return SceneTracker(self.mesh_paths, workspace=PROJECT_DIR, config=self.config)

def validate_task_template(template: Mapping[str, np.ndarray]) -> None:
    points, names, offsets = template["points_local"], template["object_names"], template["offsets"]
    validate_point_segments(points, names, offsets, num_points=HOI_NUM_POINTS, label="HOI template")

def transform_task_points(template, poses_camera, base_from_camera):
    """将 [..., objects, 4, 4] 位姿变换为 [..., 1024, 3] 基座系点云。"""
    # 在线与离线采用相同位姿精度。
    base_from_objects = np.asarray(base_from_camera)[..., None, :, :] @ np.asarray(poses_camera, dtype=np.float32)
    points = transform_point_segments(template["points_local"], template["offsets"], base_from_objects)
    require(np.isfinite(points).all(), "HOI 变换产生非有限坐标")
    return points
