import json
from dataclasses import asdict
from pathlib import Path
import numpy as np
from dexmani_real.configs.real import RealConfig
from dexmani_real.geometry.projection import DepthProjector, rectify_color
from dexmani_real.observations.object_template import load_object_template
from dexmani_real.paths import PROJECT_DIR
from dexmani_real.utils import require

METRIC_MESH_PATH = Path("mesh/mesh_m.obj")
TRACKING_MESH_NAME = "mesh_tracking.obj"

def _load_geometry():
    # 仅读模板时无需跟踪依赖，跨进程传递的任务实例也不能持有模块对象。
    import cordvip_geometry.tracking

    return cordvip_geometry

def tracking_mesh_path(task: Path, name: str) -> Path:
    path = task / name / METRIC_MESH_PATH.with_name(TRACKING_MESH_NAME)
    require(path.is_file(), f"缺少跟踪网格 {path}，请先运行 scripts/hoi/prepare_task.py", FileNotFoundError)
    return path

def task_objects(task: Path):
    objects = json.loads((task / "task.json").read_text())["objects"]
    require(objects and len({obj["name"] for obj in objects}) == len(objects), "任务必须包含非空且不重复的对象")

    for obj in objects:
        name = obj["name"]
        if not isinstance(name, str) or name in ("", ".", "..") or "\0" in name or Path(name).name != name:
            raise ValueError(f"非法对象名：{name!r}")
        obj.setdefault("prompt", name)
    return objects

def load_hoi_task(task: Path) -> tuple[dict[str, np.ndarray], dict[str, Path], dict[str, str]]:
    """物体位姿与点云分段按模板顺序对应，task.json 的顺序可能不同。"""
    template = load_object_template(task / "hoi/template.npz")
    names = template["object_names"].tolist()
    prompts = {obj["name"]: obj["prompt"] for obj in task_objects(task)}
    require(set(names) == prompts.keys(), "模板对象与任务对象不对应")
    meshes = {name: tracking_mesh_path(task, name) for name in names}
    return template, meshes, {name: prompts[name] for name in names}

class HOITrackingTask:
    """部署和离线标注共用任务配置。仅在执行跟踪的进程中创建模型。"""

    def __init__(self, directory: str | Path, runtime: RealConfig):
        tracking = _load_geometry().tracking
        task_dir = Path(directory).expanduser().resolve()
        self.template, self.mesh_paths, self.prompts = load_hoi_task(task_dir)

        self.config = runtime.hoi_tracking or tracking.DEFAULT_TRACKING_CONFIG
        self.tracking_config = asdict(self.config) | {"prompts": tracking.normalized_prompts(self.prompts)}

    def check_resources(self) -> None:
        _load_geometry().tracking.check_tracking_resources(PROJECT_DIR, self.config)

    def create_tracker(self):
        return _load_geometry().SceneTracker(self.mesh_paths, workspace=PROJECT_DIR, config=self.config)

    def track_frame(
        self, tracker, projector: DepthProjector, row,
        *, source_sequence: int, initialize: bool,
    ) -> dict[str, np.ndarray]:
        geometry = _load_geometry()
        rgb = np.require(rectify_color(row["rgb"], projector.maps), requirements=["W"])
        depth_m = projector.project(row["depth"], for_cloud=False).color_z_m
        frame = geometry.RGBDFrame(rgb, depth_m, projector.K, source_sequence, row["timestamp_ns"])
        return tracker.initialize(frame, self.prompts) if initialize else tracker.track(frame)
