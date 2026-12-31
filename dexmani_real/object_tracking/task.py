import json
from dataclasses import asdict
from functools import cache
from hashlib import sha256
from pathlib import Path
import numpy as np
from dexmani_real.configs.real import RealConfig
from dexmani_real.geometry.projection import DepthProjector
from dexmani_real.observations.object_template import load_object_template
from dexmani_real.paths import PROJECT_DIR
from dexmani_real.utils import require

METRIC_MESH_PATH = Path("mesh/mesh_m.obj")
TRACKING_MESH_NAME = "mesh_tracking.obj"

@cache
def _geometry():
    # 普通策略无需跟踪依赖。任务会跨进程传递，模块只在各进程内缓存。
    import cordvip_geometry

    return cordvip_geometry

def tracking_mesh_path(task: Path, name: str) -> Path:
    path = task / name / METRIC_MESH_PATH.with_name(TRACKING_MESH_NAME)
    require(path.is_file(), f"缺少跟踪网格 {path}，请先运行 scripts/hoi/prepare_task.py", FileNotFoundError)
    return path

def task_objects(task: Path):
    objects = json.loads((task / "task.json").read_text())["objects"]
    require(
        objects and len({obj["name"] for obj in objects}) == len(objects),
        "任务必须包含非空且不重复的对象",
    )

    for obj in objects:
        name = obj["name"]
        if not isinstance(name, str) or name in ("", ".", "..") or "\0" in name or Path(name).name != name:
            raise ValueError(f"非法对象名：{name!r}")
        obj.setdefault("prompt", name)
    return objects

def mesh_sha256(mesh) -> str:
    """按跟踪器实际读取的几何和颜色标识网格，含 OBJ 引用的外部纹理。"""
    arrays = [mesh.vertices, mesh.faces, mesh.vertex_normals.astype(np.float32)]
    visual = mesh.visual
    if visual.kind == "texture":
        require(visual.uv is not None and visual.material.image is not None, "跟踪网格缺少 UV 或纹理图像")
        arrays.extend((visual.uv, np.asarray(visual.material.image.convert("RGB"))))
    else:
        arrays.append(visual.vertex_colors[:, :3])

    digest = sha256()
    for values in arrays:
        digest.update(f"{values.shape}{values.dtype.str}".encode())
        digest.update(np.ascontiguousarray(values).data)
    return digest.hexdigest()

class HOITrackingTask:
    """部署与标注共用任务配置。任务会传给子进程，跟踪模型只在执行端创建。"""

    def __init__(self, directory: str | Path, runtime: RealConfig):
        geometry = _geometry()
        task_dir = Path(directory).expanduser().resolve()
        self.template, digests = load_object_template(task_dir / "hoi/template.npz")

        # 位姿与点云分段以模板顺序为准，task.json 的顺序可能不同。
        prompts = {obj["name"]: obj["prompt"] for obj in task_objects(task_dir)}
        require(digests.keys() == prompts.keys(), "模板对象与任务对象不对应")
        self.prompts = {name: prompts[name] for name in digests}

        self.mesh_paths = {name: tracking_mesh_path(task_dir, name) for name in digests}
        for name, path in self.mesh_paths.items():
            require(
                mesh_sha256(geometry.load_mesh(path)) == digests[name],
                f"{name} 跟踪网格与模板不一致，请恢复原网格或使用新任务目录",
            )

        tracking = geometry.tracking
        self.config = runtime.hoi_tracking or tracking.DEFAULT_TRACKING_CONFIG
        self.tracking_config = asdict(self.config) | {
            "prompts": tracking.normalized_prompts(self.prompts),
            "mesh_sha256": digests,
        }

    def check_resources(self) -> None:
        _geometry().tracking.check_tracking_resources(PROJECT_DIR, self.config)

    def create_tracker(self):
        return _geometry().SceneTracker(self.mesh_paths, workspace=PROJECT_DIR, config=self.config)

    def track_frame(
        self, tracker, projector: DepthProjector, row, *, initialize: bool,
    ) -> dict[str, np.ndarray]:
        geometry = _geometry()
        rgb = np.require(projector.color.apply(row["rgb"]), requirements=["W"])
        depth_m = projector.project(row["depth"], for_cloud=False).color_z_m
        frame = geometry.RGBDFrame(
            rgb, depth_m, projector.K,
            row["sequence_id"], row["timestamp_ns"],
        )
        return tracker.initialize(frame, self.prompts) if initialize else tracker.track(frame)
