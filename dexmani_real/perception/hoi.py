"""HOI 任务模板、坐标变换与在线/离线跟踪。"""

from __future__ import annotations

import json
from collections.abc import Mapping, Sequence
from pathlib import Path

import numpy as np

from dexmani_real.configs.perception import HOI_NUM_POINTS
from dexmani_real.geometry.sampling import template_digest, transform_point_segments, validate_point_segments

METRIC_MESH_PATH = Path("mesh/mesh_m.obj")
TRACKING_MESH_NAME = "mesh_tracking.obj"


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


def load_task_template(task: str | Path) -> dict[str, np.ndarray]:
    """读取固定点序的任务模板。"""
    with np.load(Path(task) / "hoi/template.npz", allow_pickle=False) as saved:
        template = {key: saved[key] for key in ("object_names", "offsets", "points_local")}
    validate_task_template(template)
    return template


def load_tracking_inputs(task: Path, names: Sequence[str]) -> tuple[dict[str, Path], dict[str, str]]:
    """按模板顺序读取跟踪网格与提示词。"""
    prompts_by_name = {obj["name"]: obj["prompt"] for obj in task_objects(task)}
    if set(names) != prompts_by_name.keys():
        raise ValueError("模板对象与任务对象不对应")
    mesh_paths = {name: tracking_mesh_path(task, name) for name in names}
    prompts = {name: prompts_by_name[name] for name in names}
    return mesh_paths, prompts


def load_hoi_task(task: str | Path) -> tuple[dict[str, np.ndarray], dict[str, Path], dict[str, str]]:
    """加载已校验的模板及按模板顺序排列的跟踪输入。"""
    task = Path(task)
    template = load_task_template(task)
    mesh_paths, prompts = load_tracking_inputs(task, template["object_names"].tolist())
    return template, mesh_paths, prompts


def validate_task_template(template: Mapping[str, np.ndarray]) -> None:
    """校验任务模板的固定点数和对象分段。"""
    validate_point_segments(
        template["points_local"],
        template["object_names"],
        template["offsets"],
        num_points=HOI_NUM_POINTS,
        label="HOI template",
    )


def template_metadata(template) -> dict:
    names = template["object_names"]
    return {
        "object_names": names.tolist(),
        "template_sha256": template_digest(template["points_local"], names, template["offsets"]),
    }


def validate_object_template(expected: dict, actual: dict) -> None:
    """训练、开环评估和部署须使用相同的物体顺序及模板点序。"""
    for key in ("template_sha256", "object_names", "num_points"):
        if expected.get(key) is None or expected[key] != actual.get(key):
            raise ValueError(f"object_pointcloud.{key} 缺失或与训练模板不符")


def transform_task_points(template, poses_camera, base_from_camera):
    """将 [..., objects, 4, 4] 位姿变换为 [..., 1024, 3] 基座系点云。"""
    # 在线与离线采用相同位姿精度。
    base_from_objects = np.asarray(base_from_camera)[..., None, :, :] @ np.asarray(poses_camera, dtype=np.float32)
    points = transform_point_segments(template["points_local"], template["offsets"], base_from_objects)
    if not np.isfinite(points).all():
        raise ValueError("HOI 变换产生非有限坐标")
    return points
