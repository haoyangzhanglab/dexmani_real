"""共享模型权重的 FoundationPose 注册与位姿 refinement。"""

import importlib
import sys
from pathlib import Path

import numpy as np

from .mesh import load_mesh


class TrackingFailure(RuntimeError):
    """当前观测的匹配、深度或位姿证据不足，允许后续帧重试；后端异常直接传播。"""


def prepare_tracking_frame(rgb, depth_m, intrinsics, render_size, cache):
    """共享同帧预处理；缓存限于相机参数和图像尺寸固定的当前段。"""
    import torch
    from Utils import (
        bilateral_filter_depth,
        depth2xyzmap_batch,
        erode_depth,
        make_crop_grid_constants,
        projection_matrix_from_intrinsics,
    )

    if not cache:
        # 渲染保留相机内参精度，深度反投影使用 float32。
        cache.update(
            rgb=torch.empty(rgb.shape, device="cuda", dtype=torch.float32),
            depth=torch.empty(depth_m.shape, device="cuda", dtype=torch.float32),
            K=torch.as_tensor(intrinsics, device="cuda"),
            K_float32=torch.as_tensor(intrinsics, device="cuda", dtype=torch.float32),
            projection=torch.as_tensor(
                projection_matrix_from_intrinsics(
                    intrinsics, *depth_m.shape, znear=0.001, zfar=100
                ),
                device="cuda",
                dtype=torch.float32,
            ),
            crop_grid=make_crop_grid_constants(
                depth_m.shape, render_size, "cuda", torch.float32
            ),
        )
    cache["rgb"].copy_(torch.from_numpy(rgb))
    cache["depth"].copy_(torch.from_numpy(depth_m))
    depth = erode_depth(cache["depth"], radius=2, device="cuda")
    depth = bilateral_filter_depth(depth, radius=2, device="cuda")
    xyz_map = depth2xyzmap_batch(depth[None], cache["K_float32"][None], zfar=np.inf)[0]
    return cache["rgb"], xyz_map


class FoundationPoseTracker:
    def __init__(self, root, mesh_path, *, shared_with=None):
        self.mesh = load_mesh(mesh_path, simplify=True)

        if shared_with is None:
            import torch

            if not torch.cuda.is_available():
                raise RuntimeError("FoundationPose requires CUDA")
            sys.path.insert(0, str(Path(root).expanduser().resolve()))
            estimator_module = importlib.import_module("estimater")
            import nvdiffrast.torch as dr

            estimator_type = estimator_module.FoundationPose
            context = dr.RasterizeCudaContext()
            scorer = refiner = None
        else:
            shared = shared_with.estimator
            estimator_type = type(shared)
            context, scorer, refiner = shared.glctx, shared.scorer, shared.refiner

        self.estimator = estimator_type(
            mesh=self.mesh,
            glctx=context,
            scorer=scorer,
            refiner=refiner,
        )
        # 连续性检查在 CPU 上执行；静态几何只复制一次。
        self.object_from_center = np.linalg.inv(
            self.estimator.tf_to_centered_mesh.detach().cpu().numpy()
        )

    def register(self, rgb, depth_m, intrinsics, mask, *, hypothesis_count=None, iteration=10):
        """返回按 scorer 降序排列的物体系到相机系候选，交由场景验证。"""
        import torch

        estimator = self.estimator
        estimator.pose_last = None
        rotations = estimator.rot_grid
        if hypothesis_count is not None:
            indices = torch.linspace(
                0, len(rotations) - 1, min(hypothesis_count, len(rotations)),
                device=rotations.device, dtype=torch.long,
            )
            estimator.rot_grid = rotations[indices]
        try:
            with torch.backends.cudnn.flags(
                enabled=True, deterministic=True, benchmark=False
            ):
                poses = estimator.register(
                    K=intrinsics,
                    rgb=rgb,
                    depth=depth_m,
                    ob_mask=mask,
                    iteration=iteration,
                    return_candidates=True,
                )
        finally:
            estimator.rot_grid = rotations
        if estimator.pose_last is None:
            raise TrackingFailure(
                "FoundationPose registration did not initialize tracking"
            )
        # 原生 pose_last 只用于判断注册是否成功；SceneTracker 持有已验证位姿。
        estimator.pose_last = None
        return poses


def track_objects(
    trackers, rgb, depth_m, intrinsics, frame_cache, *,
    seed_poses, iteration=3,
):
    """从显式初值合批生成候选，不改变已接受的跟踪状态。"""
    import torch
    from learning.training.predict_pose_refine import (
        render_crops,
        sample_observed_crops,
    )

    names = list(trackers)
    estimators = [tracker.estimator for tracker in trackers.values()]
    refiner = estimators[0].refiner
    centered = [seed_poses[name] @ tracker.object_from_center for name, tracker in trackers.items()]
    poses = torch.as_tensor(np.stack(centered), device="cuda", dtype=torch.float32)
    with torch.inference_mode():
        rgb_tensor, xyz_map = prepare_tracking_frame(
            rgb, depth_m, intrinsics, refiner.cfg.input_resize, frame_cache
        )
        for _ in range(iteration):
            crops = [
                render_crops(
                    refiner.cfg.input_resize,
                    poses[index : index + 1],
                    image_size=depth_m.shape,
                    K=frame_cache["K"],
                    projection_mat=frame_cache["projection"],
                    crop_ratio=refiner.cfg.crop_ratio,
                    mesh_diameter=estimator.diameter,
                    glctx=estimator.glctx,
                    mesh_tensors=estimator.mesh_tensors,
                )
                for index, estimator in enumerate(estimators)
            ]
            transforms, rendered_rgb, rendered_xyz, diameters = (
                torch.cat(values) for values in zip(*crops)
            )
            batch = sample_observed_crops(
                poses,
                rgb_tensor,
                xyz_map,
                transforms,
                rendered_rgb,
                rendered_xyz,
                diameters,
                refiner.cfg.input_resize,
                grid_constants=frame_cache["crop_grid"],
            )
            # 避免 cuDNN 随 batch 大小切换卷积算法。
            with torch.backends.cudnn.flags(enabled=False):
                poses = refiner.refine(batch)

        mesh_transforms = torch.stack(
            [estimator.tf_to_centered_mesh for estimator in estimators]
        )
        output = (poses @ mesh_transforms).cpu().numpy()

    return dict(zip(names, output))
