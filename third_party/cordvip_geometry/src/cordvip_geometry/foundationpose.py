"""共享模型权重的 FoundationPose 注册与位姿 refinement。"""

import sys
from pathlib import Path
import numpy as np
from .mesh import MeshRaycaster, load_mesh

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


def load_trackers(root, mesh_paths):
    trackers = {}
    scorer = refiner = None
    for name, path in mesh_paths.items():
        mesh = load_mesh(path)
        if not trackers:
            sys.path.insert(0, str(Path(root).expanduser().resolve()))
            import nvdiffrast.torch as dr
            from estimater import FoundationPose

            context = dr.RasterizeCudaContext()

        estimator = FoundationPose(mesh=mesh, glctx=context, scorer=scorer, refiner=refiner)
        # 首个估计器加载权重，其余物体只需各自的网格和位姿。
        scorer, refiner = estimator.scorer, estimator.refiner
        trackers[name] = FoundationPoseTracker(estimator, mesh)
    return trackers, refiner


class FoundationPoseTracker:
    def __init__(self, estimator, mesh):
        self.estimator = estimator
        # 网格中心固定，跟踪时可直接复用两个方向的变换。
        self.center_from_object = self.estimator.tf_to_centered_mesh.detach().cpu().numpy()
        self.object_from_center = np.linalg.inv(self.center_from_object)
        self.renderer = MeshRaycaster(mesh)

    def register(self, rgb, depth_m, intrinsics, mask, *, hypothesis_count, iteration):
        """返回按 scorer 降序排列的物体系到相机系候选，交由场景验证。"""
        import torch

        estimator = self.estimator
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
            # 深度不足时后端只返回平移猜测，不能当作已评分的候选位姿。
            return poses if estimator.pose_last is not None else ()
        finally:
            estimator.rot_grid = rotations
            # 只有 SceneTracker 验证后的位姿才能作为跟踪初值。
            estimator.pose_last = None


def track_objects(
    trackers, rgb, depth_m, intrinsics, frame_cache, *,
    seed_poses, iteration,
):
    """从显式初值合批生成候选，不改变已接受的跟踪状态。"""
    import torch
    from learning.training.predict_pose_refine import render_crops, sample_observed_crops

    names = list(seed_poses)
    estimators = [trackers[name].estimator for name in names]
    refiner = estimators[0].refiner
    centered = [seed_poses[name] @ trackers[name].object_from_center for name in names]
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
