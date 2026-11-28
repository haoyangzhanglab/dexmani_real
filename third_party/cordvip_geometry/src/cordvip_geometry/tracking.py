"""结合可见轮廓与实测深度的多物体位姿跟踪。"""

import json
import logging
from dataclasses import dataclass, field
from numbers import Real
from pathlib import Path
from typing import Any

import numpy as np

from .camera import RGBDFrame, RGBDRectifier, camera_rays
from .cutie import CutieAdapter
from .foundationpose import (
    FoundationPoseTracker,
    TrackingFailure,
    track_objects,
)
from .kalman import KalmanPose
from .mesh import MeshRaycaster
from .segmentation import SAM2Segmenter, normalize_prompt
from .weights import DEFAULT_MODELS_DIR, GROUNDING_WEIGHTS_DIR, resolve_sam_model

logger = logging.getLogger(__name__)
PIXEL_STRIDE = 4
PIXEL_GRID = np.s_[::PIXEL_STRIDE, ::PIXEL_STRIDE]
# 容纳 float32 迭代误差，拒绝明显非刚体候选。
POSE_ROTATION_ATOL = 1e-3
POSE_HOMOGENEOUS_ATOL = 1e-6


@dataclass(frozen=True)
class TrackingConfig:
    depth_tolerance_m: float = 0.015
    min_depth_pixels: int = 8
    min_depth_fraction: float = 0.5
    min_depth_coverage: float = 0.5
    min_precision: float = 0.5
    min_recall: float = 0.5

    recovery_enabled: bool = True
    mask_area_threshold_px: int = 40
    max_center_l1_error_m: float = 0.1
    recovery_hypotheses: int = 10

    cutie_checkpoint: str = "third_party/weights/cutie/cutie-base-mega.pth"
    kalman_enabled: bool = True
    kf_measurement_noise_scale: float = 0.05
    est_refine_iter: int = 3
    track_refine_iter: int = 3

    def __post_init__(self):
        if not isinstance(self.cutie_checkpoint, str) or not self.cutie_checkpoint.strip():
            raise ValueError("cutie_checkpoint must be a nonempty path")
        for name in (
            "min_depth_pixels",
            "est_refine_iter",
            "track_refine_iter",
            "mask_area_threshold_px",
            "recovery_hypotheses",
        ):
            value = getattr(self, name)
            if type(value) is not int or value < 1:
                raise ValueError(f"{name} must be a positive integer")
        for name in (
            "depth_tolerance_m",
            "max_center_l1_error_m",
            "kf_measurement_noise_scale",
        ):
            value = getattr(self, name)
            if (
                isinstance(value, bool)
                or not isinstance(value, Real)
                or not 0 < float(value) < np.inf
            ):
                raise ValueError(f"{name} must be finite and positive")
        for name in (
            "min_depth_fraction",
            "min_depth_coverage",
            "min_precision",
            "min_recall",
        ):
            value = getattr(self, name)
            if (
                isinstance(value, bool)
                or not isinstance(value, Real)
                or not 0 < float(value) <= 1
            ):
                raise ValueError(f"{name} must lie in (0, 1]")
        for name in ("recovery_enabled", "kalman_enabled"):
            if type(getattr(self, name)) is not bool:
                raise ValueError(f"{name} must be bool")


@dataclass
class SceneResult:
    """poses 仅包含当前帧接受的位姿；其余对象在 failures 中说明原因。"""

    poses: dict[str, np.ndarray]
    quality: dict[str, dict[str, float | int | None]]
    failures: dict[str, str] = field(default_factory=dict)


def pose_quality(mask, observed, rendered, config):
    """前景遮挡只能由 mask 外的有效传感器深度支持。"""
    valid = np.isfinite(observed) & (observed >= 0.001)
    projected = np.isfinite(rendered) & (rendered > 0)
    projected_count = int(projected.sum())
    depth_error = np.abs(observed - rendered)
    hidden = (
        projected & ~mask & valid & (observed < rendered - config.depth_tolerance_m)
    )
    visible = projected & ~hidden
    intersection = mask & visible
    depth_target = mask & valid
    matched = depth_target & projected & (depth_error <= config.depth_tolerance_m)
    matched_count = int(matched.sum())
    residual = depth_error[depth_target & projected]
    mask_pixels = int(mask.sum())
    visible_pixels = int(visible.sum())
    intersection_pixels = int(intersection.sum())
    depth_support_pixels = int(depth_target.sum())
    visible_depth_pixels = int((visible & valid).sum())
    supported_intersection = int((intersection & valid).sum())
    metrics = {
        "mask_pixels": mask_pixels,
        "visible_pixels": visible_pixels,
        "precision": intersection_pixels / max(1, visible_pixels),
        "recall": intersection_pixels / max(1, mask_pixels),
        "iou": float(intersection_pixels / max(1, (mask | visible).sum())),
        "depth_pixels": matched_count,
        "depth_fraction": matched_count / max(1, depth_support_pixels),
        "depth_coverage": int((projected & valid).sum()) / max(1, projected_count),
        "depth_support_pixels": depth_support_pixels,
        "visible_depth_pixels": visible_depth_pixels,
        "mask_depth_coverage": depth_support_pixels / max(1, mask_pixels),
        "visible_depth_coverage": visible_depth_pixels / max(1, visible_pixels),
        "supported_precision": supported_intersection / max(1, visible_depth_pixels),
        "supported_recall": supported_intersection / max(1, depth_support_pixels),
        "median_depth_error_m": float(np.median(residual)) if len(residual) else None,
        "occluded_fraction": float(hidden.sum() / max(1, projected_count)),
    }
    # 有效深度充分时，才将与 Mask 或可见轮廓的分歧判为 LOST。
    mask_supported = (
        depth_support_pixels >= config.min_depth_pixels
        and metrics["mask_depth_coverage"] >= config.min_depth_coverage
    )
    visible_supported = (
        visible_depth_pixels >= config.min_depth_pixels
        and metrics["visible_depth_coverage"] >= config.min_depth_coverage
    )
    if (
        mask_supported
        and metrics["depth_fraction"] < config.min_depth_fraction
    ) or (visible_supported and metrics["supported_precision"] < config.min_precision):
        return metrics, "LOST"
    if (
        mask_supported
        and visible_supported
        and matched_count >= config.min_depth_pixels
        and metrics["precision"] >= config.min_precision
        and metrics["recall"] >= config.min_recall
    ):
        return metrics, "VALID"
    return metrics, "OCCLUDED"


def pose_depth_quality(observed, rendered, config):
    """纯深度验证允许前景遮挡，仍要求 CAD 有足够的直接深度匹配。"""
    projected = np.isfinite(rendered) & (rendered > 0)
    support = projected & np.isfinite(observed) & (observed >= 0.001)
    residual = observed[support] - rendered[support]
    depth_error = np.abs(residual)
    matched_count = int(np.count_nonzero(depth_error <= config.depth_tolerance_m))
    hidden_count = int(np.count_nonzero(residual < -config.depth_tolerance_m))
    support_count = len(residual)
    projected_count = int(projected.sum())
    visible_count = projected_count - hidden_count
    visible_depth_count = support_count - hidden_count
    coverage = support_count / max(1, projected_count)
    visible_coverage = visible_depth_count / max(1, visible_count)
    fraction = matched_count / max(1, visible_depth_count)
    metrics: dict[str, float | int | None] = {
        "mask_pixels": -1,
        "visible_pixels": visible_count,
        "precision": -1,
        "recall": -1,
        "iou": -1,
        "occluded_fraction": hidden_count / max(1, projected_count),
        "depth_pixels": matched_count,
        "depth_fraction": fraction,
        "depth_coverage": coverage,
        "depth_support_pixels": support_count,
        "visible_depth_pixels": visible_depth_count,
        "mask_depth_coverage": -1,
        "visible_depth_coverage": visible_coverage,
        "supported_precision": -1,
        "supported_recall": -1,
        "median_depth_error_m": float(np.median(depth_error)) if support_count else None,
    }
    # 实测前景遮挡至少一半投影时，可用深度充分的可见区域作为面积基准。
    match_area = (
        visible_count
        if hidden_count >= visible_count and visible_coverage >= config.min_depth_coverage
        else projected_count
    )
    min_matches = match_area * config.min_depth_coverage * config.min_depth_fraction
    accepted = (
        visible_depth_count >= config.min_depth_pixels
        and coverage >= config.min_depth_coverage
        and fraction >= config.min_depth_fraction
        and matched_count >= max(config.min_depth_pixels, min_matches)
    )
    return metrics, accepted


def pose_motion(previous, current, tracker, dt):
    """在居中网格坐标中比较位姿，避免物体原点偏移引入额外平移。"""
    previous = previous @ tracker.object_from_center
    current = current @ tracker.object_from_center
    displacement = current[:3, 3] - previous[:3, 3]
    translation = np.sqrt(np.sum(displacement * displacement))
    trace = np.einsum("ij,ij->", previous[:3, :3], current[:3, :3])
    rotation = np.arccos(np.clip((trace - 1) / 2, -1, 1), dtype=trace.dtype)
    return {
        "translation_delta_m": float(translation),
        "rotation_delta_rad": float(rotation),
        "pose_dt_s": dt,
    }


@dataclass
class ObjectState:
    last_pose: tuple[np.ndarray, int]
    prior: KalmanPose | None = None
    recovering: bool = False


def normalized_prompts(prompts):
    values = {name: normalize_prompt(prompt) for name, prompt in prompts.items()}
    if len(set(values.values())) != len(values):
        raise ValueError("Prompts must uniquely identify every object")
    return values


def check_tracking_resources(workspace, config, prompts):
    """预检安装脚本固定的源码和权重布局，以及用户选择的 Cutie 权重。"""
    normalized_prompts(prompts)
    workspace = Path(workspace)
    backend = workspace / "third_party/FoundationPose-plus-plus"
    models = workspace / DEFAULT_MODELS_DIR
    sam, sam_config = resolve_sam_model(models)
    sam_directory = workspace / "third_party/Grounded-SAM-2/sam2"
    grounding = models / GROUNDING_WEIGHTS_DIR
    configs = [
        backend / "Cutie/cutie/config/eval_config.yaml", backend / "Cutie/cutie/config/model/base.yaml",
        sam_directory / sam_config, grounding / "config.json", grounding / "preprocessor_config.json",
    ]
    files = [workspace / Path(config.cutie_checkpoint).expanduser(), sam, grounding / "model.safetensors"]
    for version in ("2023-10-28-18-33-37", "2024-01-11-20-02-45"):
        directory = backend / "FoundationPose/weights" / version
        configs.append(directory / "config.yml")
        files.append(directory / "model_best.pth")
    if config.kalman_enabled:
        files.append(backend / "src/utils/kalman_filter_6d.py")
    for path in files + configs:
        if not path.is_file():
            raise FileNotFoundError(f"Missing tracking resource: {path}")

    import yaml

    for path in configs:
        try:
            with path.open(encoding="utf-8") as stream:
                settings = json.load(stream) if path.suffix == ".json" else yaml.safe_load(stream)
        except (ValueError, yaml.YAMLError) as exc:
            raise ValueError(f"Invalid tracking configuration {path}: {exc}") from exc
        if not isinstance(settings, dict):
            raise TypeError(f"Expected a configuration mapping in {path}")


class SceneTracker:
    source_sequence: int
    timestamp_ns: int

    def __init__(
        self,
        mesh_paths,
        *,
        workspace,
        config: TrackingConfig = TrackingConfig(),  # noqa: B008 — 不可变配置可共享。
    ):
        if not mesh_paths:
            raise ValueError("SceneTracker requires at least one object mesh")
        for name, mesh_path in mesh_paths.items():
            if not Path(mesh_path).is_file():
                raise FileNotFoundError(f"{name}: CAD mesh not found: {mesh_path}")
        import torch

        self.config = config
        workspace = Path(workspace)
        self.backend_root = workspace / "third_party/FoundationPose-plus-plus"
        self.cutie = CutieAdapter(
            self.backend_root / "Cutie",
            workspace / Path(config.cutie_checkpoint).expanduser(),
        )
        models_dir = workspace / DEFAULT_MODELS_DIR
        checkpoint, sam_config = resolve_sam_model(models_dir)
        self.segmenter = SAM2Segmenter(
            workspace,
            checkpoint,
            sam_config,
            models_dir,
        )
        self.trackers = {}
        self.renderers = {}
        shared = None
        for name, path in mesh_paths.items():
            tracker = FoundationPoseTracker(
                self.backend_root / "FoundationPose",
                path,
                shared_with=shared,
            )
            shared = shared or tracker
            self.trackers[name] = tracker
            self.renderers[name] = MeshRaycaster(tracker.mesh)

        # 预热固定尺寸网络，让 worker 就绪后可直接处理首帧。
        with torch.inference_mode():
            sam_model = self.segmenter.image_predictor.model
            image_size = sam_model.image_size
            image = torch.zeros((1, 3, image_size, image_size), device="cuda").to(
                memory_format=torch.channels_last
            )
            with torch.autocast("cuda", dtype=torch.bfloat16):
                sam_model.forward_image(image)
            refiner = next(iter(self.trackers.values())).estimator.refiner
            inputs = torch.zeros(
                (len(self.trackers), 6, *refiner.cfg.input_resize), device="cuda"
            )
            with (
                torch.backends.cudnn.flags(enabled=False),
                torch.autocast("cuda", dtype=torch.float16),
            ):
                refiner.model(inputs, inputs)
            torch.cuda.synchronize()

    def initialize(self, frame: RGBDFrame, prompts: dict[str, str]) -> SceneResult:
        """重置 episode 并处理首帧；未成功对象由后续 track 继续初始化。"""
        if set(prompts) != set(self.trackers):
            raise ValueError("Prompts must cover every object")
        self.prompts = normalized_prompts(prompts)
        self.states: dict[str, ObjectState] = {}
        self._set_frame_time(frame, first=True)
        self.cutie.clear()
        self.frame_index = 0
        self.frame_signature = (
            frame.K.copy(),
            frame.distortion_model,
            tuple(frame.distortion_coeffs),
        )
        self.frame_cache: dict[str, Any] = {}

        self.rectifier = RGBDRectifier(
            frame.depth_m.shape, frame.K, frame.distortion_model, frame.distortion_coeffs
        )
        rgb, depth_m = self.rectifier.apply(frame.rgb, frame.depth_m)
        self.directions = camera_rays(depth_m.shape, frame.K, PIXEL_STRIDE)

        return self._estimate(rgb, depth_m, frame.K)

    def track(self, frame: RGBDFrame) -> SceneResult:
        K, model, coeffs = self.frame_signature
        if (
            not np.array_equal(frame.K, K)
            or frame.distortion_model != model
            or tuple(frame.distortion_coeffs) != coeffs
        ):
            raise ValueError("Camera parameters changed within episode")
        rgb, depth_m = self.rectifier.apply(frame.rgb, frame.depth_m)
        self._set_frame_time(frame, first=False)
        self.frame_index += 1
        return self._estimate(rgb, depth_m, frame.K)

    def refine_from_pose(self, name, frame, seed, seed_ns):
        """用同段已验证的位姿对一帧做离线 refinement 和深度校验。"""
        rgb, depth_m = self.rectifier.apply(frame.rgb, frame.depth_m)
        pose = track_objects(
            {name: self.trackers[name]}, rgb, depth_m, frame.K, self.frame_cache,
            seed_poses={name: seed}, iteration=self.config.track_refine_iter,
        )[name]
        elapsed = abs(int(frame.timestamp_ns) - int(seed_ns)) / 1e9
        try:
            rendered, motion = self._pose_geometry(name, pose, frame.K, seed, elapsed)
        except TrackingFailure:
            return None
        metrics, accepted = pose_depth_quality(depth_m[PIXEL_GRID], rendered, self.config)
        if not accepted:
            return None
        return pose, metrics | motion | {"mask_source": 0}

    def _set_frame_time(self, frame: RGBDFrame, *, first: bool) -> None:
        stamp = int(frame.timestamp_ns)
        sequence = int(frame.source_sequence)
        if stamp <= 0 or sequence <= 0:
            raise ValueError("Camera timestamp and source sequence must be positive")
        self.frame_dt_s = 0.0 if first else (stamp - self.timestamp_ns) / 1e9
        self.source_frame_gap = 0 if first else sequence - self.source_sequence
        if not first:
            if self.frame_dt_s < 0:
                raise ValueError("Camera timestamp moved backwards")
            if self.source_frame_gap <= 0:
                raise ValueError("SceneTracker requires a new camera source sequence")
        self.timestamp_ns = stamp
        self.source_sequence = sequence

    def _detect_boxes(self, rgb, names):
        text = ". ".join(self.prompts[name] for name in names)
        candidates = self.segmenter.detect(rgb, text)
        by_prompt: dict[str, list[np.ndarray]] = {}
        for candidate in candidates:
            prompt = candidate["label"].strip().lower().rstrip(". ")
            by_prompt.setdefault(prompt, []).append(candidate["box_xyxy"])
        boxes, failures = {}, {}
        for name in names:
            prompt = self.prompts[name]
            matches = by_prompt.get(prompt, ())
            if not matches:
                failures[name] = f"no detection for {prompt!r}"
            elif len(matches) == 1:
                boxes[name] = matches[0]
            else:
                failures[name] = f"expected one detection for {prompt!r}, got {len(matches)}"
        return boxes, failures

    def _pose_geometry(self, name, pose, K, reference, dt):
        """检查候选刚体位姿，生成与当前 Mask 无关的几何证据。"""
        if np.shape(pose) != (4, 4) or not np.isfinite(pose).all():
            raise TrackingFailure("FoundationPose returned nonfinite/invalid pose")
        if not np.allclose(pose[3], (0, 0, 0, 1), atol=POSE_HOMOGENEOUS_ATOL, rtol=0):
            raise TrackingFailure(
                "FoundationPose returned invalid homogeneous final row"
            )
        rotation = pose[:3, :3]
        if (
            np.max(np.abs(rotation.T @ rotation - np.eye(3))) > POSE_ROTATION_ATOL
            or abs(np.linalg.det(rotation) - 1) > POSE_ROTATION_ATOL
        ):
            raise TrackingFailure("FoundationPose returned invalid SO(3) rotation")
        # refinement 使用居中网格位姿，其中心必须位于相机前方。
        centered_z = pose[2] @ self.trackers[name].object_from_center[:, 3]
        if centered_z <= 0:
            raise TrackingFailure(
                "FoundationPose centered pose must be in front of the camera"
            )
        rendered = self.renderers[name].render_roi(
            self.directions, pose, K, PIXEL_STRIDE, 2 * PIXEL_STRIDE
        )
        if reference is None:
            motion = {
                "translation_delta_m": 0.0,
                "rotation_delta_rad": 0.0,
                "pose_dt_s": 0.0,
            }
        else:
            motion = pose_motion(reference, pose, self.trackers[name], dt)
        return rendered, motion

    def _estimate(self, rgb, depth_m, K):
        result = SceneResult(
            poses={},
            quality={name: {} for name in self.trackers},
        )
        sampled = depth_m[PIXEL_GRID]
        depth_valid = np.isfinite(depth_m) & (depth_m >= 0.001)
        sampled_valid = depth_valid[PIXEL_GRID]
        centers: dict[str, np.ndarray] = {}

        def pose_geometry(name, pose, reference=None):
            previous, dt = None, 0.0
            if reference is not None:
                previous, reference_ns = reference
                dt = (self.timestamp_ns - reference_ns) / 1e9
            try:
                return self._pose_geometry(name, pose, K, previous, dt)
            except TrackingFailure as error:
                result.failures[name] = str(error)

        def evaluate(name, mask, geometry, *, registering):
            rendered, motion = geometry
            metrics, verdict = pose_quality(
                mask[PIXEL_GRID], sampled, rendered, self.config,
            )
            metrics.update(
                mask_source=1,
                dt_s=self.frame_dt_s,
                source_frame_gap=self.source_frame_gap,
                **motion,
            )
            result.quality[name].update(metrics)
            # 连续跟踪中的密集几何矛盾仅用于诊断；注册必须建立充分的一致性。
            if verdict == "VALID" or (not registering and verdict == "LOST"):
                result.failures.pop(name, None)
                return True
            result.failures[name] = (
                "insufficient geometric evidence" if verdict == "OCCLUDED"
                else "depth or silhouette disagreement"
            )
            return False

        def center_matches(name, pose):
            centered = pose @ self.trackers[name].object_from_center
            error = float(np.abs(centered[:3, 3] - centers[name]).sum())
            result.quality[name]["center_l1_error_m"] = error
            if not np.isfinite(error) or error > self.config.max_center_l1_error_m:
                result.failures[name] = "pose center disagrees with masked depth"
                return False
            return True

        def register(name, mask, *, recovering=False):
            tracker = self.trackers[name]
            if (
                not recovering
                and np.count_nonzero(mask[PIXEL_GRID] & sampled_valid) < self.config.min_depth_pixels
            ):
                result.failures[name] = "insufficient segmented depth"
                return
            try:
                poses = tracker.register(
                    rgb, depth_m, K, mask,
                    hypothesis_count=self.config.recovery_hypotheses if recovering else None,
                    iteration=self.config.track_refine_iter if recovering else self.config.est_refine_iter,
                )
            except TrackingFailure as error:
                result.failures[name] = str(error)
                return
            reference = self.states[name].last_pose if recovering else None
            for pose in poses:
                result.quality[name] = {
                    key: value for key, value in result.quality[name].items()
                    if key == "mask_area_pixels"
                }
                geometry = pose_geometry(name, pose, reference)
                if geometry is None or (recovering and not center_matches(name, pose)):
                    continue
                if not evaluate(name, mask, geometry, registering=True):
                    continue
                if not recovering:
                    self.cutie.initialize(name, mask)
                else:
                    logger.info("%s: REACQUIRE -> TRACKING", name)
                prior = KalmanPose(
                    self.backend_root, pose @ tracker.object_from_center, self.timestamp_ns,
                    self.config.kf_measurement_noise_scale,
                ) if self.config.kalman_enabled else None
                self.states[name] = ObjectState((pose, self.timestamp_ns), prior)
                result.poses[name] = pose
                return

        with self.cutie.frame(rgb, self.frame_index):
            pending = [name for name in self.trackers if name not in self.states]
            if pending:
                boxes, failures = self._detect_boxes(rgb, pending)
                result.failures.update(failures)
                initial_masks = self.segmenter.segment_boxes(rgb, boxes) if boxes else {}
                for name, mask in initial_masks.items():
                    register(name, mask)

            # RGBTrack RGB-D：失效期间持续传播掩码，重现后以少量旋转候选注册。
            masks, recovery_masks, seeds, predictions = {}, {}, {}, {}

            active = [name for name in self.trackers if name not in pending]
            for name, (mask, box) in self.cutie.track(active).items():
                tracker = self.trackers[name]
                area = int(np.count_nonzero(mask))
                result.quality[name]["mask_area_pixels"] = area
                if area <= self.config.mask_area_threshold_px:
                    result.failures[name] = "insufficient Cutie foreground"
                    continue
                if np.count_nonzero(mask[PIXEL_GRID] & sampled_valid) < self.config.min_depth_pixels:
                    result.failures[name] = "insufficient segmented depth"
                    continue
                # bbox 上界不含前景末像素；粗中心与跟踪种子共用同一条相机射线。
                pixel = np.array([(box[0] + box[2] - 1) / 2,
                                  (box[1] + box[3] - 1) / 2, 1.0])
                ray = np.linalg.solve(K, pixel)
                x0, y0, x1, y1 = box
                roi = np.s_[y0:y1, x0:x1]
                valid_depth = mask[roi] & depth_valid[roi]
                centers[name] = ray * np.median(depth_m[roi][valid_depth])
                if self.states[name].recovering:
                    recovery_masks[name] = mask
                    continue
                masks[name] = mask
                centered = self.states[name].last_pose[0] @ tracker.object_from_center
                xy = ray[:2] * centered[2, 3]
                prior = self.states[name].prior
                if prior is not None:
                    centered, predictions[name] = prior.predict(self.timestamp_ns, xy)
                else:
                    centered = centered.copy()
                    centered[:2, 3] = xy
                seeds[name] = centered @ np.linalg.inv(tracker.object_from_center)

        candidates = track_objects(
            {name: self.trackers[name] for name in seeds}, rgb, depth_m, K, self.frame_cache,
            seed_poses=seeds, iteration=self.config.track_refine_iter,
        ) if seeds else {}
        for name, pose in candidates.items():
            geometry = pose_geometry(name, pose, self.states[name].last_pose)
            if geometry is None or not center_matches(name, pose):
                if self.config.recovery_enabled:
                    self.states[name].recovering = True
                    logger.info("%s: TRACKING -> REACQUIRE", name)
            elif evaluate(name, masks[name], geometry, registering=False):
                state = self.states[name]
                if state.prior is not None:
                    centered = pose @ self.trackers[name].object_from_center
                    state.prior.accept(centered, self.timestamp_ns, predictions[name])
                state.last_pose = pose, self.timestamp_ns
                result.poses[name] = pose
        # 本帧新失效的对象从下一帧开始尝试恢复。
        for name, mask in recovery_masks.items():
            register(name, mask, recovering=True)

        for name in self.trackers:
            if name not in result.poses:
                reason = result.failures.get(name, "awaiting sufficient observation")
                status = ("INITIALIZING" if name not in self.states
                         else "REACQUIRE" if self.states[name].recovering else "TRACKING")
                result.failures[name] = f"{status}; {reason}"
        return result
