"""结合可见轮廓与实测深度的多物体位姿跟踪。"""

from dataclasses import dataclass, field
from numbers import Real
from pathlib import Path
from typing import Any
import numpy as np
from .camera import RGBDFrame, RGBDRectifier, camera_rays
from .cutie import CutieAdapter
from .foundationpose import FoundationPoseTracker, TrackingFailure, track_objects
from .kalman import KalmanPose
from .mesh import MeshRaycaster
from .segmentation import SAM2Segmenter, normalize_prompt
from .weights import DEFAULT_MODELS_DIR, FOUNDATIONPOSE_VERSIONS, GROUNDING_WEIGHTS_DIR, resolve_sam_model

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
    # 连续跟踪的对照实验。初次注册和恢复始终要求 VALID。
    require_valid_tracking: bool = False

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
        positive = ("depth_tolerance_m", "max_center_l1_error_m", "kf_measurement_noise_scale")
        fractions = ("min_depth_fraction", "min_depth_coverage", "min_precision", "min_recall")
        for name in positive + fractions:
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(value, Real) or not 0 < (scalar := float(value)) < np.inf:
                raise ValueError(f"{name} must be finite and positive")
            if name in fractions and scalar > 1:
                raise ValueError(f"{name} must lie in (0, 1]")
            object.__setattr__(self, name, scalar)
        for name in ("recovery_enabled", "kalman_enabled", "require_valid_tracking"):
            if type(getattr(self, name)) is not bool:
                raise ValueError(f"{name} must be bool")


@dataclass
class SceneResult:
    """poses 仅包含当前帧接受的位姿；其余对象在 failures 中说明原因。"""

    poses: dict[str, np.ndarray]
    failures: dict[str, str] = field(default_factory=dict)


def pose_quality(mask, observed, rendered, config):
    """前景遮挡只能由 mask 外的有效传感器深度支持。"""
    valid = np.isfinite(observed) & (observed >= 0.001)
    projected = np.isfinite(rendered) & (rendered > 0)
    depth_error = np.abs(observed - rendered)
    hidden = (
        projected & ~mask & valid & (observed < rendered - config.depth_tolerance_m)
    )
    visible = projected & ~hidden
    intersection = mask & visible
    depth_target = mask & valid
    matched = depth_target & projected & (depth_error <= config.depth_tolerance_m)
    matched_count = int(matched.sum())
    mask_pixels = int(mask.sum())
    visible_pixels = int(visible.sum())
    intersection_pixels = int(intersection.sum())
    depth_support_pixels = int(depth_target.sum())
    visible_depth_pixels = int((visible & valid).sum())
    supported_intersection = int((intersection & valid).sum())
    # 有效深度充分时，才将与掩码或可见轮廓的分歧判为 LOST。
    mask_supported = (
        depth_support_pixels >= config.min_depth_pixels
        and depth_support_pixels / mask_pixels >= config.min_depth_coverage
    )
    visible_supported = (
        visible_depth_pixels >= config.min_depth_pixels
        and visible_depth_pixels / visible_pixels >= config.min_depth_coverage
    )
    if (
        mask_supported and matched_count / depth_support_pixels < config.min_depth_fraction
    ) or (
        visible_supported and supported_intersection / visible_depth_pixels < config.min_precision
    ):
        return "LOST"
    if (
        mask_supported
        and visible_supported
        and matched_count >= config.min_depth_pixels
        and intersection_pixels / visible_pixels >= config.min_precision
        and intersection_pixels / mask_pixels >= config.min_recall
    ):
        return "VALID"
    return "OCCLUDED"


@dataclass
class ObjectState:
    last_pose: np.ndarray
    prior: KalmanPose | None = None
    recovering: bool = False


def normalized_prompts(prompts):
    values = {name: normalize_prompt(prompt) for name, prompt in prompts.items()}
    if len(set(values.values())) != len(values):
        raise ValueError("Prompts must uniquely identify every object")
    return values


def check_tracking_resources(workspace, config):
    """预检安装脚本固定的源码和权重布局，以及用户选择的 Cutie 权重。"""
    workspace = Path(workspace)
    backend = workspace / "third_party/FoundationPose-plus-plus"
    models = workspace / DEFAULT_MODELS_DIR
    sam, sam_config = resolve_sam_model(models)
    sam_directory = workspace / "third_party/Grounded-SAM-2/sam2"
    grounding = models / GROUNDING_WEIGHTS_DIR
    # 连接设备前只查必需文件。内容由实际模型加载器解析一次。
    files = [
        workspace / Path(config.cutie_checkpoint).expanduser(),
        backend / "Cutie/cutie/config/eval_config.yaml",
        backend / "Cutie/cutie/config/model/base.yaml",
        sam, sam_directory / sam_config,
        grounding / "config.json", grounding / "preprocessor_config.json", grounding / "model.safetensors",
    ]
    for version in FOUNDATIONPOSE_VERSIONS:
        directory = backend / "FoundationPose/weights" / version
        files.extend((directory / "config.yml", directory / "model_best.pth"))
    if config.kalman_enabled:
        files.append(backend / "src/utils/kalman_filter_6d.py")
    for path in files:
        if not path.is_file():
            raise FileNotFoundError(f"Missing tracking resource: {path}")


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

    def _set_frame_time(self, frame: RGBDFrame, *, first: bool) -> None:
        stamp = int(frame.timestamp_ns)
        sequence = int(frame.source_sequence)
        if stamp <= 0 or sequence <= 0:
            raise ValueError("Camera timestamp and source sequence must be positive")
        if not first:
            if stamp < self.timestamp_ns:
                raise ValueError("Camera timestamp moved backwards")
            if sequence <= self.source_sequence:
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

    def _pose_geometry(self, name, pose, K):
        """通过刚体与正深度检查后，渲染候选位姿的深度。"""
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
        return self.renderers[name].render_roi(
            self.directions, pose, K, PIXEL_STRIDE, 2 * PIXEL_STRIDE
        )

    def _estimate(self, rgb, depth_m, K):
        result = SceneResult(poses={})
        sampled = depth_m[PIXEL_GRID]
        depth_valid = np.isfinite(depth_m) & (depth_m >= 0.001)
        sampled_valid = depth_valid[PIXEL_GRID]
        centers: dict[str, np.ndarray] = {}

        def pose_geometry(name, pose):
            try:
                return self._pose_geometry(name, pose, K)
            except TrackingFailure as error:
                result.failures[name] = str(error)

        def evaluate(name, mask, rendered):
            verdict = pose_quality(mask[PIXEL_GRID], sampled, rendered, self.config)
            if verdict != "VALID":
                result.failures[name] = (
                    "insufficient geometric evidence" if verdict == "OCCLUDED"
                    else "depth or silhouette disagreement"
                )
            return verdict

        def center_matches(name, pose):
            centered = pose @ self.trackers[name].object_from_center
            error = float(np.abs(centered[:3, 3] - centers[name]).sum())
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
            for pose in poses:
                geometry = pose_geometry(name, pose)
                if geometry is None or (recovering and not center_matches(name, pose)):
                    continue
                if evaluate(name, mask, geometry) != "VALID":
                    continue
                result.failures.pop(name, None)
                if not recovering:
                    self.cutie.initialize(name, mask)
                prior = KalmanPose(
                    self.backend_root, pose @ tracker.object_from_center, self.timestamp_ns,
                    self.config.kf_measurement_noise_scale,
                ) if self.config.kalman_enabled else None
                self.states[name] = ObjectState(pose, prior)
                result.poses[name] = pose
                return

        with self.cutie.frame(rgb, self.frame_index):
            # 只传播进入本帧前已注册的物体，首帧掩码已在 register 中写入。
            active = [name for name in self.trackers if name in self.states]
            pending = [name for name in self.trackers if name not in self.states]
            if pending:
                boxes, failures = self._detect_boxes(rgb, pending)
                result.failures.update(failures)
                initial_masks = self.segmenter.segment_boxes(rgb, boxes) if boxes else {}
                for name, mask in initial_masks.items():
                    register(name, mask)

            # RGBTrack RGB-D：失效期间持续传播掩码，重现后以少量旋转候选注册。
            masks, recovery_masks, seeds, predictions = {}, {}, {}, {}

            for name, (mask, box) in self.cutie.track(active).items():
                tracker = self.trackers[name]
                if np.count_nonzero(mask) <= self.config.mask_area_threshold_px:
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
                centered = self.states[name].last_pose @ tracker.object_from_center
                xy = ray[:2] * centered[2, 3]
                prior = self.states[name].prior
                if prior is not None:
                    centered, predictions[name] = prior.predict(self.timestamp_ns, xy)
                else:
                    centered = centered.copy()
                    centered[:2, 3] = xy
                seeds[name] = centered @ np.linalg.inv(tracker.object_from_center)

        candidates = track_objects(
            self.trackers, rgb, depth_m, K, self.frame_cache,
            seed_poses=seeds, iteration=self.config.track_refine_iter,
        ) if seeds else {}
        for name, pose in candidates.items():
            state = self.states[name]
            geometry = pose_geometry(name, pose)
            verdict = None
            if geometry is not None and center_matches(name, pose):
                verdict = evaluate(name, masks[name], geometry)
            if verdict == "OCCLUDED":
                continue
            # 连续跟踪的默认策略允许 LOST，严格模式仅接受 VALID。
            if verdict == "VALID" or (verdict == "LOST" and not self.config.require_valid_tracking):
                result.failures.pop(name, None)
                if state.prior is not None:
                    centered = pose @ self.trackers[name].object_from_center
                    state.prior.accept(centered, self.timestamp_ns, predictions[name])
                state.last_pose = pose
                result.poses[name] = pose
            elif self.config.recovery_enabled:
                state.recovering = True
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
