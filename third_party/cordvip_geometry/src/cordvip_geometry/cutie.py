"""FoundationPose++ Cutie：共享网络和图像特征，逐物体独立记忆。"""

import sys
from contextlib import contextmanager
from pathlib import Path

import numpy as np


def mask_to_xyxy(mask):
    columns = np.flatnonzero(mask.any(axis=0))
    if not columns.size:
        return None
    rows = np.flatnonzero(mask.any(axis=1))
    return int(columns[0]), int(rows[0]), int(columns[-1]) + 1, int(rows[-1]) + 1


class CutieAdapter:
    def __init__(self, root, checkpoint):
        import torch
        from omegaconf import OmegaConf

        root = Path(root).resolve()
        checkpoint = Path(checkpoint).expanduser().resolve()
        if not checkpoint.is_file():
            raise FileNotFoundError(
                f"Cutie checkpoint not found: {checkpoint}; run python -m cordvip_geometry download --models cutie"
            )
        sys.path.insert(0, str(root))
        from cutie.inference.image_feature_store import ImageFeatureStore
        from cutie.inference.inference_core import InferenceCore
        from cutie.model.cutie import CUTIE

        config_dir = root / "cutie/config"
        cfg = OmegaConf.load(config_dir / "eval_config.yaml")
        cfg.model = OmegaConf.load(config_dir / "model/base.yaml")
        cfg.use_long_term = False
        cfg.mem_every = 5
        self.network = CUTIE(cfg).cuda().eval()
        self.network.load_state_dict(
            torch.load(checkpoint, map_location="cpu", weights_only=True)
        )
        self.cfg = cfg
        self.core_type = InferenceCore
        self.features = ImageFeatureStore(self.network)
        self.objects = {}
        self.image = None

    def clear(self):
        self.objects.clear()

    @contextmanager
    def frame(self, rgb, frame_index):
        """同一帧的对象共用图像特征，处理完成后释放。"""
        import torch

        self.frame_index = frame_index
        try:
            self.image = torch.as_tensor(rgb, device="cuda").permute(2, 0, 1).float() / 255
            yield
        finally:
            self.features.delete(frame_index)
            self.image = None

    def initialize(self, name, mask):
        import torch

        core = self.core_type(self.network, self.cfg, image_feature_store=self.features)
        core.curr_ti = self.frame_index - 1
        core.last_mem_ti = self.frame_index
        with torch.inference_mode():
            core.step(
                self.image,
                torch.as_tensor(mask, device="cuda").long(),
                objects=[1],
                delete_buffer=False,
            )
        self.objects[name] = core

    def track(self, names):
        import torch

        if not names:
            return {}
        masks = []
        with torch.inference_mode():
            for name in names:
                core = self.objects[name]
                core.curr_ti = self.frame_index - 1
                probabilities = core.step(self.image, delete_buffer=False)
                # 阈值函数原地修改输入，保留下一帧需要的概率。
                labels = core.output_prob_to_mask(probabilities.clone(), segment_threshold=0.1)
                masks.append(labels.eq(1))
            host_masks = torch.stack(masks).cpu().numpy()
        return {name: (mask, mask_to_xyxy(mask)) for name, mask in zip(names, host_masks, strict=True)}
