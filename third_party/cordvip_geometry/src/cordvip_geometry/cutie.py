"""FoundationPose++ Cutie：共享网络和图像特征，逐物体独立记忆。"""

import sys
from pathlib import Path

import numpy as np


def mask_to_xyxy(mask):
    rows, columns = np.nonzero(mask)
    if not rows.size:
        return None
    return (
        int(columns.min()),
        int(rows.min()),
        int(columns.max()) + 1,
        int(rows.max()) + 1,
    )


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
        self.frame_index = -1
        self.clear()

    def clear(self):
        self.features.delete(self.frame_index)
        self.objects = {}
        self.frame_index = -1
        self.image = None

    def begin_frame(self, rgb, frame_index):
        import torch

        self.features.delete(self.frame_index)
        self.frame_index = frame_index
        self.image = torch.as_tensor(rgb, device="cuda").permute(2, 0, 1).float() / 255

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

    def track(self, name):
        import cv2
        import torch

        core = self.objects[name]
        core.curr_ti = self.frame_index - 1
        with torch.inference_mode():
            probabilities = core.step(self.image, delete_buffer=False)
            # 上游阈值函数原地修改概率；输出与下一帧使用的 last_mask 共享存储。
            mask = (
                core.output_prob_to_mask(probabilities.clone(), segment_threshold=0.1)
                .cpu()
                .numpy()
                == 1
            )
        eroded = cv2.erode(mask.astype(np.uint8), np.ones((5, 5), np.uint8))
        return mask, mask_to_xyxy(eroded)
