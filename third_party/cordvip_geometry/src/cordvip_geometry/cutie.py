"""Cutie 共享图像特征，每个物体独立维护跟踪记忆。"""

import sys
from contextlib import contextmanager
from pathlib import Path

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

        core = self.core_type(self.network, self.network.cfg, image_feature_store=self.features)
        core.curr_ti = self.frame_index - 1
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
                # 每个 core 只跟踪物体 1。输出可能与下一帧记忆共享存储，阈值只作用于副本。
                scores = core.step(self.image, delete_buffer=False).clone()
                scores[1].sub_(0.1)
                masks.append(scores.argmax(dim=0).eq(1))
            host_masks = torch.stack(masks).cpu().numpy()
        return dict(zip(names, host_masks, strict=True))
