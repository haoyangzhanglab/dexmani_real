"""感知模型的下载位置、官方 revision 与 SAM 配置配对。"""

from pathlib import Path
from typing import Any

DEFAULT_MODELS_DIR = Path("third_party/weights")
DEFAULT_SAM_VARIANT = "small"
CUTIE_RELEASE = "v1.0"
FOUNDATIONPOSE_VERSIONS = ("2023-10-28-18-33-37", "2024-01-11-20-02-45")
GROUNDING_WEIGHTS_DIR = "grounding-dino-base"
SHAPE_WEIGHTS_DIR = "Hunyuan3D-2.1"
SHAPE_CONFIG_PATH = "hunyuan3d-dit-v2-1/config.yaml"
SHAPE_CHECKPOINT_PATH = "hunyuan3d-dit-v2-1/model.fp16.ckpt"

SAM_MODELS: dict[str, dict[str, str]] = {
    "small": {
        "config": "configs/sam2.1/sam2.1_hiera_s.yaml",
        "repo_id": "facebook/sam2.1-hiera-small",
        "revision": "ee5bba1d82bb8749febdf90f45e84b687142ba03",
        "weight": "sam2.1_hiera_small.pt",
    },
    "large": {
        "config": "configs/sam2.1/sam2.1_hiera_l.yaml",
        "repo_id": "facebook/sam2.1-hiera-large",
        "revision": "665f8e2ad61cf5f53d65644ff27c8ee525124610",
        "weight": "sam2.1_hiera_large.pt",
    },
}
GROUNDING_MODEL: dict[str, Any] = {
    "repo_id": "IDEA-Research/grounding-dino-base",
    "revision": "12bdfa3120f3e7ec7b434d90674b3396eccf88eb",
    "directory": GROUNDING_WEIGHTS_DIR,
    "patterns": ["*.json", "model.safetensors", "vocab.txt", "README.md", "LICENSE*"],
}
SHAPE_MODEL: dict[str, Any] = {
    "repo_id": "tencent/Hunyuan3D-2.1",
    "revision": "0b94677654c57bb9a6b6845cd7b704ccf551d327",
    "directory": SHAPE_WEIGHTS_DIR,
    "patterns": [
        SHAPE_CONFIG_PATH,
        SHAPE_CHECKPOINT_PATH,
        "README.md",
        "LICENSE*",
    ],
}


def resolve_sam_model(models_dir, variant=None, checkpoint=None, config=None):
    if checkpoint is not None or config is not None:
        if checkpoint is None or config is None:
            raise ValueError("--sam-checkpoint 与 --sam-config 必须完整配对")
        if variant is not None:
            raise ValueError("自训配对不能同时指定 --sam-variant")
        return Path(checkpoint).expanduser().resolve(), config
    model = SAM_MODELS[variant or DEFAULT_SAM_VARIANT]
    return Path(models_dir) / model["weight"], model["config"]


def download_models(models, models_dir, sam_variant=DEFAULT_SAM_VARIANT):
    from huggingface_hub import snapshot_download

    for name in models:
        if name == "cutie":
            import torch
            destination = Path(models_dir) / "cutie/cutie-base-mega.pth"
            destination.parent.mkdir(parents=True, exist_ok=True)
            if not destination.is_file():
                torch.hub.download_url_to_file(
                    f"https://github.com/hkchengrex/Cutie/releases/download/{CUTIE_RELEASE}/cutie-base-mega.pth",
                    str(destination),
                )
            continue
        spec: dict[str, Any]
        if name == "sam":
            model = SAM_MODELS[sam_variant]
            spec = dict(model, directory=".", patterns=[model["weight"]])
        else:
            spec = {"grounding": GROUNDING_MODEL, "shape": SHAPE_MODEL}[name]
        snapshot_download(
            repo_id=spec["repo_id"],
            revision=spec["revision"],
            allow_patterns=spec["patterns"],
            local_dir=Path(models_dir) / spec["directory"],
        )
