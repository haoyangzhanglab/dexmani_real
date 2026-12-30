from pathlib import Path
import numpy as np
from dexmani_real.configs.real import RealConfig
from dexmani_real.geometry.sampling import validate_point_segments
from dexmani_real.paths import ASSET_DIR

HAND_TEMPLATE_DIR = ASSET_DIR / "pointcloud_template" / "hand"

def hand_template_path(runtime: RealConfig) -> Path:
    directory = runtime.environment.hand_template_dir
    root = HAND_TEMPLATE_DIR if directory is None else Path(directory).expanduser()
    return root / f"hand_{runtime.hand_num_points}.npz"

def load_hand_template(runtime: RealConfig):
    path = hand_template_path(runtime)
    with np.load(path, allow_pickle=False) as template:
        points = template["points"]
        names = template["part_names"]
        offsets = template["part_offsets"]
    validate_point_segments(points, names, offsets, num_points=runtime.hand_num_points, label=str(path))

    return points, names, offsets
