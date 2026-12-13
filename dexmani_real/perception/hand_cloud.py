"""加载 XHand 的 link 局部点云模板，由关节 FK 变换到基座系。"""

import numpy as np

from dexmani_real import ASSET_DIR
from dexmani_real.config.perception import validate_num_points
from dexmani_real.geometry.kinematics import HandFK
from dexmani_real.geometry.sampling import validate_point_segments

HAND_TEMPLATE_DIR = ASSET_DIR / "pointcloud_template" / "hand"


class HandPointCloud:
    """读取 link 局部 XYZ 模板，保留分段及点序。"""

    def __init__(self, hand_fk: HandFK, num_points: int):
        validate_num_points(num_points)
        path = HAND_TEMPLATE_DIR / f"hand_{num_points}.npz"
        with np.load(path, allow_pickle=False) as template:
            points = template["points"]
            names = template["part_names"]
            offsets = template["part_offsets"]
        validate_point_segments(
            points, names, offsets, num_points=num_points, label=f"Hand point-cloud template {path}",
        )
        self.frame_ids = tuple(hand_fk.model.getFrameId(name) for name in names.tolist())
        if any(frame_id >= hand_fk.model.nframes for frame_id in self.frame_ids):
            raise ValueError(
                f"Hand point-cloud template names a link missing from the FK model: {path}"
            )
        self.local_points = points
        self.part_offsets = offsets

    def transform_batch(self, base_from_links: np.ndarray) -> np.ndarray:
        """批量将 [T, links, 4, 4] 变换应用于固定点序的 link 局部点云。"""
        xyz = np.empty((len(base_from_links), len(self.local_points), 3), dtype=np.float32)
        # 模板已按 link 连续分段，无需为每个点复制一份 4×4 变换。
        for index, (start, end) in enumerate(zip(self.part_offsets[:-1], self.part_offsets[1:])):
            transform = base_from_links[:, index]
            segment = self.local_points[start:end] @ transform[:, :3, :3].swapaxes(1, 2)
            segment += transform[:, None, :3, 3]
            xyz[:, start:end] = segment
        return xyz
