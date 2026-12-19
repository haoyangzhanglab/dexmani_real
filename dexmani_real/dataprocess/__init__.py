"""离线检查、标注和按连续段导出 Zarr 训练集。"""

SUPERVISION_SOURCES = {"human": ("teleop", "dagger_intervention"), "policy": ("policy_rollout",)}
