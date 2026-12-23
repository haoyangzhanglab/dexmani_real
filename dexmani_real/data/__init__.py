"""离线检查、标注和按连续段导出 Zarr 训练集。"""

SUPERVISION_SOURCES = {
    "human": {"teleop": b"teleop", "dagger_intervention": b"expert"},
    "policy": {"policy_rollout": b"policy"},
}
