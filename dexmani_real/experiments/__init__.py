# 各采集来源允许的录制模式，首项为 CLI 和 Python 会话的默认值。
RECORD_MODES = {
    "teleop": ("rgbd", "state", "none"),
    "policy_rollout": ("none", "state", "rgbd"),
    "dagger_intervention": ("rgbd", "state"),
}
