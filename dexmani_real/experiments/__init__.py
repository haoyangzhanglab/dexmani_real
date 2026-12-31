from pathlib import Path
from dexmani_real.configs.real import RealConfig, validate_task_name
from dexmani_real.utils import require

# 各采集来源允许的录制模式，首项为默认值。
RECORD_MODES = {
    "teleop": ("rgbd", "state", "none"),
    "policy_rollout": ("none", "state", "rgbd"),
    "dagger_intervention": ("rgbd", "state"),
}

def prepare_experiment(runtime: RealConfig, options: dict) -> RealConfig:
    """预览和运行共用，不依赖设备、模型或录制模块。"""
    require(runtime.hand.enabled, "示教、部署和 DAgger 均要求 hand.enabled=true")

    demo = options["source"] == "teleop"
    if options["record"] == "none":
        require(not options["no_tactile"], "--no-tactile requires --record state or rgbd")
    else:
        require(runtime.run.max_duration_s != "none", "recording requires a finite run.max_duration_s")

    if demo:
        validate_task_name(options["task_name"])
        runtime.control_period_ns(runtime.teleop.control_hz)

    root = runtime.run.output_root or ("episodes" if demo else "rollouts")
    return runtime.updated(run=runtime.run.updated(output_root=str(Path(root).expanduser().resolve())))
