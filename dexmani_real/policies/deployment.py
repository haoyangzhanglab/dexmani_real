from dexmani_real.actions import ACTION_SPECS, action_metadata
from dexmani_real.configs.real import XYZRGB_DIM, RealConfig
from dexmani_real.observations.spec import FIXED_OBSERVATION_SHAPES, POLICY_OBSERVATIONS
from dexmani_real.robots.commands import COMMAND_LEASE_NS
from dexmani_real.utils import logger, positive_number, reject_if, require

def check_policy_layout(policy, runtime) -> None:
    info = policy.info
    key = policy.action_key
    action = ACTION_SPECS.get(key)
    if action is None or action.mode != info.action_mode:
        raise ValueError(f"invalid action mode {info.action_mode}")
    require(info.control_action_dim == action.dim, f"{key}: invalid action dimension")

    training = info.data_processing
    require(
        isinstance(training, dict) and training.get(key) == action_metadata(key),
        f"{key} 动作定义或提交条件不符",
    )

    shapes = policy.observation_shapes
    unsupported = shapes.keys() - POLICY_OBSERVATIONS
    if unsupported:
        raise ValueError(f"unsupported modalities: {unsupported}")
    fixed = FIXED_OBSERVATION_SHAPES | {"hand_pointcloud": (runtime.hand_num_points, 3)}
    for name in fixed.keys() & shapes.keys():
        require(shapes[name] == fixed[name], f"{name}: checkpoint {shapes[name]}, Real {fixed[name]}")

    if "point_cloud" in shapes:
        shape = shapes["point_cloud"]
        reject_if(len(shape) != 2 or shape[-1] not in (3, XYZRGB_DIM), "expected point cloud [N,3] or [N,6]")
        policy.check_point_count(runtime.pointcloud.num_points)

    rgb_hw = policy.calibrated_rgb_hw
    if rgb_hw is not None and rgb_hw != runtime.camera.image_shape:
        raise ValueError(f"Calibrated RGB requires camera (height, width)={rgb_hw}, got {runtime.camera.image_shape}")

def prepare_deployment(policy, runtime: RealConfig) -> tuple[RealConfig, float, int]:
    """录制保留检查点频率，策略和人工接管共用取整后的纳秒周期。"""
    require(runtime.hand.enabled, "Dexterous policy deployment requires hand.enabled=true")
    check_policy_layout(policy, runtime)

    info, execution = policy.info, runtime.execution
    mode = execution.mode
    require(mode != "rtc" or info.supports_rtc, "Policy does not support RTC", NotImplementedError)
    if execution.prefetch_steps is not None:
        # 首次交接至少占一拍，窗口末尾还要留一拍交给下一次预测。
        limit = min(info.n_action_steps, info.future_steps - 2)
        require(limit >= 1, f"{mode} requires at least 3 future steps")
        if execution.prefetch_steps > limit:
            logger.warning("%s prefetch_steps=%d 超出可用动作窗口，实际使用 %d", mode, execution.prefetch_steps, limit)
            execution = execution.updated(prefetch_steps=limit)
            runtime = runtime.updated(execution=execution)

    hz = 1 / positive_number("checkpoint control_dt_s", info.control_dt_s)
    budget_ns = runtime.hand.submission_budget_ns
    period_ns = runtime.control_period_ns(hz)
    max_age_ns = round(execution.max_prediction_age_s * 1e9)
    require(period_ns < COMMAND_LEASE_NS, "control_dt_s must fit the arm command lease")

    # 异步预测最早在下一拍交接，还需留出手部提交时间。
    first_step_ns = budget_ns + (0 if mode == "sync" else period_ns)
    require(
        max_age_ns > first_step_ns,
        f"max_prediction_age_s must cover first handoff and hand submission (> {first_step_ns / 1e9:g}s)",
    )
    if execution.prefetch_steps and max_age_ns <= execution.prefetch_steps * period_ns + budget_ns:
        logger.warning("按预取上限等待将耗尽首步提交预算，请核对 prefetch_steps。")
    return runtime, hz, period_ns
