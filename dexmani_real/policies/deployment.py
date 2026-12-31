from dexmani_real.actions import ACTION_SPECS, action_metadata
from dexmani_real.configs.real import XYZRGB_DIM, RealConfig
from dexmani_real.observations.spec import FIXED_OBSERVATION_SHAPES
from dexmani_real.robots.commands import COMMAND_LEASE_NS
from dexmani_real.utils import logger, positive_number, require

def check_policy_layout(info, runtime) -> None:
    action_key = info.action_key
    require(action_key in ACTION_SPECS, f"unknown action field: {action_key}")
    require(info.control_action_dim == ACTION_SPECS[action_key].dim, f"{action_key}: invalid action dimension")
    require(
        info.data_processing[action_key] == action_metadata(action_key),
        f"{action_key}: 训练与现场动作定义不一致",
    )

    shapes = info.observation_shapes
    expected = {
        "joint_state": FIXED_OBSERVATION_SHAPES["joint_state"],
        "rgb": (*runtime.camera.image_shape, 3),
        "point_cloud": (runtime.pointcloud.num_points, XYZRGB_DIM),
        "hand_pointcloud": (runtime.hand_num_points, 3),
        "object_pointcloud": FIXED_OBSERVATION_SHAPES["object_pointcloud"],
    }
    if unsupported := shapes.keys() - expected.keys():
        raise ValueError(f"unsupported modalities: {unsupported}")
    require(
        shapes.keys() & {"rgb", "point_cloud", "object_pointcloud"},
        "checkpoint requires visual observations",
    )

    for name, shape in shapes.items():
        if name == "point_cloud" and shape == (runtime.pointcloud.num_points, 3):
            # XYZ 模型在训练端只使用 XYZRGB 的前三列。
            continue
        require(shape == expected[name], f"{name}: checkpoint {shape}, Real {expected[name]}")

def prepare_deployment(info, runtime: RealConfig) -> tuple[float, int]:
    """录制保留检查点频率，策略和人工接管共用取整后的纳秒周期。"""
    check_policy_layout(info, runtime)
    execution = runtime.execution
    mode = execution.mode
    require(mode != "rtc" or info.supports_rtc, "Policy does not support RTC", NotImplementedError)

    control_hz = 1 / positive_number("control_dt_s", info.control_dt_s)
    hand_budget_ns = runtime.hand.submission_budget_ns
    period_ns = runtime.control_period_ns(control_hz)
    max_age_ns = round(execution.max_prediction_age_s * 1e9)
    require(period_ns < COMMAND_LEASE_NS, "control_dt_s must fit the arm command lease")

    # 异步预测最早在下一拍交接，还需留出手部提交时间。
    first_step_ns = hand_budget_ns + (0 if mode == "sync" else period_ns)
    require(
        max_age_ns > first_step_ns,
        f"max_prediction_age_s must cover first handoff and hand submission (> {first_step_ns / 1e9:g}s)",
    )

    if (prefetch := execution.prefetch_steps) is not None:
        # 首次交接和窗口末尾各留一拍。
        max_prefetch = min(info.n_action_steps, info.future_steps - 2)
        require(max_prefetch >= 1, f"{mode} requires at least 3 future steps")
        require(prefetch <= max_prefetch, f"{mode} prefetch_steps must be <= {max_prefetch}")
        if max_age_ns <= prefetch * period_ns + hand_budget_ns:
            logger.warning("按预取上限等待将耗尽首步提交预算，请核对 prefetch_steps。")
    return control_hz, period_ns
