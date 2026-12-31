from dataclasses import dataclass
import numpy as np
from dexmani_real.actions import ACTION_SPECS, action_metadata
from dexmani_real.configs.real import XYZRGB_DIM, RealConfig
from dexmani_real.datasets.raw.schema import validate_task_label
from dexmani_real.observations.spec import FIXED_OBSERVATION_SHAPES, POLICY_OBSERVATIONS
from dexmani_real.robots.commands import COMMAND_LEASE_NS
from dexmani_real.utils import logger, positive_number, require

def observation_shapes(runtime) -> dict[str, tuple[int, ...]]:
    return {
        **{key: shape for key, shape in FIXED_OBSERVATION_SHAPES.items() if key in POLICY_OBSERVATIONS},
        "rgb": (*runtime.camera.image_shape, 3),
        "point_cloud": (runtime.pointcloud.num_points, XYZRGB_DIM),
        "hand_pointcloud": (runtime.hand_num_points, 3),
    }

@dataclass(frozen=True)
class FunctionInfo:
    task_name: str
    policy_name: str
    control_dt_s: float
    observation_shapes: dict[str, tuple[int, ...]]
    n_obs_steps: int
    action_key: str
    control_action_dim: int
    future_steps: int
    n_action_steps: int
    supports_rtc = False
    data_processing: None = None  # 函数使用本次会话的观测处理，无训练元数据。

class FunctionPolicy:
    """函数只负责预测。会话统一管理控制时钟和动作窗口。"""

    def __init__(
        self, predict, runtime: RealConfig,
        *,
        task_name, control_hz,
        observations, action_key,
        n_obs_steps, future_steps,
        reset,
    ):
        validate_task_label(task_name)
        require(runtime.execution.mode == "sync", "函数策略只支持 execution.mode=sync")
        require(reset is None or callable(reset), "reset must be callable")

        require(type(n_obs_steps) is int and n_obs_steps > 0, "invalid n_obs_steps")
        require(type(future_steps) is int and future_steps > 0, "invalid future_steps")
        action_steps = runtime.execution.action_steps or future_steps
        require(action_steps <= future_steps, "execution.action_steps exceeds future_steps")

        shapes = observation_shapes(runtime)
        selected = set(observations or ())
        require(selected and len(selected) == len(observations), "expected distinct observation fields")
        if unsupported := selected - shapes.keys():
            raise ValueError(f"unsupported modalities: {unsupported}")

        require(action_key in ACTION_SPECS, f"unknown action field: {action_key}")
        self.info = FunctionInfo(
            task_name=task_name,
            policy_name=getattr(predict, "__qualname__", type(predict).__qualname__),
            control_dt_s=1 / positive_number("control_hz", control_hz),
            observation_shapes={key: shapes[key] for key in observations},
            n_obs_steps=n_obs_steps,
            action_key=action_key,
            control_action_dim=ACTION_SPECS[action_key].dim,
            future_steps=future_steps,
            n_action_steps=action_steps,
        )
        self._predict, self._reset = predict, reset

    def predict(self, history) -> np.ndarray:
        result = np.asarray(self._predict(history))
        if self.info.future_steps == 1 and result.ndim == 1:
            result = result[None]
        shape = (self.info.future_steps, self.info.control_action_dim)
        require(
            result.shape == shape and result.dtype.kind in "fiu",
            f"expected real actions {shape}, got {result.shape}",
        )
        actions = result.astype(np.float64, copy=False)
        require(np.isfinite(actions).all(), "nonfinite policy action")
        return actions

    def warmup(self, history):
        return (self.predict(history),)

    def reset_state(self) -> None:
        if self._reset is not None:
            self._reset()

    reset_episode = reset_state

def check_policy_layout(info, runtime) -> None:
    action_key = info.action_key
    require(action_key in ACTION_SPECS, f"unknown action field: {action_key}")
    require(info.control_action_dim == ACTION_SPECS[action_key].dim, f"{action_key}: invalid action dimension")
    require(
        info.data_processing[action_key] == action_metadata(action_key),
        f"{action_key}: 训练与现场动作定义不一致",
    )

    shapes = info.observation_shapes
    expected = observation_shapes(runtime)
    unsupported = shapes.keys() - expected.keys()
    if unsupported:
        raise ValueError(f"unsupported modalities: {unsupported}")

    for name, shape in shapes.items():
        if name == "point_cloud" and shape == (runtime.pointcloud.num_points, 3):
            # XYZ 模型在训练端只使用 XYZRGB 的前三列。
            continue
        require(shape == expected[name], f"{name}: checkpoint {shape}, Real {expected[name]}")

def prepare_deployment(policy, runtime: RealConfig) -> tuple[RealConfig, float, int]:
    """录制保留检查点频率，策略和人工接管共用取整后的纳秒周期。"""
    require(runtime.hand.enabled, "Dexterous policy deployment requires hand.enabled=true")
    info, execution = policy.info, runtime.execution
    if not isinstance(policy, FunctionPolicy):
        check_policy_layout(info, runtime)

    mode = execution.mode
    require(mode != "rtc" or info.supports_rtc, "Policy does not support RTC", NotImplementedError)
    if execution.prefetch_steps is not None:
        # 首次交接至少占一拍，窗口末尾还要留一拍交给下一次预测。
        max_prefetch = min(info.n_action_steps, info.future_steps - 2)
        require(max_prefetch >= 1, f"{mode} requires at least 3 future steps")
        if execution.prefetch_steps > max_prefetch:
            logger.warning(
                "%s prefetch_steps=%d 超出可用动作窗口，实际使用 %d",
                mode, execution.prefetch_steps, max_prefetch,
            )
            execution = execution.updated(prefetch_steps=max_prefetch)
            runtime = runtime.updated(execution=execution)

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

    if execution.prefetch_steps and max_age_ns <= execution.prefetch_steps * period_ns + hand_budget_ns:
        logger.warning("按预取上限等待将耗尽首步提交预算，请核对 prefetch_steps。")
    return runtime, control_hz, period_ns
