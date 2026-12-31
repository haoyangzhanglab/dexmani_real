"""xArm7 与 XHand 的遥操作、数据处理和策略部署。"""

import signal
import threading
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Literal
import numpy as np
from dexmani_real.configs.real import RealConfig, load_config

__all__ = ["load_config", "run_session"]

PolicyFn = Callable[[dict[str, np.ndarray]], np.ndarray]

def run_session(
    cfg: RealConfig,
    *,
    policy: str | Path | PolicyFn | None = None,
    task_name: str | None = None,
    dagger: bool = False,
    record: Literal["rgbd", "state", "none"] | None = None,
    no_tactile: bool = False,
    task_dir: str | Path | None = None,
    output: str | Path | None = None,
    check: bool = False,

    control_hz: float | None = None,
    observations: Sequence[str] = ("joint_state",),
    action_key: Literal["action", "action_ee"] = "action",
    n_obs_steps: int = 1,
    future_steps: int = 1,
    reset: Callable[[], None] | None = None,

    termination_requested: Callable[[], bool] | None = None,
) -> int:
    """启动交互式真机会话。只有 check=True 才是离线策略预检，返回 0 表示成功。

    不传策略时使用 VR。函数策略须声明任务名和控制频率，按时间从早到晚接收
    [n_obs_steps, ...] 历史，返回 [future_steps, D] 绝对目标。单步可返回 [D]。

    主线程默认将 SIGTERM 转为协作式退出。工作线程或宿主已管理 SIGTERM 时，
    须传入非阻塞的 termination_requested 回调（如 stop_event.is_set）。
    """
    # 设备子进程也会导入包入口，启动会话时再加载录制与推理依赖。
    from dexmani_real.experiments.session import ExperimentSession
    from dexmani_real.policies.deployment import FunctionPolicy
    from dexmani_real.utils.processes import handle_sigterm

    if policy is None and (dagger or check):
        raise ValueError("DAgger 和离线预检需要策略")

    session_policy: str | Path | FunctionPolicy | None
    if callable(policy):
        session_policy = FunctionPolicy(
            policy, cfg,
            task_name=task_name,
            control_hz=control_hz,
            observations=observations,
            action_key=action_key,
            n_obs_steps=n_obs_steps,
            future_steps=future_steps,
            reset=reset,
        )
    else:
        if (
            control_hz is not None
            or tuple(observations) != ("joint_state",)
            or action_key != "action"
            or n_obs_steps != 1
            or future_steps != 1
            or reset is not None
        ):
            raise ValueError("控制频率、观测和动作布局及 reset 参数仅适用于函数策略")

        if policy is not None and (not isinstance(policy, (str, Path)) or task_name is not None):
            raise ValueError("请提供检查点路径，任务名由检查点指定")
        session_policy = policy

    if policy is None:
        source = "teleop"
    else:
        source = "dagger_intervention" if dagger else "policy_rollout"

    session = ExperimentSession(
        cfg,
        source=source,
        record=record,
        no_tactile=no_tactile,
        policy=session_policy,
        task_name=task_name,
        task_dir=task_dir,
        output=output,
    )
    if check:
        return session.check()

    if (
        threading.current_thread() is threading.main_thread()
        and signal.getsignal(signal.SIGTERM) == signal.SIG_DFL
    ):
        with handle_sigterm(termination_requested) as requested:
            return session.run(requested)

    if termination_requested is None:
        raise ValueError("工作线程或宿主已管理 SIGTERM 时，请传入 termination_requested 回调")
    return session.run(termination_requested)
