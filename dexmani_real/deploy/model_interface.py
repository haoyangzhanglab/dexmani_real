"""加载、预热和整段推理共用一个模型线程。控制线程负责接收和取舍预测。"""

import time
from collections.abc import Callable
from concurrent.futures import Future, ThreadPoolExecutor, wait
from typing import TYPE_CHECKING, cast

if TYPE_CHECKING:
    import numpy as np
    from dexmani_policy.deployment import PolicyRuntime

    from dexmani_real.deploy.scheduler import PredictionRequest

POLICY_STARTUP_TIMEOUT_S = 120.0
MODEL_SHUTDOWN_TIMEOUT_S = 5.0


def wait_for_model(future: Future, stage: str, service: Callable[[], bool | None], timeout_s: float) -> bool:
    """等待期间继续服务设备。退出时将未接收的任务留给会话收尾。"""
    deadline = time.monotonic() + timeout_s
    while True:
        # 完成之后再服务一次，避免模型加载期间收到的停止信号被下一阶段越过。
        finished = future.done()
        if service() is False:
            return False
        remaining = deadline - time.monotonic()
        if remaining <= 0:
            raise TimeoutError(f"{stage} timed out after {timeout_s:g}s")
        if finished:
            return True
        wait((future,), timeout=min(0.005, remaining))


class PolicyWorker:
    def __init__(self):
        self.warmed_up = False
        self.model = None
        self.executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="policy-model")
        self._preparing: Future | None = None
        self.close_future: Future | None = None

    def finish_preparation(self, service=None, *, stage="policy preparation", timeout_s=POLICY_STARTUP_TIMEOUT_S):
        """取消可能早于加载或试次准备结束。段间等待任务，关闭后只收取已完成的结果。"""
        future = self._preparing
        if future is None:
            return None
        ready = future.done() if service is None else wait_for_model(future, stage, service, timeout_s)
        if not ready:
            return None
        self._preparing = None
        return future.result()

    def load(self, policy, *, service, **kwargs):
        def load_model():
            from dexmani_policy.deployment import load_policy

            self.model = load_policy(policy, **kwargs)
            widths = self.model.agent.normalization_dims
            for field, available in (("point_cloud", 6), ("hand_pointcloud", 3), ("object_pointcloud", 3)):
                if (required := widths.get(field, 0)) > available:
                    raise ValueError(f"{field}: model requires {required} channels, Real supplies {available}")
            return self.model.info

        self._preparing = self.executor.submit(load_model)
        return self.finish_preparation(service, stage="policy model load")

    def prepare_episode(self, inputs, row, *, execution, service):
        """模型只预热一次。每轮从固定种子开始，轮内暂停和交还沿用随机序列。"""

        def prepare():
            model = cast("PolicyRuntime", self.model)
            if not self.warmed_up:
                model.warmup(
                    inputs.stack_history((row,)),
                    rtc_delay=execution.prefetch_steps if execution.mode == "rtc" else 0,
                    rtc_guidance_cap=execution.rtc_guidance_cap,
                )
                self.warmed_up = True
            model.reset_episode()

        self._preparing = self.executor.submit(prepare)
        self.finish_preparation(service)

    def predict(self, inputs, rows, request: "PredictionRequest") -> Future:
        """每次只接收冻结的历史窗口。模型返回物理动作、完成时刻与推理耗时。"""

        def predict_window() -> tuple["np.ndarray", int, int]:
            started_ns = time.monotonic_ns()
            observation = inputs.stack_history(rows)
            model = cast("PolicyRuntime", self.model)
            actions = model.predict(
                observation,
                rtc_prefix=request.prefix,
                delay_steps=request.delay_steps,
                rtc_guidance_cap=request.rtc_guidance_cap,
            )
            finished_ns = time.monotonic_ns()
            return actions, finished_ns, finished_ns - started_ns

        return self.executor.submit(predict_window)

    def _close_model(self):
        if self.model is not None:
            self.model.close()
            self.model = None

    def close(self, *, on_interrupt: Callable[[KeyboardInterrupt], None]) -> None:
        """与推理串行关闭。控制线程可在关闭后收回最后一段结果。"""
        self.close_future = self.executor.submit(self._close_model)
        self.executor.shutdown(wait=False)
        deadline = time.monotonic() + MODEL_SHUTDOWN_TIMEOUT_S
        while not self.close_future.done() and (remaining := deadline - time.monotonic()) > 0:
            try:
                wait((self.close_future,), timeout=remaining)
            except KeyboardInterrupt as exc:
                on_interrupt(exc)
        if not self.close_future.done():
            raise TimeoutError(f"model close still pending after {MODEL_SHUTDOWN_TIMEOUT_S:g}s")
        self.close_future.result()
