"""加载、预热和整段推理共用一个模型线程。控制线程负责接收和取舍预测。"""

from __future__ import annotations

import time
from collections.abc import Callable
from concurrent.futures import Future, ThreadPoolExecutor, wait
from typing import TYPE_CHECKING, Literal

from dexmani_real.robots.commands import OperationCancelled
from dexmani_real.utils.timing import SERVICE_POLL_S

if TYPE_CHECKING:
    import numpy as np
    from dexmani_policy.deployment import PolicyRuntime

    from dexmani_real.policies.action_chunking import PredictionRequest

POLICY_STARTUP_TIMEOUT_S = 120.0
MODEL_SHUTDOWN_TIMEOUT_S = 5.0


def wait_for_task(
    task: Future, service: Callable[[], bool | None] | None, deadline_ns: int
) -> Literal["done", "interrupted", "timeout"]:
    """观察到完成后仍服务一次设备，先处理停止和超时，结果由任务所有者回收。"""
    while True:
        done = task.done()
        if service is not None and service() is False:
            return "interrupted"
        remaining_ns = deadline_ns - time.monotonic_ns()
        if remaining_ns <= 0:
            return "timeout"
        if done:
            return "done"
        wait((task,), timeout=min(SERVICE_POLL_S, remaining_ns / 1e9))


class PolicyInference:
    """模型线程串行执行，控制线程独占任务的提交和回收。取消控制不会撤销在途计算。"""

    def __init__(self):
        self.warmed_up = False
        self.model: PolicyRuntime | None = None
        self.executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="policy-model")
        self._task: Future | None = None
        self.prediction_started_ns: int | None = None
        self.prediction_finished_ns: int | None = None
        self.request: PredictionRequest | None = None  # 仅预测任务携带调度请求。
        self.close_future: Future | None = None

    @property
    def idle(self) -> bool:
        return self._task is None

    def _submit(self, work, request: PredictionRequest | None = None) -> None:
        if not self.idle:
            raise RuntimeError("previous policy task has not been collected")

        def run():
            try:
                from dexmani_policy.common.runtime import torch_precision

                # 与 Policy 评测一致。RTC 会反传到动作，单独重置采样种子不能保证卷积梯度可复现。
                with torch_precision(enabled=True, benchmark=False, deterministic=True, allow_tf32=True):
                    return work()
            finally:
                # 回收可能晚于计算结束。将时间写在任务内，不能把主线程调度延迟计入推理。
                if request is not None:
                    self.prediction_finished_ns = time.monotonic_ns()

        self.prediction_started_ns = time.monotonic_ns() if request is not None else None
        self._task = self.executor.submit(run)
        self.request = request

    def _prepare(self, work, service, stage) -> None:
        """加载和预热必须等到完成。取消时保留任务供段间或关闭时回收。"""
        self._submit(work)
        self.collect(service, stage=stage, timeout_s=POLICY_STARTUP_TIMEOUT_S)
        if not self.idle:
            raise OperationCancelled(f"{stage} cancelled")

    def collect(self, service=None, *, stage="policy preparation", timeout_s=MODEL_SHUTDOWN_TIMEOUT_S):
        """默认不阻塞。准备和段间等待时持续服务设备，取消后留给关闭流程收回。"""
        task = self._task
        if task is None or (service is None and not task.done()):
            return None
        if service is not None:
            deadline_ns = time.monotonic_ns() + round(timeout_s * 1e9)
            status = wait_for_task(task, service, deadline_ns)
            if status == "interrupted":
                return None
            if status == "timeout":
                if self.request is not None:
                    stage = "episode prediction"
                raise TimeoutError(f"{stage} timed out after {timeout_s:g}s")
        self._task = self.request = self.prediction_started_ns = self.prediction_finished_ns = None
        return task.result()

    def load(self, policy, *, service, **kwargs) -> PolicyRuntime:
        def load_model():
            from dexmani_policy.deployment import load_policy

            self.model = load_policy(policy, **kwargs)

        self._prepare(load_model, service, "policy model load")
        assert self.model is not None
        return self.model

    def prepare_episode(self, inputs, row, *, service):
        """模型只预热一次。每轮从固定种子开始，轮内暂停和交还沿用随机序列。"""

        def prepare():
            model = self.model
            assert model is not None
            if not self.warmed_up:
                execution = inputs.runtime.execution
                history = inputs.stack_history((row,))
                # reduce-overhead 首次编译，第二次才捕获 CUDA 图。普通和 RTC 两条路径都在准入前完成。
                for _ in range(2 if model.info.compile_mode == "reduce-overhead" else 1):
                    model.warmup(
                        history,
                        rtc_delay=execution.prefetch_steps if execution.mode == "rtc" else 0,
                        rtc_guidance_cap=execution.rtc_guidance_cap,
                    )
                self.warmed_up = True
            model.reset_episode()

        self._prepare(prepare, service, "policy preparation")

    def predict(self, inputs, rows: tuple, request: PredictionRequest) -> None:
        """提交前冻结本窗的快照引用。组帧与推理都在模型线程完成。"""

        def predict_window() -> np.ndarray:
            observation = inputs.stack_history(rows)
            model = self.model
            assert model is not None
            actions = model.predict(
                observation,
                rtc_prefix=request.prefix,
                delay_steps=request.delay_steps,
                rtc_guidance_cap=inputs.runtime.execution.rtc_guidance_cap if request.prefix is not None else 0.0,
            )
            # 模型可在下一次推理时复用输出。预取期间旧窗口仍用于控制与 RTC 前缀。
            return actions.copy()

        self._submit(predict_window, request)

    def _release_model(self):
        # PolicyRuntime 没有独立的关闭协议。在同一线程等在途任务完成后释放最后的引用。
        self.model = None

    def close(self, *, on_interrupt: Callable[[KeyboardInterrupt], None]) -> None:
        """与推理串行关闭。控制线程可在关闭后收回最后一段结果。"""
        self.close_future = self.executor.submit(self._release_model)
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
