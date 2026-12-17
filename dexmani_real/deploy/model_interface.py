"""加载、预热和整段推理共用一个模型线程。控制线程负责接收和取舍预测。"""

from __future__ import annotations

import time
from collections.abc import Callable
from concurrent.futures import Future, ThreadPoolExecutor, wait
from typing import TYPE_CHECKING

from dexmani_real.devices.commands import OperationCancelled

if TYPE_CHECKING:
    import numpy as np
    from dexmani_policy.deployment import PolicyRuntime

    from dexmani_real.deploy.scheduler import PredictionRequest

POLICY_STARTUP_TIMEOUT_S = 120.0
MODEL_SHUTDOWN_TIMEOUT_S = 5.0


class PolicyWorker:
    """模型线程串行执行，控制线程独占任务的提交和回收。取消控制不会撤销在途计算。"""

    def __init__(self):
        self.warmed_up = False
        self.model: PolicyRuntime | None = None
        self.executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="policy-model")
        self._task: Future | None = None
        self.request: PredictionRequest | None = None  # 仅预测任务携带调度请求。
        self.close_future: Future | None = None

    @property
    def idle(self) -> bool:
        return self._task is None

    def _submit(self, work, request: PredictionRequest | None = None) -> None:
        if not self.idle:
            raise RuntimeError("previous policy task has not been collected")
        self._task = self.executor.submit(work)
        self.request = request

    def _prepare(self, work, service, stage):
        """加载和预热必须等到完成。取消时保留任务供段间或关闭时回收。"""
        self._submit(work)
        result = self.collect(service, stage=stage, timeout_s=POLICY_STARTUP_TIMEOUT_S)
        if not self.idle:
            raise OperationCancelled(f"{stage} cancelled")
        return result

    def collect(self, service=None, *, stage="policy preparation", timeout_s=MODEL_SHUTDOWN_TIMEOUT_S):
        """默认不阻塞。准备和段间等待时持续服务设备，取消后留给关闭流程收回。"""
        task = self._task
        if task is None or (service is None and not task.done()):
            return None
        if service is not None:
            deadline = time.monotonic() + timeout_s
            while True:
                # 完成后再服务一次，避免越过计算期间收到的停止信号。
                finished = task.done()
                if service() is False:
                    return None
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    if self.request is not None:
                        stage = "episode prediction"
                    raise TimeoutError(f"{stage} timed out after {timeout_s:g}s")
                if finished:
                    break
                wait((task,), timeout=min(0.005, remaining))
        self._task = self.request = None
        return task.result()

    def load(self, policy, *, service, **kwargs):
        def load_model():
            from dexmani_policy.deployment import load_policy

            self.model = load_policy(policy, **kwargs)
            widths = self.model.agent.normalization_dims
            for field, available in (("point_cloud", 6), ("hand_pointcloud", 3), ("object_pointcloud", 3)):
                if (required := widths.get(field, 0)) > available:
                    raise ValueError(f"{field}: model requires {required} channels, Real supplies {available}")
            return self.model.info

        return self._prepare(load_model, service, "policy model load")

    def prepare_episode(self, inputs, row, *, service):
        """模型只预热一次。每轮从固定种子开始，轮内暂停和交还沿用随机序列。"""

        def prepare():
            model = self.model
            assert model is not None
            if not self.warmed_up:
                execution = inputs.runtime.execution
                model.warmup(
                    inputs.stack_history((row,)),
                    rtc_delay=execution.prefetch_steps if execution.mode == "rtc" else 0,
                    rtc_guidance_cap=execution.rtc_guidance_cap,
                )
                self.warmed_up = True
            model.reset_episode()

        self._prepare(prepare, service, "policy preparation")

    def predict(self, inputs, history, request: PredictionRequest) -> None:
        """提交前冻结本窗的快照引用。组帧与推理都在模型线程完成。"""
        rows = tuple(history)

        def predict_window() -> tuple[np.ndarray, int, int]:
            started_ns = time.monotonic_ns()
            observation = inputs.stack_history(rows)
            model = self.model
            assert model is not None
            if request.prefix is None:
                actions = model.predict(observation)
            else:
                actions = model.predict(
                    observation,
                    rtc_prefix=request.prefix,
                    delay_steps=request.delay_steps,
                    rtc_guidance_cap=inputs.runtime.execution.rtc_guidance_cap,
                )
            finished_ns = time.monotonic_ns()
            return actions, finished_ns, finished_ns - started_ns

        self._submit(predict_window, request)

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
