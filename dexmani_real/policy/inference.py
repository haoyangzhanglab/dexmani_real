"""模型生命周期与预测在同一个工作线程串行执行。"""

import time
from collections.abc import Callable
from concurrent.futures import Future, ThreadPoolExecutor, wait
from typing import TYPE_CHECKING, cast

if TYPE_CHECKING:
    import numpy as np
    from dexmani_policy.deployment import PolicyRuntime

    from dexmani_real.policy.scheduler import PredictionRequest

POLICY_STARTUP_TIMEOUT_S = 120.0
MODEL_SHUTDOWN_TIMEOUT_S = 5.0


class PolicyWorker:
    def __init__(self):
        self.warmed_up = False
        self.model = None
        self.executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="policy-model")
        self._future: Future | None = None
        self.inflight: PredictionRequest | None = None  # 模型仍在执行的请求，可能已由控制侧作废。
        self._on_prediction: Callable[[PredictionRequest, Future], None] | None = None
        self.close_future: Future | None = None

    def _submit(self, function):
        if self.close_future is not None or self._future is not None:
            raise RuntimeError("Policy worker already has an unreclaimed task or is closing")
        self._future = self.executor.submit(function)

    def wait_for_task(self, stage: str, service: Callable[[], bool | None], *, timeout_s=POLICY_STARTUP_TIMEOUT_S):
        """准备或段间等候唯一的在途任务。退出时保留任务，由 close 回收结果和错误。"""
        deadline = time.monotonic() + timeout_s
        message = f"{stage} timed out after {timeout_s:g}s"
        while self._future is not None and service() is not False:
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                raise TimeoutError(message)
            if not self._future.done():
                wait((self._future,), timeout=min(0.005, remaining))
                continue
            result = self._take_result()
            service()
            if time.monotonic() >= deadline:
                raise TimeoutError(message)
            return result
        return None

    def load(self, policy, *, service, **kwargs):
        def load_model():
            from dexmani_policy.deployment import load_policy

            self.model = load_policy(policy, **kwargs)
            widths = self.model.agent.normalization_dims
            for field, available in (("point_cloud", 6), ("hand_pointcloud", 3), ("object_pointcloud", 3)):
                if (required := widths.get(field, 0)) > available:
                    raise ValueError(f"{field}: model requires {required} channels, Real supplies {available}")
            return self.model.info

        self._submit(load_model)
        return self.wait_for_task("policy model load", service)

    def warmup(self, inputs, row, *, execution, service):
        def warmup_model():
            model = cast("PolicyRuntime", self.model)
            cap = execution.rtc_guidance_cap if execution.mode == "rtc" else None
            model.warmup(inputs.stack_history((row,)), rtc_delay=execution.prefetch_steps, rtc_guidance_cap=cap)
            self.warmed_up = True

        self._submit(warmup_model)
        self.wait_for_task("policy warmup", service)

    def predict(
        self,
        inputs,
        rows,
        request: "PredictionRequest",
        *,
        durations_ns: list[int],
        on_prediction: Callable[["PredictionRequest", Future], None],
    ) -> None:
        """控制线程冻结历史帧。工作线程仅使用这一次请求的重置标志和 RTC 参数。"""

        def predict_window() -> tuple["np.ndarray", int]:
            started_ns = time.monotonic_ns()
            try:
                observation = inputs.stack_history(rows)
                model = cast("PolicyRuntime", self.model)
                if request.reset_episode:
                    model.reset_episode()
                # PolicyRuntime.predict 已验证完整窗口并返回有限的 float32 物理动作。
                actions = model.predict(
                    observation,
                    rtc_prefix=request.prefix,
                    delay_steps=request.delay_steps,
                    rtc_guidance_cap=request.rtc_guidance_cap,
                )
            finally:
                finished_ns = time.monotonic_ns()
                durations_ns.append(finished_ns - started_ns)
            return actions, finished_ns

        self._submit(predict_window)
        self.inflight, self._on_prediction = request, on_prediction

    def poll_prediction(self) -> bool:
        """非阻塞回收，返回模型是否空闲。"""
        if self._future is not None and self._future.done():
            self._take_result()
        return self._future is None

    def _take_result(self):
        """仅在主线程消费一次。运行、段间等待与关闭共用同一个预测接收方。"""
        future, self._future = self._future, None
        assert future is not None
        if self.inflight is None:  # 加载或预热
            return future.result()
        request, self.inflight = self.inflight, None
        receive, self._on_prediction = self._on_prediction, None
        assert receive is not None
        receive(request, future)

    def _close_model(self):
        if self.model is not None:
            self.model.close()
            self.model = None

    def close(
        self,
        *,
        on_interrupt: Callable[[KeyboardInterrupt], None],
        on_task_error: Callable[[BaseException], None] | None = None,
    ) -> None:
        """模型线程按序完成在途任务和关闭。控制线程分别接收两者的结果。"""
        if self.close_future is None:
            self.close_future = self.executor.submit(self._close_model)
            self.executor.shutdown(wait=False)
        deadline = time.monotonic() + MODEL_SHUTDOWN_TIMEOUT_S
        while not self.close_future.done() and (remaining := deadline - time.monotonic()) > 0:
            try:
                wait((self.close_future,), timeout=remaining)
            except KeyboardInterrupt as exc:
                on_interrupt(exc)
        # 关闭可能阻塞在模型释放上。即使限时已到，仍回收已完成的预测或预热错误。
        closed = self.close_future.done()
        if self._future is not None and self._future.done():
            try:
                self._take_result()
            except BaseException as error:
                if on_task_error is None:
                    raise
                on_task_error(error)
        if not closed:
            raise TimeoutError(f"model close still pending after {MODEL_SHUTDOWN_TIMEOUT_S:g}s")
        self.close_future.result()
