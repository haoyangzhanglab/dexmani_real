"""模型生命周期与预测在同一个工作线程串行执行。"""

import logging
import sys
import time
from collections.abc import Callable
from concurrent.futures import Future, ThreadPoolExecutor, wait
from typing import TYPE_CHECKING, cast

if TYPE_CHECKING:
    import numpy as np
    from dexmani_policy.deployment import PolicyRuntime

POLICY_STARTUP_TIMEOUT_S = 120.0
MODEL_SHUTDOWN_TIMEOUT_S = 5.0
logger = logging.getLogger(__name__)


class PolicyWorker:
    def __init__(self):
        self.warmed_up = False
        self.model = None
        self.executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="policy-model")
        self.future: Future | None = None
        self.close_future: Future | None = None

    def _submit(self, function):
        if self.close_future is not None or self.future is not None:
            raise RuntimeError("Policy worker already has an unreclaimed task or is closing")
        self.future = self.executor.submit(function)

    def _wait(self, stage: str, service: Callable[[], None]):
        """启动阶段等待模型任务，同时处理设备和操作员事件。"""
        deadline = time.monotonic() + POLICY_STARTUP_TIMEOUT_S
        while True:
            service()
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                break
            future = self.poll()
            if future is not None:
                result = future.result()
                service()
                if time.monotonic() < deadline:
                    return result
                break
            time.sleep(min(0.005, remaining))
        raise TimeoutError(f"{stage} timed out after {POLICY_STARTUP_TIMEOUT_S:g}s")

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
        return self._wait("policy model load", service)

    def warmup(self, inputs, row, *, execution, service):
        def warmup_model():
            model = cast("PolicyRuntime", self.model)
            observation = inputs.build((row,))
            if execution.mode == "rtc":
                model.warmup(observation, rtc_delay=execution.prefetch_steps, rtc_guidance_cap=execution.rtc_guidance_cap)
            else:
                model.warmup(observation)
            self.warmed_up = True

        self._submit(warmup_model)
        self._wait("policy warmup", service)

    def predict(self, inputs, rows, request, *, execution, reset_episode: bool, durations_ns: list[int]) -> None:
        prefix, delay = request.prefix, request.delay_steps

        def predict_window() -> tuple["np.ndarray", int]:
            started_ns = time.monotonic_ns()
            try:
                observation = inputs.build(rows)
                model = cast("PolicyRuntime", self.model)
                if reset_episode:
                    model.reset_episode()
                # PolicyRuntime.predict 已验证完整窗口并返回有限的 float32 物理动作。
                if prefix is None:
                    actions = model.predict(observation)
                else:
                    actions = model.predict(observation, rtc_prefix=prefix, delay_steps=delay,
                                            rtc_guidance_cap=execution.rtc_guidance_cap)
            finally:
                finished_ns = time.monotonic_ns()
                durations_ns.append(finished_ns - started_ns)
            return actions, finished_ns

        self._submit(predict_window)

    def poll(self) -> Future | None:
        if self.future is None or not self.future.done():
            return None
        future = self.future
        self.future = None
        return future

    def _close_model(self, retired: Future | None):
        try:
            if retired is not None:
                retired.result()
        finally:
            task_error = sys.exc_info()[1]
            self.future = None
            try:
                if self.model is not None:
                    self.model.close()
                    self.model = None
            except BaseException as close_error:
                # 中断优先；其他收尾错误不能覆盖在途预测的首个失败。
                if task_error is None or (
                    isinstance(task_error, Exception) and not isinstance(close_error, Exception)
                ):
                    raise
                logger.exception("policy model close also failed")

    def close(self, *, on_interrupt: Callable[[KeyboardInterrupt], None]) -> Future | None:
        """在模型线程排空任务并关闭。仅当等待超时时返回仍需追踪的任务。"""
        if self.close_future is None:
            self.close_future = self.executor.submit(self._close_model, self.future)
            self.executor.shutdown(wait=False)
        deadline = time.monotonic() + MODEL_SHUTDOWN_TIMEOUT_S
        while not self.close_future.done():
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                return self.close_future
            try:
                wait((self.close_future,), timeout=remaining)
            except KeyboardInterrupt as exc:
                on_interrupt(exc)
        self.close_future.result()
        return None
