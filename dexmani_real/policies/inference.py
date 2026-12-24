import time
from concurrent.futures import Future, ThreadPoolExecutor, wait

from dexmani_real.robots.commands import OperationCancelled
from dexmani_real.utils import SERVICE_POLL_S, require

POLICY_STARTUP_TIMEOUT_S, MODEL_SHUTDOWN_TIMEOUT_S = 120.0, 5.0


def load_checkpoint(path, runtime):
    from dexmani_policy.deployment import load_policy

    return load_policy(
        path,
        device=runtime.run.device,
        seed=runtime.run.seed,
        inference_steps=runtime.run.inference_steps,
        action_steps=runtime.execution.action_steps,
    )


def wait_for_task(task, service, deadline_ns):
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
    def __init__(self):
        self.warmed_up = False
        self.model = None
        self.executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="policy-model")
        self._task: Future | None = None
        self.prediction_started_ns: int | None = None
        self.prediction_finished_ns: int | None = None
        self.request = None
        self.close_future: Future | None = None

    @property
    def idle(self) -> bool:
        return self._task is None

    def _submit(self, work, request=None) -> None:
        require(self.idle, "previous policy task has not been collected", RuntimeError)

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
        self._submit(work)
        self.collect(service, stage=stage, timeout_s=POLICY_STARTUP_TIMEOUT_S)
        require(self.idle, f"{stage} cancelled", OperationCancelled)

    def collect(self, service=None, *, stage="policy preparation", timeout_s=MODEL_SHUTDOWN_TIMEOUT_S):
        task = self._task
        if task is None or (service is None and not task.done()):
            return None
        if service:
            status = wait_for_task(task, service, time.monotonic_ns() + round(timeout_s * 1e9))
            if status == "interrupted":
                return None
            if status == "timeout":
                raise TimeoutError("prediction timed out" if self.request else f"{stage} timed out")
        self._task = self.request = self.prediction_started_ns = self.prediction_finished_ns = None
        return task.result()

    def load(self, policy, runtime, *, service):
        def load_model():
            self.model = load_checkpoint(policy, runtime)

        self._prepare(load_model, service, "policy model load")
        assert self.model is not None
        return self.model

    def prepare_episode(self, inputs, row, *, service):
        def prepare():
            model = self.model
            assert model is not None
            if not self.warmed_up:
                execution = inputs.runtime.execution
                history = inputs.stack_history((row,))
                delay = execution.prefetch_steps if execution.mode == "rtc" else 0
                model.warmup(history, rtc_delay=delay, rtc_guidance_cap=execution.rtc_guidance_cap)
                self.warmed_up = True
            model.reset_episode()

        self._prepare(prepare, service, "policy preparation")

    def predict(self, inputs, rows: tuple, request) -> None:
        def predict_window():
            observation = inputs.stack_history(rows)
            model = self.model
            assert model is not None
            cap = inputs.runtime.execution.rtc_guidance_cap if request.prefix is not None else 0.0
            actions = model.predict(
                observation, rtc_prefix=request.prefix, delay_steps=request.delay_steps, rtc_guidance_cap=cap
            )
            # 模型可在下一次推理时复用输出。预取期间旧窗口仍用于控制与 RTC 前缀。
            return actions.copy()

        self._submit(predict_window, request)

    def close(self):
        # 同一线程在最后一次推理结束后释放模型，设备关闭流程不等待无限期任务。
        self.close_future = self.executor.submit(setattr, self, "model", None)
        self.executor.shutdown(wait=False)
        self.close_future.result(timeout=MODEL_SHUTDOWN_TIMEOUT_S)
