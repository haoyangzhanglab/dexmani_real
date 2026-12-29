import time
from concurrent.futures import Future, ThreadPoolExecutor, wait
from dexmani_real.robots.errors import OperationCancelled
from dexmani_real.utils import SERVICE_POLL_S, reject_if, require

POLICY_STARTUP_TIMEOUT_S = 120.0
MODEL_SHUTDOWN_TIMEOUT_S = 5.0

def load_checkpoint(path, runtime):
    from dexmani_policy.deployment import load_policy

    run = runtime.run
    return load_policy(
        path,
        device=run.device,
        seed=run.seed,
        inference_steps=run.inference_steps,
        action_steps=runtime.execution.action_steps,
    )

def wait_for_task(task, service, deadline_ns):
    while True:
        # 即使任务已完成，也要优先响应停止和超时。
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
        self.close_future: Future | None = None

        self.request = None
        self.prediction_started_ns = self.prediction_finished_ns = None

    def _submit(self, work, *, request=None, service=None, stage="prediction"):
        require(self._task is None, "uncollected policy task", RuntimeError)

        def run():
            try:
                from dexmani_policy.common.runtime import torch_precision

                # 与离线评测对齐，RTC 的卷积梯度也需要确定性设置。
                with torch_precision(enabled=True, benchmark=False, deterministic=True, allow_tf32=True):
                    return work()
            finally:
                if request is not None:
                    self.prediction_finished_ns = time.monotonic_ns()

        if request is not None:
            self.prediction_started_ns = time.monotonic_ns()
        self._task = self.executor.submit(run)
        self.request = request
        self._stage = stage

        if service:
            result = self.collect(service, timeout_s=POLICY_STARTUP_TIMEOUT_S)
            require(self._task is None, f"{stage} cancelled", OperationCancelled)
            return result

    def collect(self, service=None, *, timeout_s=MODEL_SHUTDOWN_TIMEOUT_S):
        task = self._task
        if task is None or (not service and not task.done()):
            return None

        if service:
            # 中断等待时保留任务，收尾阶段仍要回收结果。
            deadline_ns = time.monotonic_ns() + round(timeout_s * 1e9)
            status = wait_for_task(task, service, deadline_ns)
            if status == "interrupted":
                return None
            reject_if(status == "timeout", f"{self._stage} timed out", TimeoutError)

        self._task = self.request = None
        self.prediction_started_ns = self.prediction_finished_ns = None
        return task.result()

    def load(self, policy, runtime, *, service):
        self.model = self._submit(
            lambda: load_checkpoint(policy, runtime),
            service=service,
            stage="policy model load",
        )
        return self.model

    def prepare_episode(self, inputs, aligned, *, service):
        def prepare():
            assert self.model is not None
            if not self.warmed_up:
                execution = inputs.spec.runtime.execution
                history = inputs.stack_history((aligned,))
                delay_steps = execution.prefetch_steps if execution.mode == "rtc" else 0
                self.model.warmup(
                    history,
                    rtc_delay=delay_steps,
                    rtc_guidance_cap=execution.rtc_guidance_cap,
                )
                self.warmed_up = True

            self.model.reset_episode()

        self._submit(prepare, service=service, stage="policy preparation")

    def predict(self, inputs, rows: tuple, request, *, reset_state: bool):
        def predict_window():
            policy = self.model
            assert policy is not None
            if reset_state:
                # 在旧推理结束后清除递推状态。reset_episode 还会重置本轮的随机序列。
                policy.model.episode_state = None

            options: dict[str, object] = {}
            if request.prefix is not None:
                options.update(
                    rtc_prefix=request.prefix,
                    delay_steps=request.handoff_slot - request.slot,
                    rtc_guidance_cap=inputs.spec.runtime.execution.rtc_guidance_cap,
                )

            # 模型可能复用输出缓冲，控制和 RTC 仍需读取当前窗口。
            return policy.predict(inputs.stack_history(rows), **options).copy()

        self._submit(predict_window, request=request)

    def close(self):
        # 在原线程排队释放模型，确保末次推理已结束。
        self.close_future = self.executor.submit(setattr, self, "model", None)
        self.executor.shutdown(wait=False)
        self.close_future.result(timeout=MODEL_SHUTDOWN_TIMEOUT_S)
