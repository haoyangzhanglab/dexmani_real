import time
from concurrent.futures import Future, ThreadPoolExecutor, wait
from dexmani_real.robots.commands import OperationCancelled
from dexmani_real.utils import SERVICE_POLL_S, require

POLICY_STARTUP_TIMEOUT_S, MODEL_SHUTDOWN_TIMEOUT_S = 120.0, 5.0

def load_checkpoint(path, runtime):
    from dexmani_policy.deployment import load_policy
    run = runtime.run
    return load_policy(path, device=run.device, seed=run.seed, inference_steps=run.inference_steps,
                       action_steps=runtime.execution.action_steps)

def wait_for_task(task, service, deadline_ns):  # 观察到完成后仍服务一次设备，先处理停止和超时，结果由任务所有者回收。
    while True:
        done = task.done()
        if service is not None and service() is False:
            return "interrupted"
        remaining_ns = deadline_ns - time.monotonic_ns()
        if remaining_ns <= 0:
            return "timeout"
        if done:
            return "done"
        wait((task, ), timeout=min(SERVICE_POLL_S, remaining_ns / 1e9))

class PolicyInference:
    def __init__(self):
        self.warmed_up, self.model = False, None
        self.executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="policy-model")
        self._task: Future | None = None
        self.close_future: Future | None = None
        self.request = self.prediction_started_ns = self.prediction_finished_ns = None

    def _submit(self, work, *, request=None, service=None, stage="prediction"):
        require(self._task is None, "uncollected policy task", RuntimeError)

        def run():
            try:
                from dexmani_policy.common.runtime import torch_precision
                # 与 Policy 评测一致。RTC 的卷积梯度也需要确定性设置。
                with torch_precision(enabled=True, benchmark=False, deterministic=True, allow_tf32=True):
                    return work()
            finally:
                if request is not None:
                    self.prediction_finished_ns = time.monotonic_ns()

        if request is not None:
            self.prediction_started_ns = time.monotonic_ns()
        self._task, self.request = self.executor.submit(run), request
        self._stage = stage
        if service:
            self.collect(service, timeout_s=POLICY_STARTUP_TIMEOUT_S)
            require(self._task is None, f"{stage} cancelled", OperationCancelled)

    def collect(self, service=None, *, timeout_s=MODEL_SHUTDOWN_TIMEOUT_S):
        task = self._task
        if task is None or (not service and not task.done()):
            return None
        if service:
            status = wait_for_task(task, service, time.monotonic_ns() + round(timeout_s * 1e9))
            if status == "interrupted":
                return None
            if status == "timeout":
                raise TimeoutError(f"{self._stage} timed out")
        self._task = self.request = self.prediction_started_ns = self.prediction_finished_ns = None
        return task.result()

    def load(self, policy, runtime, *, service):
        def load_model():
            self.model = load_checkpoint(policy, runtime)

        self._submit(load_model, service=service, stage="policy model load")
        assert self.model is not None
        return self.model

    def prepare_episode(self, inputs, row, *, service):
        def prepare():
            assert self.model is not None
            if not self.warmed_up:
                cfg, history = inputs.runtime.execution, inputs.stack_history((row, ))
                delay = cfg.prefetch_steps if cfg.mode == "rtc" else 0
                self.model.warmup(history, rtc_delay=delay, rtc_guidance_cap=cfg.rtc_guidance_cap)
                self.warmed_up = True
            self.model.reset_episode()

        self._submit(prepare, service=service, stage="policy preparation")

    def predict(self, inputs, rows: tuple, request):
        def predict_window():
            assert self.model is not None
            options = {}
            if request.prefix is not None:
                options = {
                    "rtc_prefix": request.prefix, "delay_steps": request.delay_steps,
                    "rtc_guidance_cap": inputs.runtime.execution.rtc_guidance_cap
                }
            return self.model.predict(inputs.stack_history(rows), **options).copy()  # 复制供控制与 RTC 使用，防模型复用缓冲。

        self._submit(predict_window, request=request)

    def close(self):
        self.close_future = self.executor.submit(setattr, self, "model", None)  # 末次推理后由原线程释放，主进程有界等待。
        self.executor.shutdown(wait=False)
        self.close_future.result(timeout=MODEL_SHUTDOWN_TIMEOUT_S)
