import time
from concurrent.futures import Future, ThreadPoolExecutor, wait
import numpy as np
from dexmani_real.configs.real import XYZRGB_DIM
from dexmani_real.datasets.training import CANONICAL_FORMAT
from dexmani_real.geometry.pose import EEF_POSE_DIM, rot6d_to_quat_wxyz
from dexmani_real.observations.spec import POINT_CLOUD_FIELDS
from dexmani_real.policies.deployment import FunctionPolicy
from dexmani_real.robots.errors import OperationCancelled
from dexmani_real.utils import SERVICE_POLL_S, reject_if, require

POLICY_STARTUP_TIMEOUT_S = 120.0
MODEL_SHUTDOWN_TIMEOUT_S = 5.0

def load_session_policy(policy, runtime):
    if isinstance(policy, FunctionPolicy):
        return policy

    # 只有加载检查点时才需要训练端环境。
    from dexmani_policy.deployment import load_policy

    run = runtime.run
    model = load_policy(
        policy,
        device=run.device,
        seed=run.seed,
        inference_steps=run.inference_steps,
        action_steps=runtime.execution.action_steps,
    )
    require(model.config["dataset"].get("format") == CANONICAL_FORMAT, "请选择使用真机数据训练的检查点")
    return model

def warmup(policy, history, execution):
    if execution.mode == "rtc":
        return policy.warmup(
            history,
            rtc_delay=execution.prefetch_steps,
            rtc_guidance_cap=execution.rtc_guidance_cap,
        )
    return policy.warmup(history)

def check_inference(policy, runtime):
    """用部署端的输入布局试跑模型，合成数据不会进入控制流程。"""
    info = policy.info
    history = {}
    rng = np.random.default_rng(0)
    for name, shape in info.observation_shapes.items():
        if name == "point_cloud":
            shape = (runtime.pointcloud.num_points, XYZRGB_DIM)
        values = np.zeros((info.n_obs_steps, *shape), dtype=np.uint8 if name == "rgb" else np.float32)
        if name in POINT_CLOUD_FIELDS:
            values[:] = rng.random(shape, dtype=np.float32)
        elif name == "camera_intrinsic":
            values[:] = np.eye(3).ravel()
        elif name == "camera_extrinsic":
            values[:] = np.eye(3, 4).ravel()
        history[name] = values

    start_s = time.monotonic()
    try:
        windows = warmup(policy, history, runtime.execution)
        if info.action_key == "action_ee":
            for actions in windows:
                for rot6d in actions[:, 3:EEF_POSE_DIM]:
                    rot6d_to_quat_wxyz(rot6d)
    finally:
        if isinstance(policy, FunctionPolicy):
            policy.reset_state()

    print(
        f"预热耗时 {(time.monotonic() - start_s) * 1000:.1f} ms，"
        f"动作序列 [{info.future_steps}, {info.control_action_dim}]"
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

        if request is not None:
            self.prediction_started_ns = time.monotonic_ns()
        self._task = self.executor.submit(work)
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
            lambda: load_session_policy(policy, runtime),
            service=service,
            stage="policy model load",
        )
        return self.model

    def prepare_episode(self, inputs, aligned, *, service):
        def prepare():
            assert self.model is not None
            if not self.warmed_up:
                warmup(self.model, inputs.stack_history((aligned,)), inputs.spec.runtime.execution)
                self.warmed_up = True

            self.model.reset_episode()

        self._submit(prepare, service=service, stage="policy preparation")

    def predict(self, inputs, rows: tuple, request):
        def predict_window():
            try:
                policy = self.model
                assert policy is not None
                if request.reset_state:
                    # 在旧推理结束后清除递推状态。reset_episode 还会重置本轮的随机序列。
                    policy.reset_state()

                options: dict[str, object] = {}
                if request.prefix is not None:
                    options.update(
                        rtc_prefix=request.prefix,
                        delay_steps=request.handoff_slot - request.slot,
                        rtc_guidance_cap=inputs.spec.runtime.execution.rtc_guidance_cap,
                    )

                # 模型可能复用输出缓冲，控制和 RTC 仍需读取当前窗口。
                return policy.predict(inputs.stack_history(rows), **options).copy()
            finally:
                self.prediction_finished_ns = time.monotonic_ns()

        self._submit(predict_window, request=request)

    def close(self):
        # 在原线程排队释放模型，确保末次推理已结束。
        self.close_future = self.executor.submit(setattr, self, "model", None)
        self.executor.shutdown(wait=False)
        self.close_future.result(timeout=MODEL_SHUTDOWN_TIMEOUT_S)
