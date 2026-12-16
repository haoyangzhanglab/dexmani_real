"""按固定的试次时钟选择动作和预测窗口。时间均由调用方提供。"""

from dataclasses import dataclass
from typing import Literal, NamedTuple, cast

import numpy as np

from dexmani_real.configs.deploy import ExecutionConfig
from dexmani_real.devices.commands import TargetDeadline

WindowEnd = Literal["handoff_missed", "prediction_expired"]


@dataclass(frozen=True, slots=True, eq=False)
class PredictionRequest:
    """一次预测的不可变参数。slot 为观测拍，handoff_slot 为最早可切换的控制拍。"""

    slot: int
    handoff_slot: int
    deadline_ns: int
    observation_ns: int
    request_cursor: int = 0
    prefix: np.ndarray | None = None
    delay_steps: int = 0
    rtc_guidance_cap: float = 0.0


@dataclass(slots=True)
class ActionChunk:
    """保留模型原始窗口。stop 是执行上界（不含），其后仍可作为 RTC 引导。"""

    actions: np.ndarray
    request_slot: int
    observation_ns: int
    deadline_ns: int
    stop: int
    cursor: int = 0


class SelectedAction(NamedTuple):
    action: np.ndarray
    submit_by_ns: int
    arm_expires_ns: int
    observation_ns: int


class ActionDecision(NamedTuple):
    selected: SelectedAction | None = None
    request: PredictionRequest | None = None
    window_end: WindowEnd | None = None


class ActionScheduler:
    def __init__(self, execution: ExecutionConfig, future_steps: int, *, target_deadline: TargetDeadline):
        # preflight 已解析 checkpoint 默认值。
        self.mode = execution.mode
        self.action_steps = cast(int, execution.action_steps)
        self.prefetch_steps = execution.prefetch_steps
        self.future_steps = future_steps
        self.rtc_guidance_cap = execution.rtc_guidance_cap
        self.dt_ns = round(cast(float, execution.control_dt_s) * 1e9)
        self.started_ns: int | None = None
        self.last_slot = -1
        self.target_deadline = target_deadline
        self.clear()

    def clear(self) -> None:
        """放弃当前动作与待接续窗口，保留试次时钟和实际目标期限。"""
        self.plan: ActionChunk | None = None
        self.pending: PredictionRequest | None = None
        self._prediction: np.ndarray | None = None

    def expects(self, request: PredictionRequest) -> bool:
        """请求本身标识本次预测，恢复后同一拍的旧结果也不能使用。"""
        return request is self.pending

    def resolve(self, request: PredictionRequest, actions: np.ndarray, *, finished_ns: int) -> bool:
        """返回是否准时完成。只接纳当前请求的结果，已放弃的计算仍受原期限约束。"""
        if finished_ns >= request.deadline_ns:
            return False
        if self.expects(request):
            self._prediction = actions
        return True

    def _slot_time(self, slot: int) -> int:
        # 控制时钟仅在准入后使用。
        return cast(int, self.started_ns) + slot * self.dt_ns

    def _slot_at(self, now_ns: int) -> int:
        return (now_ns - cast(int, self.started_ns)) // self.dt_ns

    @property
    def next_step_ns(self) -> int:
        return self._slot_time(self.last_slot + 1)

    def async_slot_elapsed(self, now_ns: int) -> bool:
        return self.mode == "async" and now_ns >= self.next_step_ns

    def advance(self, now_ns: int) -> int | None:
        """到槽时返回实际跳过的槽数；未到下一槽时返回 None。"""
        slot = self._slot_at(now_ns)
        if slot <= self.last_slot:
            return None
        skipped = slot - self.last_slot - 1
        self.last_slot = slot
        return skipped

    def select(self, now_ns: int, *, observation_ns: int) -> ActionDecision:
        """新请求绑定本拍观测。预取期间选中的动作仍沿用执行窗口的观测时间。"""
        slot, plan = self.last_slot, self.plan
        refill = self.mode == "sync" and plan is not None and plan.cursor == plan.stop
        if self.pending is None and (plan is None or refill):
            first = slot if self.mode == "async" else slot + 1
            deadline = self._slot_time(first + self.future_steps)
            if refill:  # Sync 补段时，上一个已提交目标必须覆盖等待时间。
                deadline = self.target_deadline.limit(deadline)
                self.plan = None
            self.pending = PredictionRequest(slot, first, deadline, observation_ns)
            return ActionDecision(request=self.pending)

        if self.async_slot_elapsed(now_ns):
            return ActionDecision(window_end=self.window_end(now_ns))
        if self.mode == "sync" and plan is None and now_ns >= self.next_step_ns:
            # 观测处理已跨拍。本次只接纳，留给下一拍重新选取。
            self.adopt_at_time(now_ns)
            return ActionDecision(window_end=self.window_end(now_ns))

        self._adopt(slot, now_ns)
        plan = self.plan
        end = self.window_end(now_ns)
        if end or plan is None:
            return ActionDecision(window_end=end)

        index = slot - plan.request_slot if self.mode == "async" else plan.cursor
        if index == plan.stop:
            return ActionDecision()  # RTC 已提交完整窗口，只等在途的预测。
        request = None
        expires = plan.deadline_ns
        if self.mode == "sync":
            if index + 1 == plan.stop:
                # 下一拍补段，再下一拍起可接纳。
                expires = self._slot_time(slot + 2 + self.future_steps)
        elif self.pending is None:
            request = self._prefetch(plan, index, now_ns, observation_ns)
            self.pending = request
        submit_by = self.target_deadline.limit(plan.deadline_ns)
        return ActionDecision(SelectedAction(plan.actions[index], submit_by, expires, plan.observation_ns), request)

    def commit(self) -> None:
        """只消费已完整提交的策略动作。Async 下标由时钟决定。"""
        if self.mode != "async":
            cast(ActionChunk, self.plan).cursor += 1

    def _steps_left(self, deadline_ns: int, now_ns: int) -> int:
        # 到期前的最后一个完整槽留给交接，租期末尾的零头不可用。
        return self._slot_at(deadline_ns) - self._slot_at(now_ns) - 1

    def _rtc_steps_left(self, plan: ActionChunk, now_ns: int) -> int:
        """跳槽消耗时间，只有实际提交才消耗前缀。"""
        return min(plan.stop - plan.cursor, self._steps_left(plan.deadline_ns, now_ns))

    def _prediction_expired(self, now_ns: int) -> bool:
        """接纳预测和提交动作共用期限。异步和 RTC 还需留出一拍交接。"""
        if self.target_deadline.expired(now_ns) or (self.plan is not None and now_ns >= self.plan.deadline_ns):
            return True
        if self.pending is None:
            return False
        if self.mode == "sync":
            return now_ns >= self.pending.deadline_ns
        return self._steps_left(self.pending.deadline_ns, now_ns) <= 0

    def _prefetch(self, plan: ActionChunk, index: int, now_ns: int, observation_ns: int) -> PredictionRequest | None:
        slot = self.last_slot
        remaining = plan.stop - index if self.mode == "async" else self._rtc_steps_left(plan, now_ns)
        if remaining > cast(int, self.prefetch_steps):
            return None
        deadline = self._slot_time(slot + self.future_steps)
        if self.mode == "async":
            return PredictionRequest(slot, plan.request_slot + plan.stop, deadline, observation_ns)
        return PredictionRequest(
            slot,
            slot,
            deadline,
            observation_ns,
            request_cursor=index,
            prefix=plan.actions[index:].copy(),
            delay_steps=remaining,
            rtc_guidance_cap=cast(float, self.rtc_guidance_cap),
        )

    def _adopt(self, slot: int, now_ns: int) -> bool:
        pending, plan = self.pending, self.plan
        if pending is None or self._prediction is None or slot < pending.handoff_slot:
            return False
        if self._prediction_expired(now_ns):
            return False

        deadline = pending.deadline_ns
        offset, count = 0, self.action_steps
        if self.mode == "sync":
            deadline = self._slot_time(slot + self.future_steps)
        else:
            count = min(count, self._steps_left(deadline, now_ns))
            if self.mode == "async":
                if plan is not None and self._slot_at(now_ns) > pending.handoff_slot:
                    return False
                offset = slot - pending.slot
            elif plan is not None:
                if self._rtc_steps_left(plan, now_ns) > 0:
                    return False
                offset = plan.cursor - pending.request_cursor
        self.plan = ActionChunk(
            actions=self._prediction,
            request_slot=pending.slot,
            observation_ns=pending.observation_ns,
            deadline_ns=deadline,
            stop=offset + count,
            cursor=offset,
        )
        self.pending = None
        self._prediction = None
        return True

    def adopt_at_time(self, now_ns: int) -> bool:
        """在当前时刻尝试接续；已做过映射的动作只能在下一槽重新选择。"""
        if self.plan is not None and self.next_step_ns + self.dt_ns > self.target_deadline.limit(self.plan.deadline_ns):
            return False  # 本槽已无法提交，必须在旧目标到期前保持。
        return self._adopt(self._slot_at(now_ns), now_ns)

    def window_end(self, now_ns: int) -> WindowEnd | None:
        if self._prediction_expired(now_ns):
            return "prediction_expired"
        plan = self.plan
        if self.mode == "sync" or plan is None:
            return None
        if self.mode == "async":  # 接纳时已将 stop 对齐到最晚交接槽。
            missed = now_ns >= self._slot_time(plan.request_slot + plan.stop)
        else:
            # RTC 用完前缀后只能等待，末目标的实际租期可能短于预测窗。
            deadline = self.target_deadline.limit(plan.deadline_ns) if plan.cursor == plan.stop else plan.deadline_ns
            missed = self._steps_left(deadline, now_ns) <= 0
        return "handoff_missed" if missed else None
