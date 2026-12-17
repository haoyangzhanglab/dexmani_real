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
    cursor: int

    @property
    def handoff_slot(self) -> int:
        """Async 以发起预测的拍号为原点，stop 对应第一拍不可执行的动作。"""
        return self.request_slot + self.stop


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
        self.mode = execution.mode
        dt, steps = execution.control_dt_s, execution.action_steps
        prefetch = 0 if self.mode == "sync" else execution.prefetch_steps
        cap = execution.rtc_guidance_cap if self.mode == "rtc" else 0.0
        if dt is None or steps is None or prefetch is None or cap is None:
            raise ValueError("resolve execution settings with resolve_deployment_config before scheduling")
        self.action_steps, self.future_steps = steps, future_steps
        self.prefetch_steps, self.rtc_guidance_cap = prefetch, cap
        self.dt_ns = round(dt * 1e9)
        self.started_ns: int | None = None
        self.last_slot = -1
        self.target_deadline = target_deadline
        self.clear()

    def clear(self) -> None:
        """放弃当前动作与待接续窗口，保留试次时钟和实际目标期限。"""
        self.plan: ActionChunk | None = None
        self.pending: PredictionRequest | None = None
        self._prediction: np.ndarray | None = None

    def resolve(self, request: PredictionRequest, actions: np.ndarray, *, finished_ns: int) -> bool:
        """返回是否准时完成。只接纳当前请求的结果，已放弃的计算仍受原期限约束。"""
        if finished_ns >= request.deadline_ns:
            return False
        if request is self.pending:  # 同拍恢复后也必须是同一次请求。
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

        async_end = self.next_step_ns if self.mode == "async" else None
        if async_end is not None and now_ns >= async_end:
            # 读取期间跨拍，按原拍号选取的动作已过期。
            return ActionDecision(window_end=self.window_end(now_ns))

        # Sync 等待首个动作时跨拍，本次只接纳，下一拍再选取。
        defer_sync = self.mode == "sync" and plan is None and now_ns >= self.next_step_ns
        # 接纳时已经核过旧目标与两个窗口的期限。新窗口至少还有一个完整可执行槽。
        end = None if self._adopt(now_ns) else self.window_end(now_ns)
        plan = self.plan
        if end or plan is None or defer_sync:
            return ActionDecision(window_end=end)

        index = slot - plan.request_slot if self.mode == "async" else plan.cursor
        if index == plan.stop:
            return ActionDecision()  # RTC 已提交完整窗口，只等在途的预测。
        request = None
        expires = plan.deadline_ns
        if self.mode == "sync" and index + 1 == plan.stop:
            # 下一拍补段，再下一拍起可接纳。
            expires = self._slot_time(slot + 2 + self.future_steps)
        elif self.mode != "sync" and self.pending is None:
            self.pending = request = self._prefetch(plan, index, now_ns, observation_ns)
        # Async 可执行拍完整落在预测窗内。臂发布和手部确认不能跨拍，臂目标仍按原租期保持。
        submit_by = self.target_deadline.limit(plan.deadline_ns if async_end is None else async_end)
        selected = SelectedAction(plan.actions[index], submit_by, expires, plan.observation_ns)
        return ActionDecision(selected, request)

    def commit(self) -> None:
        """只消费已完整提交的策略动作。Async 下标由时钟决定。"""
        if self.mode != "async":
            assert self.plan is not None
            self.plan.cursor += 1

    def _steps_left(self, deadline_ns: int, slot: int) -> int:
        # 到期前的最后一个完整槽留给交接，租期末尾的零头不可用。
        return self._slot_at(deadline_ns) - slot - 1

    def _rtc_steps_left(self, plan: ActionChunk, slot: int) -> int:
        """跳槽消耗时间，只有实际提交才消耗前缀。"""
        return min(plan.stop - plan.cursor, self._steps_left(plan.deadline_ns, slot))

    def _prediction_expired(self, now_ns: int) -> bool:
        """接纳预测和提交动作共用期限。异步和 RTC 还需留出一拍交接。"""
        if self.target_deadline.expired(now_ns) or (self.plan is not None and now_ns >= self.plan.deadline_ns):
            return True
        # Async 和 RTC 的请求期限始终落在拍边界。只有 Sync 补段可能被实际目标期限截短。
        reserve = 0 if self.mode == "sync" else self.dt_ns
        return self.pending is not None and now_ns >= self.pending.deadline_ns - reserve

    def _prefetch(self, plan: ActionChunk, index: int, now_ns: int, observation_ns: int) -> PredictionRequest | None:
        slot = self.last_slot
        remaining = plan.stop - index if self.mode == "async" else self._rtc_steps_left(plan, self._slot_at(now_ns))
        if remaining > self.prefetch_steps:
            return None
        deadline = self._slot_time(slot + self.future_steps)
        if self.mode == "async":
            return PredictionRequest(slot, plan.handoff_slot, deadline, observation_ns)
        return PredictionRequest(
            slot,
            slot,
            deadline,
            observation_ns,
            request_cursor=index,
            prefix=plan.actions[index:].copy(),
            delay_steps=remaining,
            rtc_guidance_cap=self.rtc_guidance_cap,
        )

    def _adopt(self, now_ns: int) -> bool:
        pending, plan = self.pending, self.plan
        if pending is None or self._prediction is None:
            return False
        slot = self._slot_at(now_ns)
        if slot < pending.handoff_slot or self._prediction_expired(now_ns):
            return False

        # Sync 从接纳拍开始。Async 扣除经过的拍数，RTC 只扣除已完整提交的前缀。
        offset = 0
        if self.mode == "async":
            if plan is not None and slot > pending.handoff_slot:
                return False
            offset = slot - pending.slot
        elif self.mode == "rtc" and plan is not None:
            if self._rtc_steps_left(plan, slot) > 0:
                return False
            offset = plan.cursor - pending.request_cursor

        if self.mode == "sync":
            deadline, count = self._slot_time(slot + self.future_steps), self.action_steps
        else:
            deadline = pending.deadline_ns
            count = min(self.action_steps, self._steps_left(deadline, slot))
        self.plan = ActionChunk(
            self._prediction, pending.slot, pending.observation_ns, deadline, stop=offset + count, cursor=offset
        )
        self.pending = None
        self._prediction = None
        return True

    def adopt_at_time(self, now_ns: int) -> bool:
        """在当前时刻尝试接续；已做过映射的动作只能在下一槽重新选择。"""
        if self.plan is not None and self.next_step_ns + self.dt_ns > self.target_deadline.limit(self.plan.deadline_ns):
            return False  # 本槽已无法提交，必须在旧目标到期前保持。
        return self._adopt(now_ns)

    def window_end(self, now_ns: int) -> WindowEnd | None:
        if self._prediction_expired(now_ns):
            return "prediction_expired"
        plan = self.plan
        if self.mode == "sync" or plan is None:
            return None
        if self.mode == "async":  # 接纳时已将 stop 对齐到最晚交接槽。
            missed = now_ns >= self._slot_time(plan.handoff_slot)
        else:
            # RTC 用完前缀后只能等待，末目标的实际租期可能短于预测窗。
            deadline = self.target_deadline.limit(plan.deadline_ns) if plan.cursor == plan.stop else plan.deadline_ns
            missed = self._steps_left(deadline, self._slot_at(now_ns)) <= 0
        return "handoff_missed" if missed else None
