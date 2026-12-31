"""沿用 LeRobot ActionQueue 的窗口调度思路。推理线程只读快照，控制线程独占游标。"""

from collections import deque
from dataclasses import dataclass
from typing import NamedTuple
import numpy as np
from dexmani_real.utils import reject_if, require

class WindowEnded(RuntimeError):
    """预测失效或错过交接，控制线程必须结束本轮。"""

@dataclass(frozen=True, slots=True, eq=False)
class PredictionRequest:
    """按请求对象的身份区分控制段，避免接管后误用旧预测。"""

    slot: int  # 观测拍
    handoff_slot: int  # 最早可执行拍
    deadline_ns: int  # 预测窗口结束时间
    first_by_ns: int  # 观测时效限定的首次提交截止时间
    prefix_start: int
    prefix: np.ndarray | None
    reset_state: bool

class SelectedAction(NamedTuple):
    action: np.ndarray
    prediction_by_ns: int
    arm_expires_ns: int
    request: PredictionRequest
    action_index: int

@dataclass
class ControlClock:
    dt_ns: int
    started_ns: int | None = None
    last_slot: int = -1

    def slot_time(self, slot: int) -> int:
        assert self.started_ns is not None
        return self.started_ns + slot * self.dt_ns

    def slot_at(self, now_ns: int) -> int:
        assert self.started_ns is not None
        return (now_ns - self.started_ns) // self.dt_ns

    @property
    def next_step_ns(self) -> int:
        return self.slot_time(self.last_slot + 1)

    def advance(self, now_ns: int) -> int | None:
        """未到下一拍时返回 None，否则返回跳过的拍数。"""
        slot = self.slot_at(now_ns)
        if slot <= self.last_slot:
            return None

        skipped = slot - self.last_slot - 1
        self.last_slot = slot
        return skipped

class ActionChunkScheduler:
    """只允许一个在途预测。commit 只消耗完整提交的动作，中断清空窗口且保留时钟。"""

    def __init__(self, clock: ControlClock, runtime, info, targets):
        self.clock = clock
        execution = runtime.execution
        self.stall_ns = round(execution.policy_stall_timeout_s * 1e9)

        self.mode = execution.mode
        self.prefetch_steps = execution.prefetch_steps
        self.action_steps = info.n_action_steps
        self.future_steps = info.future_steps

        # 同步推理可当拍交接，异步结果最早在下一拍可用。
        self.handoff_delay_steps = 0 if self.mode == "sync" else 1
        self.max_age_ns = round(execution.max_prediction_age_s * 1e9)
        self.submission_budget_ns = runtime.hand.submission_budget_ns

        self.targets = targets
        self.history: deque = deque(maxlen=info.n_obs_steps)
        self._reset_state = False
        self.invalidate()

    def invalidate(self):
        """作废历史观测和动作窗口。在途推理仍由控制线程回收。"""
        if self.history:
            # 旧推理可能尚在写入递推状态，留到新段第一次预测前再重置。
            self._reset_state = True
            self.history.clear()
        self.pending = self.ready = None
        self._clear_window()

    def _clear_window(self):
        self.current = self.actions = None
        self.cursor = self.stop = 0

    def prefetch(self, now_ns: int, source_ns: int) -> PredictionRequest | None:
        clock = self.clock
        if self.pending or now_ns >= clock.next_step_ns:
            return None

        slot = clock.last_slot
        if self.current is None:
            prefix_start = 0
            delay_steps = self.handoff_delay_steps
        else:
            if self.mode == "sync":
                return None

            prefix_start = self._index(slot)
            delay_steps = self.stop - prefix_start
            if self.mode == "rtc":
                delay_steps = min(delay_steps, self._remaining(self.current, slot))
            if delay_steps > self.prefetch_steps:
                return None

        # 从观测采样时刻计龄，首步须留足推理和臂手提交时间。
        handoff_slot = slot + delay_steps
        first_by_ns = source_ns + self.max_age_ns
        earliest_finish_ns = max(now_ns, clock.slot_time(handoff_slot)) + self.submission_budget_ns
        if earliest_finish_ns >= first_by_ns:
            require(self.current, "prediction_expired", WindowEnded)
            return None

        prefix = None
        if self.mode == "rtc" and self.current is not None:
            # RTC 还要用执行窗口之后的预测，不能截到 self.stop。
            assert self.actions is not None
            prefix = self.actions[prefix_start:].copy()

        deadline_ns = clock.slot_time(slot + self.future_steps)
        self.pending = PredictionRequest(
            slot=slot,
            handoff_slot=handoff_slot,
            deadline_ns=deadline_ns,
            first_by_ns=first_by_ns,
            prefix_start=prefix_start,
            prefix=prefix,
            reset_state=self._reset_state,
        )
        self._reset_state = False
        return self.pending

    def resolve(self, request: PredictionRequest, actions: np.ndarray) -> PredictionRequest | None:
        if request is self.pending and self.ready is None:
            self.ready = actions
            return request
        return None

    def _remaining(self, request: PredictionRequest, slot: int) -> int:
        return request.slot + self.future_steps - slot - self.handoff_delay_steps

    def _activate_ready(self, slot: int, request: PredictionRequest) -> None:
        if self.ready is None or slot < request.handoff_slot:
            return

        if self.mode == "sync":
            offset = 0
        elif self.mode == "async":
            if self.current and slot > request.handoff_slot:
                raise WindowEnded("handoff_missed")
            # 异步动作按观测拍对齐，不能补发推理期间错过的动作。
            offset = slot - request.slot
        else:
            if self.current and self.cursor < self.stop and self._remaining(self.current, slot) > 0:
                return
            # 只跳过推理期间已完整提交的前缀，冷启动时为零。
            offset = self.cursor - request.prefix_start

        steps = min(self.action_steps, self._remaining(request, slot))
        reject_if(offset + steps > len(self.ready), "invalid_action_window", WindowEnded)

        self.current, self.actions = request, self.ready
        self.cursor, self.stop = offset, offset + steps
        self.step_deadline_ns = request.first_by_ns
        self.pending = self.ready = None

    def _index(self, slot: int) -> int:
        assert self.current
        return slot - self.current.slot if self.mode == "async" else self.cursor

    def update_window(self, now_ns: int, *, handoff: bool = False) -> None:
        """只在选取动作前交接。求解后复核时不得切换到另一份预测。"""
        clock = self.clock
        slot = clock.slot_at(now_ns)
        expired = self.targets.expired(now_ns) or (self.current and now_ns >= self.current.deadline_ns)
        reject_if(expired, "prediction_expired", WindowEnded)

        if pending := self.pending:
            handoff_by_ns = min(
                pending.first_by_ns,
                pending.deadline_ns - self.handoff_delay_steps * clock.dt_ns,
            )
            reject_if(now_ns >= handoff_by_ns, "prediction_expired", WindowEnded)
            if handoff:
                self._activate_ready(slot, pending)

        if not self.current:
            return

        exhausted = self.cursor == self.stop
        reject_if(not exhausted and now_ns >= self.step_deadline_ns, "prediction_expired", WindowEnded)

        if self.mode == "async":
            reject_if(self._index(slot) >= self.stop, "handoff_missed", WindowEnded)
        elif self.mode == "rtc":
            reject_if(exhausted and not self.pending, "handoff_missed", WindowEnded)

            # 动作用尽后，交接还受最后一次提交的目标租期约束。
            valid_until_ns = (
                self.targets.limit(self.current.deadline_ns)
                if exhausted else self.current.deadline_ns
            )
            reject_if(valid_until_ns < clock.slot_time(slot + 2), "handoff_missed", WindowEnded)

    def select_ready(self, now_ns: int) -> SelectedAction | None:
        clock = self.clock
        on_time = now_ns < clock.next_step_ns
        self.update_window(now_ns, handoff=on_time)
        if not on_time or not self.current:
            return None

        index = self._index(clock.last_slot)
        if self.mode == "sync":
            self.stop = min(self.stop, index + self._remaining(self.current, clock.last_slot))
        if index >= self.stop:
            return None

        window_end_ns = self.current.deadline_ns
        if self.mode == "sync" and index + 1 == self.stop:
            # 留出下一段推理和制动的时间，不延长旧预测的提交期限。
            arm_expires_ns = (
                clock.next_step_ns
                + min(self.max_age_ns, self.future_steps * clock.dt_ns)
                + clock.dt_ns
            )
        else:
            arm_expires_ns = min(window_end_ns, clock.next_step_ns + self.max_age_ns)

        assert self.actions is not None
        prediction_by_ns = min(self.step_deadline_ns, window_end_ns)
        return SelectedAction(
            self.actions[index],
            prediction_by_ns=prediction_by_ns,
            arm_expires_ns=arm_expires_ns,
            request=self.current,
            action_index=index,
        )

    def commit(self, selected: SelectedAction) -> None:
        index = selected.action_index
        if (
            selected.request is not self.current
            or index < self.cursor
            or index != self._index(self.clock.last_slot)
        ):
            raise RuntimeError("stale or duplicate policy action")

        self.cursor = index + 1
        self.step_deadline_ns += self.clock.dt_ns
        if self.mode == "sync" and self.cursor == self.stop:
            self._clear_window()
