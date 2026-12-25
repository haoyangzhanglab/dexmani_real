"""基于 LeRobot ActionQueue 的单写者版本。推理线程只读快照，完整提交后再推进游标。"""

from dataclasses import dataclass
from typing import Literal, NamedTuple
import numpy as np
from dexmani_real.utils import sampling_period_ns

WindowEnd = Literal["handoff_missed", "prediction_expired"]

@dataclass(frozen=True, slots=True, eq=False)
class PredictionRequest:
    """一次预测的不可变参数。slot 为观测拍，handoff_slot 为最早可切换的控制拍。"""
    slot: int
    handoff_slot: int
    deadline_ns: int
    first_by_ns: int
    prefix_start: int = 0
    prefix: np.ndarray | None = None

    @property
    def delay_steps(self) -> int:
        return self.handoff_slot - self.slot if self.prefix is not None else 0

class SelectedAction(NamedTuple):
    action: np.ndarray
    prediction_by_ns: int
    arm_expires_ns: int
    request: PredictionRequest
    action_index: int

class ActionDecision(NamedTuple):
    selected: SelectedAction | None = None
    request: PredictionRequest | None = None
    window_end: WindowEnd | None = None

@dataclass
class ControlClock:
    dt_ns: int
    started_ns: int | None = None
    last_slot: int = -1

    def slot_time(self, slot: int) -> int:
        assert self.started_ns is not None
        return self.started_ns + slot * self.dt_ns

    def _slot_at(self, now_ns: int) -> int:
        assert self.started_ns is not None
        return (now_ns - self.started_ns) // self.dt_ns

    @property
    def next_step_ns(self) -> int:
        return self.slot_time(self.last_slot + 1)

    def advance(self, now_ns: int) -> int | None:
        """到槽时返回实际跳过的槽数；未到下一槽时返回 None。"""
        slot = self._slot_at(now_ns)
        if slot <= self.last_slot:
            return None
        skipped, self.last_slot = slot - self.last_slot - 1, slot
        return skipped

class ActionChunkScheduler(ControlClock):
    """只允许一个在途预测。commit 只消耗完整提交的动作，中断清空窗口且保留时钟。"""
    def __init__(self, execution, future_steps, *, targets, submission_budget_ns):
        self.mode = execution.mode
        self.handoff_steps = 0 if self.mode == "sync" else 1  # 同步可用当前拍，异步和 RTC 都为交接预留完整一拍。
        assert execution.action_steps is not None
        self.action_steps, self.future_steps = execution.action_steps, future_steps
        self.prefetch_steps = execution.prefetch_steps or 0
        super().__init__(sampling_period_ns(execution.control_hz))
        self.max_age_ns = round(execution.max_prediction_age_s * 1e9)
        self.submission_budget_ns, self.targets = submission_budget_ns, targets
        self.clear()

    def clear(self) -> None:
        self.current: PredictionRequest | None = None
        self.pending: PredictionRequest | None = None
        self.ready: np.ndarray | None = None
        self.cursor = self.stop = 0
        self.actions: np.ndarray | None = None

    def select(self, now_ns, *, source_ns):
        decision = self.select_ready(now_ns)
        if self.pending or now_ns >= self.next_step_ns or decision.window_end:
            return decision
        slot, delay, index, prefix = self.last_slot, self.handoff_steps, 0, None
        if self.current:
            if self.mode == "sync" or not decision.selected:
                return decision
            index = decision.selected.action_index
            delay = self.stop - index
            if self.mode == "rtc":
                delay = min(delay, self._capacity(self.current, slot))
            if delay > self.prefetch_steps:
                return decision
            if self.mode == "rtc":
                assert self.actions is not None  # 推理端可原地归一化，快照包括执行上界之后的引导动作。
                prefix = self.actions[index:].copy()
        handoff, first_by = slot + delay, source_ns + self.max_age_ns
        if max(now_ns, self.slot_time(handoff)) + self.submission_budget_ns >= first_by:
            return decision if self.current else ActionDecision(window_end="prediction_expired")
        self.pending = PredictionRequest(slot, handoff, self.slot_time(slot + self.future_steps), first_by, index, prefix)
        return ActionDecision(decision.selected, self.pending)

    def resolve(self, request: PredictionRequest, actions: np.ndarray):
        if self.pending is None or request is not self.pending or self.ready is not None:  # 按对象识别请求，清空后拒绝旧结果。
            return None
        self.ready = actions  # PolicyRuntime.predict 已校验完整物理窗口的形状和有限性。
        return request

    def _capacity(self, request, slot):
        return request.slot + self.future_steps - slot - self.handoff_steps

    def _replace(self, slot, request):
        if self.ready is None or slot < request.handoff_slot:
            return
        if self.current and self.mode == "async" and slot > request.handoff_slot:
            return
        if self.current and self.mode == "rtc" and self.cursor < self.stop and self._capacity(self.current, slot) > 0:
            return
        # Async 按经过的控制拍跳过，RTC 按快照之后实际提交的步数跳过。
        offset = slot - request.slot if self.mode == "async" else self.cursor - request.prefix_start
        count = min(self.action_steps, self._capacity(request, slot))
        if offset < 0 or count <= 0 or offset + count > len(self.ready):
            return
        self.current, self.actions = request, self.ready
        self.cursor, self.stop = offset, offset + count
        self.step_deadline_ns = request.first_by_ns
        self.pending = self.ready = None

    def _index(self, slot):
        assert self.current
        return slot - self.current.slot if self.mode == "async" else self.cursor

    def update_window(self, now_ns, *, handoff: bool) -> WindowEnd | None:
        """只在选取动作前交接。求解后复核时不得切换到另一份预测。"""
        if self.targets.expired(now_ns) or (self.current and now_ns >= self.current.deadline_ns):
            return "prediction_expired"
        slot = self._slot_at(now_ns)
        if req := self.pending:
            if now_ns >= min(req.first_by_ns, req.deadline_ns - self.handoff_steps * self.dt_ns):
                return "prediction_expired"
            if handoff:
                self._replace(slot, req)
        if not self.current:
            return None
        if self.cursor < self.stop and now_ns >= self.step_deadline_ns:
            return "prediction_expired"
        if self.mode == "async" and self._index(slot) >= self.stop:
            return "handoff_missed"
        if self.mode == "rtc":
            deadline = self.current.deadline_ns
            if self.cursor == self.stop:
                if not self.pending:
                    return "handoff_missed"
                deadline = self.targets.limit(deadline)
            if self._slot_at(deadline) - slot <= self.handoff_steps:
                return "handoff_missed"
        return None

    def select_ready(self, now_ns):
        on_time = now_ns < self.next_step_ns
        end = self.update_window(now_ns, handoff=on_time)
        if not on_time or end or not self.current:
            return ActionDecision(window_end=end)
        i = self._index(self.last_slot)
        if self.mode == "sync":
            self.stop = min(self.stop, i + self._capacity(self.current, self.last_slot))
        if i >= self.stop:
            return ActionDecision()
        deadline = self.current.deadline_ns
        expires = min(deadline, self.next_step_ns + self.max_age_ns)
        if self.mode == "sync" and i + 1 == self.stop:
            # 留出下一段推理和制动的时间，不延长旧预测的提交期限。
            expires = self.next_step_ns + min(self.max_age_ns, self.future_steps * self.dt_ns) + self.dt_ns
        by = min(self.step_deadline_ns, deadline)
        assert self.actions is not None
        return ActionDecision(SelectedAction(self.actions[i], by, expires, self.current, i))

    def commit(self, selected: SelectedAction):
        i = selected.action_index
        if selected.request is not self.current or i < self.cursor or i != self._index(self.last_slot):
            raise RuntimeError("stale or duplicate policy action")
        self.cursor = i + 1
        self.step_deadline_ns += self.dt_ns
        if self.mode == "sync" and self.cursor == self.stop:
            self.clear()
