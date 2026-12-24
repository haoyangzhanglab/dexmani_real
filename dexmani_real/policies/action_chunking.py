"""LeRobot 的窗口游标和动作来源。控制线程独占队列，推理线程只读快照。"""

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


@dataclass(slots=True)
class ActionChunk:
    """保留模型原始窗口。stop 是执行上界（不含），其后仍可作为 RTC 引导。"""

    actions: np.ndarray
    request: PredictionRequest
    step_deadline_ns: int
    stop: int
    cursor: int

    def index(self, slot, mode):
        return slot - self.request.slot if mode == "async" else self.cursor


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


class ControlClock:
    def __init__(self, dt_ns):
        self.dt_ns = dt_ns
        self.started_ns: int | None = None
        self.last_slot = -1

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
        skipped = slot - self.last_slot - 1
        self.last_slot = slot
        return skipped


class ActionChunkScheduler(ControlClock):
    """只允许一个在途预测。commit 只消耗完整提交的动作，中断清空窗口且保留时钟。"""

    def __init__(self, execution, future_steps, *, targets, submission_budget_ns):
        self.mode = execution.mode
        # 同步可用当前拍，异步和 RTC 都为交接预留完整一拍。
        self.handoff_steps = 0 if self.mode == "sync" else 1
        assert execution.action_steps is not None
        self.action_steps, self.future_steps = execution.action_steps, future_steps
        self.prefetch_steps = execution.prefetch_steps or 0
        super().__init__(sampling_period_ns(execution.control_hz))
        self.max_age_ns = round(execution.max_prediction_age_s * 1e9)
        self.submission_budget_ns, self.targets = submission_budget_ns, targets
        self.clear()

    def clear(self) -> None:
        self._chunk: ActionChunk | None = None
        self.pending: PredictionRequest | None = None
        self._pending_actions: np.ndarray | None = None

    @property
    def active(self) -> bool:
        return self._chunk is not None or self.pending is not None

    def select(self, now_ns, *, source_ns):
        decision = self.select_ready(now_ns)
        selected, chunk = decision.selected, self._chunk
        if self.pending or now_ns >= self.next_step_ns or decision.window_end:
            return decision
        remaining = index = 0
        prefix = None
        if chunk is not None:
            if self.mode == "sync" or not selected:
                return decision
            index = selected.action_index
            remaining = chunk.stop - index
            if self.mode == "rtc":
                remaining = min(remaining, self._capacity(chunk.request, self.last_slot))
            if remaining > self.prefetch_steps:
                return decision
            if self.mode == "rtc":
                # LeRobot ActionQueue 快照。推理后端可原地归一化，不得改写执行中的轨迹。
                prefix = chunk.actions[index:].copy()
        handoff = self.last_slot + (remaining if chunk else self.handoff_steps)
        first_by = source_ns + self.max_age_ns
        if max(now_ns, self.slot_time(handoff)) + self.submission_budget_ns >= first_by:
            return decision if chunk else ActionDecision(window_end="prediction_expired")
        deadline = self.slot_time(self.last_slot + self.future_steps)
        self.pending = PredictionRequest(self.last_slot, handoff, deadline, first_by, index, prefix)
        return ActionDecision(selected, self.pending)

    def resolve(self, request: PredictionRequest, actions: np.ndarray):
        if request is not self.pending or self._pending_actions is not None:
            return None
        if actions.ndim != 2 or len(actions) != self.future_steps or not np.isfinite(actions).all():
            raise ValueError("invalid policy action window")
        self._pending_actions = actions
        return request

    def _capacity(self, request, slot):
        return request.slot + self.future_steps - slot - self.handoff_steps

    def _adopt_ready(self, now_ns):
        request, actions, old = self.pending, self._pending_actions, self._chunk
        if request is None or actions is None:
            return
        slot = self._slot_at(now_ns)
        if slot < request.handoff_slot:
            return
        if old:
            if self.mode == "async" and slot > request.handoff_slot:
                return
            if self.mode == "rtc" and old.cursor < old.stop and self._capacity(old.request, slot) > 0:
                return
        # Async 跳过计算期间的时槽。RTC 只跳过已完整提交的前缀，拒解不消耗动作。
        offset = slot - request.slot if self.mode == "async" else old.cursor - request.prefix_start if old else 0
        count = min(self.action_steps, self._capacity(request, slot))
        if offset < 0 or count <= 0 or offset + count > len(actions):
            return
        self._chunk = ActionChunk(actions, request, request.first_by_ns, offset + count, offset)
        self.pending = self._pending_actions = None

    def update_window(self, now_ns, *, handoff: bool) -> WindowEnd | None:
        """只在选取动作前交接。求解后复核时不得切换到另一份预测。"""
        chunk, pending = self._chunk, self.pending
        if self.targets.expired(now_ns) or (chunk and now_ns >= chunk.request.deadline_ns):
            return "prediction_expired"
        if pending and now_ns >= min(pending.first_by_ns, pending.deadline_ns - self.handoff_steps * self.dt_ns):
            return "prediction_expired"
        if handoff:
            self._adopt_ready(now_ns)
            chunk = self._chunk
        if chunk is None:
            return None
        if chunk.cursor < chunk.stop and now_ns >= chunk.step_deadline_ns:
            return "prediction_expired"
        slot = self._slot_at(now_ns)
        if self.mode == "async" and chunk.index(slot, self.mode) >= chunk.stop:
            return "handoff_missed"
        if self.mode == "rtc":
            deadline = chunk.request.deadline_ns
            if chunk.cursor == chunk.stop:
                if not self.pending:
                    return "handoff_missed"
                deadline = self.targets.limit(deadline)
            if self._slot_at(deadline) - slot <= self.handoff_steps:
                return "handoff_missed"
        return None

    def select_ready(self, now_ns):
        on_time = now_ns < self.next_step_ns
        end = self.update_window(now_ns, handoff=on_time)
        chunk = self._chunk
        if not on_time or end or chunk is None:
            return ActionDecision(window_end=end)
        i = chunk.index(self.last_slot, self.mode)
        if self.mode == "sync":
            chunk.stop = min(chunk.stop, i + self._capacity(chunk.request, self.last_slot))
        if i >= chunk.stop:
            return ActionDecision()
        deadline = chunk.request.deadline_ns
        expires = min(deadline, self.next_step_ns + self.max_age_ns)
        if self.mode == "sync" and i + 1 == chunk.stop:
            # 留出下一段推理和制动的时间，不延长旧预测的提交期限。
            expires = self.next_step_ns + min(self.max_age_ns, self.future_steps * self.dt_ns) + self.dt_ns
        by = min(chunk.step_deadline_ns, deadline)
        return ActionDecision(SelectedAction(chunk.actions[i], by, expires, chunk.request, i))

    def is_current(self, request) -> bool:
        return self._chunk is not None and self._chunk.request is request

    def commit(self, selected: SelectedAction):
        chunk = self._chunk
        if chunk is None or chunk.request is not selected.request:
            raise RuntimeError("stale policy action")
        if selected.action_index != chunk.index(self.last_slot, self.mode) or selected.action_index < chunk.cursor:
            raise RuntimeError("stale or duplicate policy action")
        chunk.cursor = selected.action_index + 1
        chunk.step_deadline_ns += self.dt_ns
        if self.mode == "sync" and chunk.cursor == chunk.stop:
            self._chunk = None
