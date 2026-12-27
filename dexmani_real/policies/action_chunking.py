"""基于 LeRobot ActionQueue 的单写者版本。推理线程只读快照，完整提交后再推进游标。"""

from collections import deque
from dataclasses import dataclass
from typing import NamedTuple
import numpy as np
from dexmani_real.utils import positive_number, reject_if, require, sampling_period_ns

def policy_control_hz(info) -> float:
    return 1 / positive_number("checkpoint control_dt_s", info.control_dt_s)

class WindowEnded(RuntimeError):
    """预测失效或错过交接，控制线程必须结束本轮。"""

@dataclass(frozen=True, slots=True, eq=False)
class PredictionRequest:
    """一次预测的不可变参数。slot 为观测拍，handoff_slot 为最早可切换的控制拍。"""
    slot: int
    handoff_slot: int
    deadline_ns: int
    first_by_ns: int
    prefix_start: int = 0
    prefix: np.ndarray | None = None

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

    def _slot_at(self, now_ns: int) -> int:
        assert self.started_ns is not None
        return (now_ns - self.started_ns) // self.dt_ns

    @property
    def next_step_ns(self) -> int:
        return self.slot_time(self.last_slot + 1)

    def advance(self, now_ns: int) -> int | None:
        """到槽时返回实际跳过的槽数；未到下一槽时返回 None。"""
        if (slot := self._slot_at(now_ns)) <= self.last_slot:
            return None
        skipped, self.last_slot = slot - self.last_slot - 1, slot
        return skipped

class ActionChunkScheduler(ControlClock):
    """只允许一个在途预测。commit 只消耗完整提交的动作，中断清空窗口且保留时钟。"""
    def __init__(self, runtime, info, targets):
        execution = runtime.execution
        self.stall_ns = round(execution.policy_stall_timeout_s * 1e9)
        super().__init__(sampling_period_ns(policy_control_hz(info)))
        self.mode, self.prefetch_steps = execution.mode, execution.prefetch_steps or 0
        self.action_steps, self.future_steps = info.n_action_steps, info.future_steps
        self.handoff_delay_steps = 0 if self.mode == "sync" else 1  # 同步可当拍交接，异步最早在下一拍。
        self.max_age_ns, self.submission_budget_ns = round(execution.max_prediction_age_s * 1e9), runtime.hand.submission_budget_ns
        self.targets = targets
        self.history: deque = deque(maxlen=info.n_obs_steps)
        self.invalidate()

    def invalidate(self):
        """清空相邻观测和在途请求，保留时间轴。正常换块只需替换动作窗口。"""
        self.history.clear()
        self.pending = self.ready = None
        self._clear_window()

    def _clear_window(self):
        self.current = self.actions = None
        self.cursor = self.stop = 0

    def prefetch(self, now_ns, source_ns, selected):
        if self.pending or now_ns >= self.next_step_ns:
            return None
        slot = self.last_slot
        if self.current is None:
            index = 0
            delay = self.handoff_delay_steps
        else:
            if self.mode == "sync" or selected is None:
                return None
            index = selected.action_index
            delay = self.stop - index
            if self.mode == "rtc":
                delay = min(delay, self._remaining(self.current, slot))
            if delay > self.prefetch_steps:
                return None
        handoff, first_by = slot + delay, source_ns + self.max_age_ns
        if max(now_ns, self.slot_time(handoff)) + self.submission_budget_ns >= first_by:
            require(self.current, "prediction_expired", WindowEnded)
            return None
        prefix = None
        if self.mode == "rtc" and self.current is not None:
            # 推理可原地归一化。快照包含执行上界后的引导动作。
            assert self.actions is not None
            prefix = self.actions[index:].copy()
        self.pending = PredictionRequest(slot, handoff, self.slot_time(slot + self.future_steps), first_by, index, prefix)
        return self.pending

    def resolve(self, request: PredictionRequest, actions: np.ndarray):
        if self.pending is not None and request is self.pending and self.ready is None:  # 旧请求不能覆盖新窗口。
            self.ready = actions
            return request
        return None

    def _remaining(self, request, slot):
        return request.slot + self.future_steps - slot - self.handoff_delay_steps

    def _activate_ready(self, slot, request):
        if self.ready is None or slot < request.handoff_slot:
            return
        if self.mode == "sync":
            offset = 0
        elif self.mode == "async":
            if self.current and slot > request.handoff_slot:
                raise WindowEnded("handoff_missed")
            offset = slot - request.slot
        else:
            if self.current and self.cursor < self.stop and self._remaining(self.current, slot) > 0:
                return
            # 只跳过推理期间已完整提交的前缀，冷启动时为零。
            offset = self.cursor - request.prefix_start
        count = min(self.action_steps, self._remaining(request, slot))
        reject_if(offset < 0 or count <= 0 or offset + count > len(self.ready), "invalid_action_window", WindowEnded)
        self.current, self.actions = request, self.ready
        self.cursor, self.stop = offset, offset + count
        self.step_deadline_ns = request.first_by_ns
        self.pending = self.ready = None

    def _index(self, slot):
        assert self.current
        return slot - self.current.slot if self.mode == "async" else self.cursor

    def update_window(self, now_ns, *, handoff=False):
        """只在选取动作前交接。求解后复核时不得切换到另一份预测。"""
        slot = self._slot_at(now_ns)
        expired = self.targets.expired(now_ns) or (self.current and now_ns >= self.current.deadline_ns)
        reject_if(expired, "prediction_expired", WindowEnded)
        if req := self.pending:
            expires = min(req.first_by_ns, req.deadline_ns - self.handoff_delay_steps * self.dt_ns)
            reject_if(now_ns >= expires, "prediction_expired", WindowEnded)
            if handoff:
                self._activate_ready(slot, req)
        if not self.current:
            return
        exhausted = self.cursor == self.stop
        reject_if(not exhausted and now_ns >= self.step_deadline_ns, "prediction_expired", WindowEnded)
        if self.mode == "async":
            reject_if(self._index(slot) >= self.stop, "handoff_missed", WindowEnded)
        elif self.mode == "rtc":
            reject_if(exhausted and not self.pending, "handoff_missed", WindowEnded)
            deadline = self.targets.limit(self.current.deadline_ns) if exhausted else self.current.deadline_ns
            reject_if(deadline < self.slot_time(slot + 2), "handoff_missed", WindowEnded)

    def select_ready(self, now_ns):
        on_time = now_ns < self.next_step_ns
        self.update_window(now_ns, handoff=on_time)
        if not on_time or not self.current:
            return None
        i = self._index(self.last_slot)
        if self.mode == "sync":
            self.stop = min(self.stop, i + self._remaining(self.current, self.last_slot))
        if i >= self.stop:
            return None
        deadline = self.current.deadline_ns
        expires = min(deadline, self.next_step_ns + self.max_age_ns)
        if self.mode == "sync" and i + 1 == self.stop:
            # 留出下一段推理和制动的时间，不延长旧预测的提交期限。
            expires = self.next_step_ns + min(self.max_age_ns, self.future_steps * self.dt_ns) + self.dt_ns
        assert self.actions is not None
        return SelectedAction(self.actions[i], min(self.step_deadline_ns, deadline), expires, self.current, i)

    def commit(self, selected: SelectedAction):
        i = selected.action_index
        if selected.request is not self.current or i < self.cursor or i != self._index(self.last_slot):
            raise RuntimeError("stale or duplicate policy action")
        self.cursor = i + 1
        self.step_deadline_ns += self.dt_ns
        if self.mode == "sync" and self.cursor == self.stop:
            self._clear_window()
