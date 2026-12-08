"""按固定的试次时钟选择动作和预测窗口。时间均由调用方提供。"""

from dataclasses import dataclass
from typing import Literal, cast

import numpy as np

from dexmani_real.config.deployment import ExecutionConfig

WindowEnd = Literal["async_starved", "prediction_expired"]


@dataclass
class Prediction:
    slot: int
    handoff_slot: int
    deadline_ns: int
    request_cursor: int
    prefix: np.ndarray | None = None
    delay_steps: int = 0
    result: np.ndarray | None = None


@dataclass
class ActionChunk:
    actions: np.ndarray
    anchor_slot: int
    deadline_ns: int
    cursor: int = 0


@dataclass(frozen=True)
class SelectedAction:
    action: np.ndarray
    submit_by_ns: int
    arm_expires_ns: int


@dataclass(frozen=True)
class Decision:
    selected: SelectedAction | None = None
    request: Prediction | None = None
    window_end: WindowEnd | None = None


class ActionScheduler:
    def __init__(self, execution: ExecutionConfig, future_steps: int):
        # preflight 已解析 checkpoint 默认值。
        self.mode = execution.mode
        self.action_steps = cast(int, execution.action_steps)
        self.prefetch_steps = cast(int, execution.prefetch_steps)  # 仅 Async / RTC 使用
        self.future_steps = future_steps
        self.dt_ns = round(cast(float, execution.control_dt_s) * 1e9)
        self.started_ns: int | None = None
        self.last_slot = -1
        self._sync_handoff_deadline_ns: int | None = None
        self.plan: ActionChunk | None = None
        self.query: Prediction | None = None
        self.reset_pending = True

    def clear(self) -> None:
        """使动作和在途结果失效，保留试次时间网格。"""
        self.plan = self.query = None
        self._sync_handoff_deadline_ns = None
        self.reset_pending = True

    def _slot_time(self, slot: int) -> int:
        # 控制时钟仅在准入后使用。
        return cast(int, self.started_ns) + slot * self.dt_ns

    @property
    def next_step_ns(self) -> int:
        return self._slot_time(self.last_slot + 1)

    def async_slot_elapsed(self, now_ns: int) -> bool:
        return self.mode == "async" and now_ns >= self.next_step_ns

    def advance(self, now_ns: int) -> int | None:
        """到槽时返回实际跳过的槽数；未到下一槽时返回 None。"""
        next_step_ns = self.next_step_ns
        if now_ns < next_step_ns:
            return None
        skipped = (now_ns - next_step_ns) // self.dt_ns
        self.last_slot += skipped + 1
        return skipped

    def _submit_by_ns(self, window_deadline_ns: int) -> int:
        if self._sync_handoff_deadline_ns is None:
            return window_deadline_ns
        return min(window_deadline_ns, self._sync_handoff_deadline_ns)

    def _request(self, *, handoff: int | None = None, prefix: np.ndarray | None = None) -> Prediction:
        slot = self.last_slot
        first = slot + int(self.mode != "async" and prefix is None)
        # 上个 Sync 末目标已提交时，跳槽或延迟接纳都不能推迟交接期限。
        deadline = self._submit_by_ns(self._slot_time(first + self.future_steps))
        return Prediction(
            slot=slot, handoff_slot=first if handoff is None else handoff,
            deadline_ns=deadline, request_cursor=self.plan.cursor if self.plan else 0, prefix=prefix,
            delay_steps=min(self.prefetch_steps, len(prefix)) if prefix is not None else 0,
        )

    def accept_request(self, request: Prediction) -> None:
        self.query = request
        self.reset_pending = False

    def receive(self, actions: np.ndarray, finished_ns: int) -> None:
        if self.query is not None and finished_ns < self.query.deadline_ns:
            self.query.result = actions

    def _adopt(self, slot: int, now_ns: int) -> bool:
        query = self.query
        if (query is None or query.result is None or slot < query.handoff_slot
                or now_ns >= query.deadline_ns):
            return False
        offset = 0
        if self.mode == "async":
            if self.plan is not None and now_ns >= self._slot_time(query.handoff_slot + 1):
                return False
            offset = slot - query.slot
        elif self.mode == "rtc" and self.plan is not None:
            plan = self.plan
            if now_ns < plan.deadline_ns and plan.cursor < min(self.action_steps, len(plan.actions)):
                return False
            offset = plan.cursor - query.request_cursor
        deadline = query.deadline_ns
        if self.mode == "sync":
            deadline = self._slot_time(slot + self.future_steps)
        self.plan = ActionChunk(query.result[offset:], slot, deadline)
        self.query = None
        return True

    def adopt_at_time(self, now_ns: int) -> bool:
        """在当前时刻尝试接续；已做过映射的动作只能在下一槽重新选择。"""
        return self._adopt((now_ns - self._slot_time(0)) // self.dt_ns, now_ns)

    def window_end(self, now_ns: int) -> WindowEnd | None:
        plan = self.plan
        if plan is None:
            deadline = self.query.deadline_ns if self.query is not None else self._sync_handoff_deadline_ns
        elif self.mode == "async":
            limit = min(self.action_steps, len(plan.actions))
            if now_ns >= min(plan.deadline_ns, self._slot_time(plan.anchor_slot + limit)):
                return "async_starved"
            return None
        else:
            deadline = self._submit_by_ns(plan.deadline_ns)
        return "prediction_expired" if deadline is not None and now_ns >= deadline else None

    def select(self, now_ns: int) -> Decision:
        """为 advance 已接纳的槽选择动作，同时给出预取请求。"""
        if self.plan is None and self.query is None:
            return Decision(request=self._request())
        if self.async_slot_elapsed(now_ns):
            return Decision(window_end=self.window_end(now_ns))
        slot = self.last_slot
        if self.mode == "sync" and self.query is not None and now_ns >= self.next_step_ns:
            # 投影跨槽：现在接纳结果，当前实际槽由下次 advance 采样执行。
            self.adopt_at_time(now_ns)
            return Decision(window_end=self.window_end(now_ns))
        self._adopt(slot, now_ns)
        end = self.window_end(now_ns)
        if end is not None:
            return Decision(window_end=end)
        plan = self.plan
        if plan is None:
            return Decision()
        mode = self.mode
        index = slot - plan.anchor_slot if mode == "async" else plan.cursor
        limit = min(self.action_steps, len(plan.actions))
        if index >= limit:
            return Decision()  # RTC 已提交完整窗口，等待在途 prefix。
        request = None
        if self.query is None and mode != "sync" and index >= limit - self.prefetch_steps:
            if mode == "rtc":
                request = self._request(prefix=plan.actions[index:].copy())
            else:
                request = self._request(handoff=plan.anchor_slot + limit)
        submit_by_ns = self._submit_by_ns(plan.deadline_ns)
        arm_expires_ns = plan.deadline_ns
        if mode == "sync" and index == limit - 1:
            # 下一槽请求，再下一槽起可接纳。末目标只延续至该预测的原定上限。
            arm_expires_ns = self._slot_time(slot + 2 + self.future_steps)
        return Decision(selected=SelectedAction(plan.actions[index], submit_by_ns, arm_expires_ns), request=request)

    def commit(self, arm_expires_ns: int) -> None:
        """本槽选中的动作已完整提交；接续或清空后不能再确认旧动作。"""
        if self.mode == "async":
            return
        plan = cast(ActionChunk, self.plan)
        plan.cursor += 1
        if self.mode == "sync":
            self._sync_handoff_deadline_ns = None
            if plan.cursor == min(len(plan.actions), self.action_steps):
                self._sync_handoff_deadline_ns = arm_expires_ns
                self.plan = None
