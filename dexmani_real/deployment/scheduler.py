"""按固定的试次时钟选择动作和预测窗口。时间均由调用方提供。"""

from dataclasses import dataclass
from typing import Literal, cast

import numpy as np

from dexmani_real.config.deployment import ExecutionConfig

WindowEnd = Literal["handoff_missed", "prediction_expired"]


@dataclass
class Prediction:
    slot: int
    handoff_slot: int
    deadline_ns: int
    request_cursor: int = 0
    prefix: np.ndarray | None = None
    delay_steps: int = 0
    result: np.ndarray | None = None


@dataclass
class ActionChunk:
    actions: np.ndarray
    anchor_slot: int
    deadline_ns: int
    limit: int  # 实际执行步数上限；RTC 前缀仍使用完整的剩余动作。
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
        self.arm_expires_ns: int | None = None
        self.clear()

    def clear(self) -> None:
        """清空策略上下文，保留试次时钟和已发布臂目标的期限。"""
        self.plan: ActionChunk | None = None
        self.query: Prediction | None = None
        self.reset_pending = True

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

    def receive(self, actions: np.ndarray, finished_ns: int) -> None:
        if self.query is not None and finished_ns < self.query.deadline_ns:
            self.query.result = actions

    def select(self, now_ns: int) -> Decision:
        """为 advance 已接纳的槽选择动作，同时给出预取请求。"""
        slot, mode = self.last_slot, self.mode
        if self.plan is None and self.query is None:
            first = slot if mode == "async" else slot + 1
            deadline = self._slot_time(first + self.future_steps)
            # Sync 段间等待受末目标租期约束。恢复预测时 HOLD 可以独立续期。
            if mode == "sync" and not self.reset_pending:
                deadline = self.submit_by_ns(deadline)
            return Decision(request=Prediction(slot, first, deadline))
        if self.async_slot_elapsed(now_ns):
            return Decision(window_end=self.window_end(now_ns))
        if mode == "sync" and self.query is not None and now_ns >= self.next_step_ns:
            # 投影跨槽：现在接纳结果，当前实际槽由下次 advance 采样执行。
            self.adopt_at_time(now_ns)
            return Decision(window_end=self.window_end(now_ns))
        self._adopt(slot, now_ns)
        end = self.window_end(now_ns)
        plan = self.plan
        if end is not None or plan is None:
            return Decision(window_end=end)
        index = slot - plan.anchor_slot if mode == "async" else plan.cursor
        if index >= plan.limit:
            return Decision()  # RTC 已提交完整窗口，等待在途 prefix。
        request = self._prefetch(plan, index, now_ns) if self.query is None and mode != "sync" else None
        submit_by_ns = self.submit_by_ns(plan.deadline_ns)
        arm_expires_ns = plan.deadline_ns
        if mode == "sync" and index == plan.limit - 1:
            # 下一槽请求，再下一槽起可接纳。末目标只延续至该预测的原定上限。
            arm_expires_ns = self._slot_time(slot + 2 + self.future_steps)
        return Decision(selected=SelectedAction(plan.actions[index], submit_by_ns, arm_expires_ns), request=request)

    def commit(self, arm_expires_ns: int, *, policy: bool = True) -> None:
        """完整提交后才更新臂目标期限。保持和人工动作不消耗策略前缀。"""
        self.arm_expires_ns = arm_expires_ns
        if not policy or self.mode == "async":
            return
        plan = cast(ActionChunk, self.plan)
        plan.cursor += 1
        if self.mode == "sync" and plan.cursor == plan.limit:
            self.plan = None

    def submit_by_ns(self, window_deadline_ns: int) -> int:
        if self.arm_expires_ns is None:
            return window_deadline_ns
        return min(window_deadline_ns, self.arm_expires_ns)

    def arm_expired(self, now_ns: int) -> bool:
        return self.arm_expires_ns is not None and now_ns >= self.arm_expires_ns

    def _steps_left(self, deadline_ns: int, now_ns: int) -> int:
        # 到期前的最后一个完整槽留给交接，租期末尾的零头不可用。
        return self._slot_at(deadline_ns) - self._slot_at(now_ns) - 1

    def _rtc_steps_left(self, plan: ActionChunk, now_ns: int) -> int:
        """预取和交接共用同一预算。跳槽消耗时间，只有实际提交才消耗前缀。"""
        return min(plan.limit - plan.cursor, self._steps_left(plan.deadline_ns, now_ns))

    def _prefetch(self, plan: ActionChunk, index: int, now_ns: int) -> Prediction | None:
        remaining = plan.limit - index if self.mode == "async" else self._rtc_steps_left(plan, now_ns)
        if remaining > self.prefetch_steps:
            return None
        slot = self.last_slot
        deadline = self._slot_time(slot + self.future_steps)
        if self.mode == "async":
            return Prediction(slot, plan.anchor_slot + plan.limit, deadline)
        return Prediction(
            slot, slot, deadline, request_cursor=index, prefix=plan.actions[index:].copy(), delay_steps=remaining
        )

    def _adopt(self, slot: int, now_ns: int) -> bool:
        query = self.query
        if (
            query is None
            or query.result is None
            or slot < query.handoff_slot
            or now_ns >= self.submit_by_ns(query.deadline_ns)
            or (self.plan is not None and now_ns >= self.plan.deadline_ns)
        ):
            return False
        offset = 0
        if self.mode == "async":
            if self.plan is not None and now_ns >= self._slot_time(query.handoff_slot + 1):
                return False
            offset = slot - query.slot
        elif self.mode == "rtc" and self.plan is not None:
            plan = self.plan
            if self._rtc_steps_left(plan, now_ns) > 0:
                return False
            offset = plan.cursor - query.request_cursor
        deadline = query.deadline_ns
        # PolicyRuntime 保证完整的 future_steps，执行上限只需按剩余时间缩短。
        limit = self.action_steps
        if self.mode == "sync":
            deadline = self._slot_time(slot + self.future_steps)
        else:
            limit = min(limit, self._steps_left(deadline, now_ns))
            if limit <= 0:
                return False
        self.plan = ActionChunk(query.result[offset:], slot, deadline, limit)
        self.query = None
        self.reset_pending = False
        return True

    def adopt_at_time(self, now_ns: int) -> bool:
        """在当前时刻尝试接续；已做过映射的动作只能在下一槽重新选择。"""
        if self.plan is not None and self.next_step_ns + self.dt_ns > self.submit_by_ns(self.plan.deadline_ns):
            return False  # 本槽已无法提交，必须在旧目标到期前保持。
        return self._adopt(self._slot_at(now_ns), now_ns)

    def window_end(self, now_ns: int) -> WindowEnd | None:
        if self.arm_expired(now_ns):
            return "prediction_expired"
        plan = self.plan
        if self.mode == "sync":
            window = plan or self.query
            return "prediction_expired" if window is not None and now_ns >= window.deadline_ns else None
        if self.query is not None and self._steps_left(self.query.deadline_ns, now_ns) <= 0:
            return "prediction_expired"
        if plan is None:
            return None
        if now_ns >= plan.deadline_ns:
            return "prediction_expired"
        if self.mode == "async":  # 接纳时已将 limit 对齐到最晚交接槽。
            missed = now_ns >= self._slot_time(plan.anchor_slot + plan.limit)
        else:
            # RTC 用完前缀后只能等待，末目标的实际租期可能短于预测窗。
            deadline = self.submit_by_ns(plan.deadline_ns) if plan.cursor == plan.limit else plan.deadline_ns
            missed = self._steps_left(deadline, now_ns) <= 0
        return "handoff_missed" if missed else None
