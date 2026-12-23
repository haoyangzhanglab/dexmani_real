"""按固定的试次时钟选择动作和预测窗口。时间均由调用方提供。"""

from dataclasses import dataclass
from typing import Literal, NamedTuple, cast

import numpy as np

from dexmani_real.configs.deploy import ExecutionConfig
from dexmani_real.devices.commands import CommandStream
from dexmani_real.utils.timing import sampling_clock_ns

WindowEnd = Literal["handoff_missed", "prediction_expired"]


@dataclass(frozen=True, slots=True, eq=False)
class PredictionRequest:
    """一次预测的不可变参数。slot 为观测拍，handoff_slot 为最早可切换的控制拍。"""

    slot: int
    handoff_slot: int
    deadline_ns: int
    source_ns: int
    first_by_ns: int
    request_cursor: int = 0
    prefix: np.ndarray | None = None

    @property
    def delay_steps(self) -> int:
        return self.handoff_slot - self.slot if self.prefix is not None else 0


@dataclass(slots=True)
class ActionChunk:
    """保留模型原始窗口。stop 是执行上界（不含），其后仍可作为 RTC 引导。"""

    actions: np.ndarray
    request: PredictionRequest
    step_by_ns: int
    stop: int
    cursor: int

    @property
    def deadline_ns(self) -> int:
        return self.request.deadline_ns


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


class ActionScheduler:
    def __init__(
        self, execution: ExecutionConfig, future_steps: int, *, targets: CommandStream, submission_budget_ns: int
    ):
        self.mode = execution.mode
        # 同步可用当前拍，异步和 RTC 都为交接预留完整一拍。
        self.handoff_steps = 0 if self.mode == "sync" else 1
        assert execution.action_steps is not None
        self.action_steps, self.future_steps = execution.action_steps, future_steps
        self.prefetch_steps = execution.prefetch_steps or 0
        self.dt_ns = sampling_clock_ns(execution.control_hz)
        self.max_age_ns = round(execution.max_prediction_age_s * 1e9)
        self.submission_budget_ns = submission_budget_ns
        self.started_ns: int | None = None
        self.last_slot = -1
        self.targets = targets
        self.clear()

    def clear(self) -> None:
        """放弃当前动作与待接续窗口，保留试次时钟和实际目标期限。"""
        self.plan: ActionChunk | None = None
        self.pending: PredictionRequest | None = None
        self._prediction: np.ndarray | None = None

    @property
    def active(self) -> bool:
        return self.plan is not None or self.pending is not None

    def resolve(self, request: PredictionRequest, actions: np.ndarray) -> PredictionRequest | None:
        """取消后返回的预测不能覆盖新请求。时效以实际交接时刻为准。"""
        if request is not self.pending:
            return None
        if self.mode == "sync":
            # 同步没有交接或预取。窗口截止时间仍以请求拍为准。
            self.plan = ActionChunk(actions, request, request.first_by_ns, self.action_steps, 0)
            self.pending = None
        else:
            self._prediction = actions
        return request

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

    def select(self, now_ns: int, *, source_ns: int) -> ActionDecision:
        """新请求使用本拍来源时间。预取期间旧动作仍沿用原窗口的时限。"""
        if not self.active and now_ns < self.next_step_ns:
            request = self._request(now_ns, source_ns)
            return ActionDecision(request=request) if request else ActionDecision(window_end="prediction_expired")

        decision = self.select_ready(now_ns)
        if self.mode == "sync" or self.pending is not None or decision.selected is None:
            return decision
        request = self._request(now_ns, source_ns, decision.selected.action_index)
        return decision if request is None else decision._replace(request=request)

    def select_ready(self, now_ns: int) -> ActionDecision:
        """只接纳已有结果、检查窗口和取当前步，等待结束后不能再发起预测。"""
        slot, next_ns = self.last_slot, self.next_step_ns
        if now_ns >= next_ns:
            return ActionDecision(window_end=self.window_end(now_ns))
        if self.mode != "sync":
            self._adopt(now_ns)
        end = self.window_end(now_ns)
        plan = self.plan
        if end or plan is None:
            return ActionDecision(window_end=end)

        if self.mode == "sync":
            # 未提交的拍也消耗窗口时间，最后一个可用槽必须留出交接租期。
            plan.stop = min(plan.stop, plan.cursor + self._steps_left(plan.deadline_ns, slot))
        index = slot - plan.request.slot if self.mode == "async" else plan.cursor
        if index == plan.stop:
            return ActionDecision()  # RTC 已提交完整窗口，只等在途的预测。
        # 目标租期允许等待下一步，提交窗口则不能越过当前拍或本步的时效预算。
        expires = min(plan.deadline_ns, next_ns + self.max_age_ns)
        if self.mode == "sync" and index + 1 == plan.stop:
            # 补段用完首步预算时仍留一拍制动。只影响设备租期，不延长任何预测。
            expires = next_ns + min(self.max_age_ns, self.future_steps * self.dt_ns) + self.dt_ns
        prediction_by = min(plan.step_by_ns, plan.deadline_ns)
        selected = SelectedAction(plan.actions[index], prediction_by, expires, plan.request, index)
        return ActionDecision(selected)

    def commit(self) -> None:
        """只消费已完整提交的策略动作。Async 下标由时钟决定。"""
        assert self.plan is not None
        self.plan.step_by_ns += self.dt_ns
        if self.mode != "async":
            self.plan.cursor += 1
            if self.mode == "sync" and self.plan.cursor == self.plan.stop:
                self.plan = None

    def _steps_left(self, deadline_ns: int, slot: int) -> int:
        return self._slot_at(deadline_ns) - slot - self.handoff_steps

    def _rtc_steps_left(self, plan: ActionChunk, slot: int) -> int:
        """跳槽消耗时间，只有实际提交才消耗前缀。"""
        return min(plan.stop - plan.cursor, self._steps_left(plan.deadline_ns, slot))

    def _prediction_expired(self, now_ns: int) -> bool:
        """接纳预测和提交动作共用期限。异步和 RTC 还需留出一拍交接。"""
        if self.targets.expired(now_ns):
            return True
        if self.plan is not None and now_ns >= self.plan.deadline_ns:
            return True
        pending = self.pending
        return pending is not None and now_ns >= min(
            pending.deadline_ns - self.handoff_steps * self.dt_ns, pending.first_by_ns
        )

    def _request(self, now_ns: int, source_ns: int, index: int = 0) -> PredictionRequest | None:
        """首段与预取都按最早可执行拍判断来源时效。预取来不及时继续用旧段。"""
        slot, plan = self.last_slot, self.plan
        if plan is None:
            if self.targets.expired(now_ns):
                return None
            handoff = slot + self.handoff_steps
        else:
            remaining = plan.stop - index if self.mode == "async" else self._rtc_steps_left(plan, slot)
            if remaining > self.prefetch_steps:
                return None
            handoff = slot + remaining
        first_by = source_ns + self.max_age_ns
        if max(now_ns, self._slot_time(handoff)) + self.submission_budget_ns >= first_by:
            return None
        # Policy 只读前缀。提交只推进游标，不改写预测数组。
        prefix = plan.actions[index:] if plan is not None and self.mode == "rtc" else None
        self.pending = PredictionRequest(
            slot=slot,
            handoff_slot=handoff,
            deadline_ns=self._slot_time(slot + self.future_steps),
            source_ns=source_ns,
            first_by_ns=first_by,
            request_cursor=index if prefix is not None else 0,
            prefix=prefix,
        )
        return self.pending

    def _adopt(self, now_ns: int) -> bool:
        pending, plan = self.pending, self.plan
        if pending is None or self._prediction is None:
            return False
        slot = self._slot_at(now_ns)
        if slot < pending.handoff_slot or self._prediction_expired(now_ns):
            return False

        # Async 扣除经过的拍数，RTC 只扣除已完整提交的前缀。
        offset = 0
        if self.mode == "async":
            if plan is not None and slot > pending.handoff_slot:
                return False
            offset = slot - pending.slot
        elif plan is not None:
            if self._rtc_steps_left(plan, slot) > 0:
                return False
            offset = plan.cursor - pending.request_cursor

        # 晚接纳不延长预测窗。
        count = min(self.action_steps, self._steps_left(pending.deadline_ns, slot))
        self.plan = ActionChunk(self._prediction, pending, pending.first_by_ns, stop=offset + count, cursor=offset)
        self.pending = None
        self._prediction = None
        return True

    def adopt_at_time(self, now_ns: int) -> bool:
        """在当前时刻尝试接续；已做过映射的动作只能在下一槽重新选择。"""
        if self.plan is not None and self.next_step_ns + self.dt_ns > self.targets.limit(self.plan.deadline_ns):
            return False  # 本槽已无法提交，必须在旧目标到期前保持。
        return self._adopt(now_ns)

    def window_end(self, now_ns: int) -> WindowEnd | None:
        if self._prediction_expired(now_ns):
            return "prediction_expired"
        plan = self.plan
        # 旧动作的年龄只限制继续发送旧动作。RTC 耗尽前缀后仍可等有效的新预测。
        if plan is not None and plan.cursor < plan.stop and now_ns >= plan.step_by_ns:
            return "prediction_expired"
        if self.mode == "sync" or plan is None:
            return None
        if self.mode == "async":
            missed = self._slot_at(now_ns) - plan.request.slot >= plan.stop
        elif plan.cursor == plan.stop and self.pending is None:
            missed = True  # 没有可等待的预取结果，及时保持。
        else:
            # RTC 用完前缀后只能等待，末目标的实际租期可能短于预测窗。
            deadline = self.targets.limit(plan.deadline_ns) if plan.cursor == plan.stop else plan.deadline_ns
            missed = self._steps_left(deadline, self._slot_at(now_ns)) <= 0
        return "handoff_missed" if missed else None
