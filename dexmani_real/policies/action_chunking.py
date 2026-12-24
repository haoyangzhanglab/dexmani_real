"""按固定的试次时钟选择动作和预测窗口。时间均由调用方提供。"""

from dataclasses import dataclass
from typing import Literal, NamedTuple

import numpy as np

from dexmani_real.configs.deploy import ExecutionConfig
from dexmani_real.robots.commands import CommandStream
from dexmani_real.utils.timing import sampling_period_ns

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


class ActionChunkScheduler:
    """一轮只持有正在执行的动作块与至多一个待交接的预测。

    advance 按时钟跳拍，select 提出预测或选步，resolve 接收推理结果。
    只有设备完成联合提交才调用 commit。中断时 clear 不重置控制时钟。
    """

    def __init__(
        self, execution: ExecutionConfig, future_steps: int, *, targets: CommandStream, submission_budget_ns: int
    ):
        self.mode = execution.mode
        # 同步可用当前拍，异步和 RTC 都为交接预留完整一拍。
        self.handoff_steps = 0 if self.mode == "sync" else 1
        assert execution.action_steps is not None
        self.action_steps, self.future_steps = execution.action_steps, future_steps
        self.prefetch_steps = execution.prefetch_steps or 0
        self.dt_ns = sampling_period_ns(execution.control_hz)
        self.max_age_ns = round(execution.max_prediction_age_s * 1e9)
        self.submission_budget_ns = submission_budget_ns
        self.started_ns: int | None = None
        self.last_slot = -1
        self.targets = targets
        self.clear()

    def clear(self) -> None:
        """放弃当前动作与待接续窗口，保留试次时钟和实际目标期限。"""
        self._chunk: ActionChunk | None = None
        self.pending: PredictionRequest | None = None
        self._pending_actions: np.ndarray | None = None

    @property
    def active(self) -> bool:
        return self._chunk is not None or self.pending is not None

    def _slot_time(self, slot: int) -> int:
        assert self.started_ns is not None
        return self.started_ns + slot * self.dt_ns

    def _slot_at(self, now_ns: int) -> int:
        assert self.started_ns is not None
        return (now_ns - self.started_ns) // self.dt_ns

    @property
    def current_step_ns(self) -> int:
        return self._slot_time(self.last_slot)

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
        """首段没有可执行的动作。后续预取与执行可发生在同一拍，分别使用各自的来源时间。"""
        if not self.active and now_ns < self.next_step_ns:
            self.pending = self._make_request(now_ns, source_ns)
            if self.pending is None:
                return ActionDecision(window_end="prediction_expired")
            return ActionDecision(request=self.pending)

        decision = self.select_ready(now_ns)
        if self.mode == "sync" or self.pending is not None or decision.selected is None:
            return decision
        self.pending = self._make_request(now_ns, source_ns, decision.selected.action_index)
        return ActionDecision(selected=decision.selected, request=self.pending)

    def resolve(self, request: PredictionRequest, actions: np.ndarray) -> PredictionRequest | None:
        """取消后返回的预测不能覆盖新请求。时效以实际交接时刻为准。"""
        if request is not self.pending:
            return None
        if self.mode == "sync":
            # 同步没有交接或预取。窗口截止时间仍以请求拍为准。
            self._chunk = ActionChunk(actions, request, request.first_by_ns, self.action_steps, 0)
            self.pending = None
        else:
            self._pending_actions = actions
        return request

    def select_ready(self, now_ns: int) -> ActionDecision:
        """只接纳已有结果、检查窗口和取当前步，等待结束后不能再发起预测。"""
        slot, next_ns = self.last_slot, self.next_step_ns
        if now_ns >= next_ns:
            return ActionDecision(window_end=self.window_end(now_ns))
        if self.mode != "sync":
            self._adopt_prediction(now_ns)
        end = self.window_end(now_ns)
        chunk = self._chunk
        if end or chunk is None:
            return ActionDecision(window_end=end)

        if self.mode == "sync":
            # 未提交的拍也消耗窗口时间，最后一个可用槽必须留出交接租期。
            chunk.stop = min(chunk.stop, chunk.cursor + self._steps_left(chunk.deadline_ns, slot))
        index = slot - chunk.request.slot if self.mode == "async" else chunk.cursor
        if index == chunk.stop:
            return ActionDecision()  # RTC 已提交完整窗口，只等在途的预测。
        # 目标租期允许等待下一步，提交窗口则不能越过当前拍或本步的时效预算。
        expires = min(chunk.deadline_ns, next_ns + self.max_age_ns)
        if self.mode == "sync" and index + 1 == chunk.stop:
            # 补段用完首步预算时仍留一拍制动。只影响设备租期，不延长任何预测。
            expires = next_ns + min(self.max_age_ns, self.future_steps * self.dt_ns) + self.dt_ns
        prediction_by = min(chunk.step_deadline_ns, chunk.deadline_ns)
        selected = SelectedAction(chunk.actions[index], prediction_by, expires, chunk.request, index)
        return ActionDecision(selected)

    def commit(self) -> None:
        """只消费已完整提交的策略动作。Async 下标由时钟决定。"""
        assert self._chunk is not None
        self._chunk.step_deadline_ns += self.dt_ns
        if self.mode != "async":
            self._chunk.cursor += 1
            if self.mode == "sync" and self._chunk.cursor == self._chunk.stop:
                self._chunk = None

    def _steps_left(self, deadline_ns: int, slot: int) -> int:
        return self._slot_at(deadline_ns) - slot - self.handoff_steps

    def _rtc_steps_left(self, chunk: ActionChunk, slot: int) -> int:
        """跳槽消耗时间，只有实际提交才消耗前缀。"""
        return min(chunk.stop - chunk.cursor, self._steps_left(chunk.deadline_ns, slot))

    def _prediction_expired(self, now_ns: int) -> bool:
        """接纳预测和提交动作共用期限。异步和 RTC 还需留出一拍交接。"""
        if self.targets.expired(now_ns):
            return True
        if self._chunk is not None and now_ns >= self._chunk.deadline_ns:
            return True
        pending = self.pending
        return pending is not None and now_ns >= min(
            pending.deadline_ns - self.handoff_steps * self.dt_ns, pending.first_by_ns
        )

    def _make_request(self, now_ns: int, source_ns: int, index: int = 0) -> PredictionRequest | None:
        """首段与预取都按最早可执行拍判断来源时效。预取来不及时继续用旧段。"""
        slot, chunk = self.last_slot, self._chunk
        if chunk is None:
            if self.targets.expired(now_ns):
                return None
            handoff = slot + self.handoff_steps
        else:
            remaining = chunk.stop - index if self.mode == "async" else self._rtc_steps_left(chunk, slot)
            if remaining > self.prefetch_steps:
                return None
            handoff = slot + remaining
        first_by = source_ns + self.max_age_ns
        if max(now_ns, self._slot_time(handoff)) + self.submission_budget_ns >= first_by:
            return None
        # Policy 只读前缀。提交只推进游标，不改写预测数组。
        prefix = chunk.actions[index:] if chunk is not None and self.mode == "rtc" else None
        return PredictionRequest(
            slot=slot,
            handoff_slot=handoff,
            deadline_ns=self._slot_time(slot + self.future_steps),
            first_by_ns=first_by,
            prefix_start=index if prefix is not None else 0,
            prefix=prefix,
        )

    def _adopt_prediction(self, now_ns: int) -> bool:
        """预取结束不代表交接。先判定当前拍是否可以切换，再确定新窗口的可执行区间。"""
        pending, chunk = self.pending, self._chunk
        if pending is None or self._pending_actions is None:
            return False
        slot = self._slot_at(now_ns)
        if slot < pending.handoff_slot or self._prediction_expired(now_ns):
            return False

        # Async 扣除经过的拍数，RTC 只扣除已完整提交的前缀。
        offset = 0
        if self.mode == "async":
            if chunk is not None and slot > pending.handoff_slot:
                return False
            offset = slot - pending.slot
        elif chunk is not None:
            if self._rtc_steps_left(chunk, slot) > 0:
                return False
            offset = chunk.cursor - pending.prefix_start

        # 晚接纳不延长预测窗。
        count = min(self.action_steps, self._steps_left(pending.deadline_ns, slot))
        self._chunk = ActionChunk(
            self._pending_actions, pending, pending.first_by_ns, stop=offset + count, cursor=offset
        )
        self.pending = None
        self._pending_actions = None
        return True

    def adopt_at_time(self, now_ns: int) -> bool:
        """在当前时刻尝试接续；已做过映射的动作只能在下一槽重新选择。"""
        if self._chunk is not None and self.next_step_ns + self.dt_ns > self.targets.limit(self._chunk.deadline_ns):
            return False  # 本槽已无法提交，必须在旧目标到期前保持。
        return self._adopt_prediction(now_ns)

    def window_end(self, now_ns: int) -> WindowEnd | None:
        """本拍选步和真正提交之间可能跨过目标租期、来源年龄或交接时间。"""
        if self._prediction_expired(now_ns):
            return "prediction_expired"
        chunk = self._chunk
        # 旧动作的年龄只限制继续发送旧动作。RTC 耗尽前缀后仍可等有效的新预测。
        if chunk is not None and chunk.cursor < chunk.stop and now_ns >= chunk.step_deadline_ns:
            return "prediction_expired"
        if self.mode == "sync" or chunk is None:
            return None
        if self.mode == "async":
            missed = self._slot_at(now_ns) - chunk.request.slot >= chunk.stop
        elif chunk.cursor == chunk.stop and self.pending is None:
            missed = True  # 没有可等待的预取结果，及时保持。
        else:
            # RTC 用完前缀后只能等待，末目标的实际租期可能短于预测窗。
            deadline = self.targets.limit(chunk.deadline_ns) if chunk.cursor == chunk.stop else chunk.deadline_ns
            missed = self._steps_left(deadline, self._slot_at(now_ns)) <= 0
        return "handoff_missed" if missed else None
