"""按固定的试次时钟选择动作和预测窗口。时间均由调用方提供。"""

from dataclasses import dataclass
from typing import Literal, NamedTuple, cast

import numpy as np

from dexmani_real.config.deployment import ExecutionConfig
from dexmani_real.robot.commands import TargetDeadline

WindowEnd = Literal["handoff_missed", "prediction_expired"]


@dataclass(slots=True)
class PredictionRequest:
    """一次模型请求。slot 对应发起预测的观测，handoff_slot 是最早可切换的控制拍。"""

    slot: int
    handoff_slot: int
    deadline_ns: int
    observation_ns: int
    request_cursor: int = 0
    prefix: np.ndarray | None = None
    delay_steps: int = 0
    reset_episode: bool = False
    rtc_guidance_cap: float = 0.0
    result: np.ndarray | None = None

    def resolve(self, actions: np.ndarray, finished_ns: int, *, discarded: bool = False) -> bool:
        """返回是否准时完成。作废的请求仍受原期限约束，但不再接收动作。"""
        if finished_ns >= self.deadline_ns:
            return False
        if not discarded:
            self.result = actions
        return True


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
        self.prefetch_steps = cast(int, execution.prefetch_steps)  # 仅 Async / RTC 使用
        self.future_steps = future_steps
        self.rtc_guidance_cap = execution.rtc_guidance_cap
        self.dt_ns = round(cast(float, execution.control_dt_s) * 1e9)
        self.started_ns: int | None = None
        self.last_slot = -1
        self.target_deadline = target_deadline
        self.clear()

    def clear(self) -> None:
        """清空策略上下文，保留试次时钟。"""
        self.plan: ActionChunk | None = None
        self.pending: PredictionRequest | None = None
        self.reset_episode = True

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
        if self.mode == "sync":
            return self._sync(now_ns, observation_ns)
        return self._stream(now_ns, observation_ns)

    def _sync(self, now_ns: int, observation_ns: int) -> ActionDecision:
        """空段发一次请求，等待结果，按完整提交次数依次取用。"""
        slot = self.last_slot
        if self.plan is None:
            if self.pending is None:
                deadline = self._slot_time(slot + 1 + self.future_steps)
                if not self.reset_episode:  # 段间等待不能超出上一目标期限。
                    deadline = self.target_deadline.limit(deadline)
                self.pending = PredictionRequest(
                    slot, slot + 1, deadline, observation_ns, reset_episode=self.reset_episode
                )
                return ActionDecision(request=self.pending)
            if now_ns >= self.next_step_ns:
                # 观测处理已跨拍。本次只接纳，留给下一拍重新选取。
                self.adopt_at_time(now_ns)
                return ActionDecision(window_end=self.window_end(now_ns))
            self._adopt(slot, now_ns)

        plan = self.plan
        end = self.window_end(now_ns)
        if end or plan is None:
            return ActionDecision(window_end=end)
        expires = plan.deadline_ns
        if plan.cursor + 1 == plan.stop:
            # 下一拍补段，再下一拍起可接纳，末目标只延续到该请求的原定上限。
            expires = self._slot_time(slot + 2 + self.future_steps)
        return ActionDecision(self._select(plan, plan.cursor, expires))

    def _select(self, plan: ActionChunk, index: int, expires: int) -> SelectedAction:
        return SelectedAction(
            plan.actions[index], self.target_deadline.limit(plan.deadline_ns), expires, plan.observation_ns
        )

    def commit(self) -> None:
        """只消费已完整提交的策略动作。Async 下标由时钟决定。"""
        if self.mode == "async":
            return
        plan = cast(ActionChunk, self.plan)
        plan.cursor += 1
        if self.mode == "sync" and plan.cursor == plan.stop:
            self.plan = None

    def _steps_left(self, deadline_ns: int, now_ns: int) -> int:
        # 到期前的最后一个完整槽留给交接，租期末尾的零头不可用。
        return self._slot_at(deadline_ns) - self._slot_at(now_ns) - 1

    def _rtc_steps_left(self, plan: ActionChunk, now_ns: int) -> int:
        """跳槽消耗时间，只有实际提交才消耗前缀。"""
        return min(plan.stop - plan.cursor, self._steps_left(plan.deadline_ns, now_ns))

    def _stream(self, now_ns: int, observation_ns: int) -> ActionDecision:
        slot = self.last_slot
        if self.plan is None and self.pending is None:
            first = slot if self.mode == "async" else slot + 1
            self.pending = PredictionRequest(
                slot, first, self._slot_time(first + self.future_steps), observation_ns, reset_episode=True
            )
            return ActionDecision(request=self.pending)
        if self.async_slot_elapsed(now_ns):
            return ActionDecision(window_end=self.window_end(now_ns))
        self._adopt(slot, now_ns)
        plan = self.plan
        end = self.window_end(now_ns)
        if end or plan is None:
            return ActionDecision(window_end=end)

        request = None
        if self.mode == "async":
            index = slot - plan.request_slot
            if self.pending is None and plan.stop - index <= self.prefetch_steps:
                handoff = plan.request_slot + plan.stop
                request = PredictionRequest(slot, handoff, self._slot_time(slot + self.future_steps), observation_ns)
        else:
            index = plan.cursor
            if index == plan.stop:
                return ActionDecision()  # 已提交完整窗口，只等在途的 RTC 结果。
            remaining = self._rtc_steps_left(plan, now_ns)
            if self.pending is None and remaining <= self.prefetch_steps:
                request = PredictionRequest(
                    slot,
                    slot,
                    self._slot_time(slot + self.future_steps),
                    observation_ns,
                    request_cursor=index,
                    prefix=plan.actions[index:].copy(),
                    delay_steps=remaining,
                    rtc_guidance_cap=self.rtc_guidance_cap,
                )
        if request is not None:
            self.pending = request
        return ActionDecision(self._select(plan, index, plan.deadline_ns), request)

    def _adopt(self, slot: int, now_ns: int) -> bool:
        pending, plan = self.pending, self.plan
        if pending is None or pending.result is None or slot < pending.handoff_slot:
            return False
        if now_ns >= self.target_deadline.limit(pending.deadline_ns) or (
            plan is not None and now_ns >= plan.deadline_ns
        ):
            return False

        if self.mode == "sync":
            deadline = self._slot_time(slot + self.future_steps)
            offset, count = 0, self.action_steps
        else:
            deadline = pending.deadline_ns
            count = min(self.action_steps, self._steps_left(deadline, now_ns))
            if count <= 0:
                return False
            if self.mode == "async":
                if plan is not None and self._slot_at(now_ns) > pending.handoff_slot:
                    return False
                offset = slot - pending.slot
            else:
                if plan is not None and self._rtc_steps_left(plan, now_ns) > 0:
                    return False
                offset = plan.cursor - pending.request_cursor if plan is not None else 0
        self.plan = ActionChunk(
            actions=pending.result,
            request_slot=pending.slot,
            observation_ns=pending.observation_ns,
            deadline_ns=deadline,
            stop=offset + count,
            cursor=offset,
        )
        self.pending = None
        self.reset_episode = False
        return True

    def adopt_at_time(self, now_ns: int) -> bool:
        """在当前时刻尝试接续；已做过映射的动作只能在下一槽重新选择。"""
        if self.plan is not None and self.next_step_ns + self.dt_ns > self.target_deadline.limit(self.plan.deadline_ns):
            return False  # 本槽已无法提交，必须在旧目标到期前保持。
        return self._adopt(self._slot_at(now_ns), now_ns)

    def window_end(self, now_ns: int) -> WindowEnd | None:
        plan, pending = self.plan, self.pending
        if self.target_deadline.expired(now_ns) or (plan is not None and now_ns >= plan.deadline_ns):
            return "prediction_expired"
        if self.mode == "sync":
            return "prediction_expired" if pending is not None and now_ns >= pending.deadline_ns else None
        if pending is not None and self._steps_left(pending.deadline_ns, now_ns) <= 0:
            return "prediction_expired"
        if plan is None:
            return None
        if self.mode == "async":  # 接纳时已将 stop 对齐到最晚交接槽。
            missed = now_ns >= self._slot_time(plan.request_slot + plan.stop)
        else:
            # RTC 用完前缀后只能等待，末目标的实际租期可能短于预测窗。
            deadline = self.target_deadline.limit(plan.deadline_ns) if plan.cursor == plan.stop else plan.deadline_ns
            missed = self._steps_left(deadline, now_ns) <= 0
        return "handoff_missed" if missed else None
