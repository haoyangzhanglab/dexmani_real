"""按固定的试次时钟选择动作和预测窗口。时间均由调用方提供。"""

from dataclasses import dataclass
from typing import Literal, NamedTuple, cast

import numpy as np

from dexmani_real.config.deployment import ExecutionConfig

WindowEnd = Literal["handoff_missed", "prediction_expired"]


@dataclass(slots=True)
class PredictionRequest:
    """一次模型请求。slot 对应发起预测的观测，handoff_slot 是最早可切换的控制拍。"""

    slot: int
    handoff_slot: int
    deadline_ns: int
    request_cursor: int = 0
    prefix: np.ndarray | None = None
    delay_steps: int = 0
    reset_episode: bool = False
    rtc_guidance_cap: float = 0.0
    result: np.ndarray | None = None

    def resolve(self, actions: np.ndarray, finished_ns: int) -> None:
        """结果只能写回发起它的请求。断段后调度器已不再持有旧请求。"""
        if finished_ns < self.deadline_ns:
            self.result = actions


@dataclass(slots=True)
class ActionChunk:
    """actions[0] 已扣除交接时消耗的前缀。异步模式按时钟索引，其余模式按提交推进。"""

    actions: np.ndarray
    anchor_slot: int
    deadline_ns: int
    limit: int  # 实际执行步数上限；RTC 前缀仍使用完整的剩余动作。
    cursor: int = 0


class SelectedAction(NamedTuple):
    action: np.ndarray
    submit_by_ns: int
    arm_expires_ns: int


class ActionDecision(NamedTuple):
    selected: SelectedAction | None = None
    request: PredictionRequest | None = None
    window_end: WindowEnd | None = None


class ActionScheduler:
    def __init__(self, execution: ExecutionConfig, future_steps: int):
        # preflight 已解析 checkpoint 默认值。
        self.mode = execution.mode
        self.action_steps = cast(int, execution.action_steps)
        self.prefetch_steps = cast(int, execution.prefetch_steps)  # 仅 Async / RTC 使用
        self.future_steps = future_steps
        self.rtc_guidance_cap = execution.rtc_guidance_cap
        self.dt_ns = round(cast(float, execution.control_dt_s) * 1e9)
        self.started_ns: int | None = None
        self.last_slot = -1
        self.arm_expires_ns: int | None = None
        self.clear()

    def clear(self) -> None:
        """清空策略上下文，保留试次时钟和已发布臂目标的期限。"""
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

    def select(self, now_ns: int) -> ActionDecision:
        """选择本拍动作并登记要发起的预测。取消请求时由 clear 一并丢弃上下文。"""
        slot, mode = self.last_slot, self.mode
        if self.plan is None and self.pending is None:
            first = slot if mode == "async" else slot + 1
            deadline = self._slot_time(first + self.future_steps)
            # Sync 段间等待受末目标租期约束。恢复预测时 HOLD 可以独立续期。
            if mode == "sync" and not self.reset_episode:
                deadline = self.submit_by_ns(deadline)
            self.pending = PredictionRequest(slot, first, deadline, reset_episode=self.reset_episode)
            return ActionDecision(request=self.pending)
        # 投影跨拍时，Async 跳过本拍，Sync 可先接纳结果供下一拍使用。
        late_sync = mode == "sync" and self.pending is not None and now_ns >= self.next_step_ns
        if late_sync:
            self.adopt_at_time(now_ns)
        if late_sync or self.async_slot_elapsed(now_ns):
            return ActionDecision(window_end=self.window_end(now_ns))
        self._adopt(slot, now_ns)
        end = self.window_end(now_ns)
        plan = self.plan
        if end is not None or plan is None:
            return ActionDecision(window_end=end)
        index = slot - plan.anchor_slot if mode == "async" else plan.cursor
        if index >= plan.limit:
            return ActionDecision()  # RTC 已提交完整窗口，等待在途 prefix。
        request = None
        if self.pending is None and mode != "sync":
            request = self.pending = self._prefetch(plan, index, now_ns)
        submit_by_ns = self.submit_by_ns(plan.deadline_ns)
        arm_expires_ns = plan.deadline_ns
        if mode == "sync" and index == plan.limit - 1:
            # 下一槽请求，再下一槽起可接纳。末目标只延续至该预测的原定上限。
            arm_expires_ns = self._slot_time(slot + 2 + self.future_steps)
        return ActionDecision(SelectedAction(plan.actions[index], submit_by_ns, arm_expires_ns), request)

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
        return window_deadline_ns if self.arm_expires_ns is None else min(window_deadline_ns, self.arm_expires_ns)

    def arm_expired(self, now_ns: int) -> bool:
        return self.arm_expires_ns is not None and now_ns >= self.arm_expires_ns

    def _steps_left(self, deadline_ns: int, now_ns: int) -> int:
        # 到期前的最后一个完整槽留给交接，租期末尾的零头不可用。
        return self._slot_at(deadline_ns) - self._slot_at(now_ns) - 1

    def _rtc_steps_left(self, plan: ActionChunk, now_ns: int) -> int:
        """预取和交接共用同一预算。跳槽消耗时间，只有实际提交才消耗前缀。"""
        return min(plan.limit - plan.cursor, self._steps_left(plan.deadline_ns, now_ns))

    def _prefetch(self, plan: ActionChunk, index: int, now_ns: int) -> PredictionRequest | None:
        remaining = plan.limit - index if self.mode == "async" else self._rtc_steps_left(plan, now_ns)
        if remaining > self.prefetch_steps:
            return None
        slot = self.last_slot
        deadline = self._slot_time(slot + self.future_steps)
        if self.mode == "async":
            return PredictionRequest(slot, plan.anchor_slot + plan.limit, deadline)
        return PredictionRequest(
            slot,
            slot,
            deadline,
            request_cursor=index,
            prefix=plan.actions[index:].copy(),
            delay_steps=remaining,
            rtc_guidance_cap=self.rtc_guidance_cap,
        )

    def _adopt(self, slot: int, now_ns: int) -> bool:
        pending, plan = self.pending, self.plan
        if pending is None or pending.result is None or slot < pending.handoff_slot:
            return False
        if now_ns >= self.submit_by_ns(pending.deadline_ns) or (plan is not None and now_ns >= plan.deadline_ns):
            return False
        offset = 0
        if self.mode == "async":
            if plan is not None and self._slot_at(now_ns) > pending.handoff_slot:
                return False
            offset = slot - pending.slot
        elif self.mode == "rtc" and plan is not None:
            if self._rtc_steps_left(plan, now_ns) > 0:
                return False
            offset = plan.cursor - pending.request_cursor
        deadline = pending.deadline_ns
        # PolicyRuntime 保证完整的 future_steps，执行上限只需按剩余时间缩短。
        limit = self.action_steps
        if self.mode == "sync":
            deadline = self._slot_time(slot + self.future_steps)
        else:
            limit = min(limit, self._steps_left(deadline, now_ns))
            if limit <= 0:
                return False
        self.plan = ActionChunk(pending.result[offset:], slot, deadline, limit)
        self.pending = None
        self.reset_episode = False
        return True

    def adopt_at_time(self, now_ns: int) -> bool:
        """在当前时刻尝试接续；已做过映射的动作只能在下一槽重新选择。"""
        if self.plan is not None and self.next_step_ns + self.dt_ns > self.submit_by_ns(self.plan.deadline_ns):
            return False  # 本槽已无法提交，必须在旧目标到期前保持。
        return self._adopt(self._slot_at(now_ns), now_ns)

    def window_end(self, now_ns: int) -> WindowEnd | None:
        plan, pending = self.plan, self.pending
        if self.arm_expired(now_ns) or (plan is not None and now_ns >= plan.deadline_ns):
            return "prediction_expired"
        if self.mode == "sync":
            return "prediction_expired" if pending is not None and now_ns >= pending.deadline_ns else None
        if pending is not None and self._steps_left(pending.deadline_ns, now_ns) <= 0:
            return "prediction_expired"
        if plan is None:
            return None
        if self.mode == "async":  # 接纳时已将 limit 对齐到最晚交接槽。
            missed = now_ns >= self._slot_time(plan.anchor_slot + plan.limit)
        else:
            # RTC 用完前缀后只能等待，末目标的实际租期可能短于预测窗。
            deadline = self.submit_by_ns(plan.deadline_ns) if plan.cursor == plan.limit else plan.deadline_ns
            missed = self._steps_left(deadline, now_ns) <= 0
        return "handoff_missed" if missed else None
