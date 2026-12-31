"""机械臂 SDK 与伺服循环。原生调用阻塞时无法在此中断。"""

import fcntl
import os
import stat
import time
from collections.abc import Callable
from functools import partial
from pathlib import Path
from urllib.parse import quote
import numpy as np
from dexmani_real.kinematics.forward import XArm7Kinematics
from dexmani_real.kinematics.home_collision import LIFT_ANGLE_RAD, LIFT_XY_LIMIT_M, HomeTable, UnsafePath
from dexmani_real.kinematics.robot_model import PositionLimitError
from dexmani_real.robots.errors import CommandExpired, FeedbackUnavailable, HomePathRejected, HomeTimeout, OperationCancelled
from dexmani_real.robots.standstill import (
    HAND_HOLD_TOLERANCE_RAD,
    HOME_POSITION_TOLERANCE_RAD,
    STANDSTILL_DWELL_S,
    ArmStandstillTracker,
    within_standstill_speed,
)
from dexmani_real.robots.xarm7 import protocol
from dexmani_real.robots.xarm7.trajectory import ArmTrajectory, plan_home
from dexmani_real.robots.xarm7.xarm7 import XArm7
from dexmani_real.utils import configure_logging, logger, next_tick_ns, reject_if, require, require_value, sample_is_fresh

class XArm7Controller:
    def __init__(self, driver: XArm7, io, pipe, eef_bounds_m):
        self.fk = XArm7Kinematics()
        self.eef_bounds_m = eef_bounds_m
        self.driver = driver
        self.cfg = driver.cfg
        self.io = io
        self.pipe = pipe

        # 流式控制、停稳和 HOME 共用整数周期，避免时钟换算不一致。
        self.servo_period_ns = round(1e9 / self.cfg.servo_hz)
        self.feedback_period_ns = round(1e9 / self.cfg.feedback_hz)
        self.status = np.zeros(1, dtype=io.feedback.dtype)[0]
        self.stopped = ArmStandstillTracker(self.cfg)
        self.active = None
        self.reference: ArmTrajectory | None = None

    def cancelled(self):
        io = self.io
        return io.stop.is_set() or io.emergency.is_set() or io.closing.is_set()

    def check_lifecycle(self, *, deadline_ns, stage, timeout_error=TimeoutError):
        if self.pipe.poll():
            try:
                self.pipe.recv()
            except EOFError as exc:
                self.io.closing.set()
                raise OperationCancelled("parent pipe closed") from exc
            raise RuntimeError("overlapping arm lifecycle requests")

        reject_if(self.cancelled(), f"{stage} cancelled", OperationCancelled)
        now_ns = time.monotonic_ns()
        reject_if(now_ns >= deadline_ns, f"{stage} execution deadline expired", timeout_error)
        return now_ns

    def fault(self, reason):
        if isinstance(reason, KeyboardInterrupt):
            self.io.emergency.set()
        self.io.stop.set()
        if not self.io.fault.value:
            self.io.stop_observed_ns.value = 0
            self.io.fault.value = f"{type(reason).__name__}: {reason}".encode()[:1023]
        # 共享故障字段只传摘要，完整堆栈需留在设备进程。
        logger.error("arm controller failed", exc_info=reason)

    def read_feedback(self):
        # 用查询起点计时，避免 SDK 阻塞让旧样本显得更新。
        started_ns = time.monotonic_ns()
        qpos, qvel = self.driver.read()
        self.status["timestamp_ns"], self.status["qpos"], self.status["qvel"] = started_ns, qpos, qvel
        self.io.feedback.write(self.status)

    def require_feedback(self, now_ns: int, reason: str) -> int:
        sample_ns = int(self.status["timestamp_ns"])
        require(sample_is_fresh(sample_ns, self.cfg.feedback_max_age_s, now_ns), reason, FeedbackUnavailable)
        return sample_ns

    def check_measured_workspace(self):
        require(
            self.fk.in_workspace(self.status["qpos"], self.eef_bounds_m),
            "arm_feedback_outside_workspace",
            FeedbackUnavailable,
        )

    def wait_settled(
        self, check: Callable[[], int] | None,
        *, stage, deadline_ns, target=None, check_home=None,
    ):
        tracker = ArmStandstillTracker(self.cfg, target=target)
        wait = self.io.stop.wait if check is not None else time.sleep
        checked_time_ns = check or time.monotonic_ns

        while checked_time_ns() < deadline_ns:
            self.read_feedback()
            if (observed_ns := checked_time_ns()) >= deadline_ns:
                break

            sample_ns = self.require_feedback(observed_ns, f"{stage}: current arm feedback unavailable/stale")
            if check_home is not None:
                check_home()
            if tracker.observe(self.status, observed_ns=observed_ns, require_continuous=True):
                return

            # 按查询开始时刻限频，查询耗时既不拉长采样间隔，也不充作停稳时长。
            wait(max(0, min(sample_ns + self.feedback_period_ns, deadline_ns) - time.monotonic_ns()) / 1e9)
        raise TimeoutError(f"{stage}: measured position/velocity dwell not confirmed")

    def home(self, message):
        segment = message.home

        def guarded():
            now_ns = self.check_lifecycle(
                deadline_ns=message.deadline_ns,
                stage="HOME",
                timeout_error=HomeTimeout,
            )
            if (max_age_s := segment.hand_max_age_s) is not None:
                require(
                    sample_is_fresh(self.io.home_hand_stamp.value, max_age_s, now_ns),
                    "HOME hand feedback expired",
                    FeedbackUnavailable,
                )
            return now_ns

        guarded()
        # 首次加载网格可能耗时，须在准备伺服和获取起点之前完成。
        table = HomeTable(segment.plane, segment.clearance_m)
        lift = segment.lift_target is not None
        minimum_m = table.margin
        if lift:
            minimum_m = min(minimum_m, table.clearance(segment.start, segment.hand))

        self.driver.prepare_motion(check_abort=guarded, deadline_ns=message.deadline_ns)
        self.read_feedback()
        self.require_feedback(guarded(), "HOME start feedback stale")
        q, v = self.status["qpos"], self.status["qvel"]
        tolerance_rad = min(self.cfg.standstill_position_tolerance_rad, HOME_POSITION_TOLERANCE_RAD)
        if np.max(np.abs(q - segment.start)) > tolerance_rad or not within_standstill_speed(self.cfg, v):
            raise OperationCancelled("HOME start no longer matches the stationary planned start")

        # 停稳容差内的回跳也可能让指尖先向下运动。
        origin = self.fk.forward(q)
        hand_tolerance = HAND_HOLD_TOLERANCE_RAD if segment.hand_max_age_s is not None else 0.0
        try:
            motion = plan_home(self.cfg, q, v, guarded, lift_target=segment.lift_target)
            shape = table.check_path(
                self.fk, self.eef_bounds_m, motion, segment.hand, hand_tolerance, guarded, lift=lift,
            )
        except (UnsafePath, HomePathRejected, PositionLimitError) as exc:
            raise OperationCancelled(f"HOME path from measured start rejected: {exc}") from exc

        def check_measured():
            nonlocal minimum_m
            self.check_measured_workspace()
            clearance_m = shape.clearance(self.fk, self.status["qpos"])
            require(
                clearance_m > 0 and clearance_m >= minimum_m - 1e-10,
                "HOME measured table clearance", FeedbackUnavailable,
            )
            # 贴桌脱离时，下一帧净距不能低于这一帧，直至恢复正常余量。
            minimum_m = min(clearance_m, segment.clearance_m)

            if lift:
                pose = self.fk.data.oMf[self.fk.eef_frame_id]
                offset_m = np.linalg.norm(pose.translation[:2] - origin[:2, 3])
                angle_rad = np.linalg.norm(self.fk.pin.log3(pose.rotation @ origin[:3, :3].T))
                require(
                    offset_m <= LIFT_XY_LIMIT_M and angle_rad <= LIFT_ANGLE_RAD,
                    "HOME lift deviated", FeedbackUnavailable,
                )

        check_measured()
        remaining_s = (message.deadline_ns - guarded()) * 1e-9
        reject_if(
            motion.curve.duration + 2 * STANDSTILL_DWELL_S >= remaining_s,
            "HOME path exceeds remaining budget", HomeTimeout,
        )
        self._stream_home(motion.samples, guarded, check_measured)
        self.wait_settled(
            guarded,
            stage="arm HOME",
            deadline_ns=message.deadline_ns,
            target=motion.samples[-1],
            check_home=check_measured,
        )
        require(
            minimum_m >= segment.clearance_m - 1e-10,
            "HOME lift clearance not confirmed", FeedbackUnavailable,
        )

    def _stream_home(self, samples: np.ndarray, guarded: Callable[[], int], check_measured) -> None:
        """从实际准入时刻计下一个周期，迟到后不压缩相邻参考点的间隔。"""
        due_ns = time.monotonic_ns()
        # 起点样本已用于规划。首点准入仍检查时效，之后按原采样时间续读。
        feedback_due_ns = max(due_ns + self.servo_period_ns, int(self.status["timestamp_ns"]) + self.feedback_period_ns)
        max_lag_ns = self.servo_period_ns * 4 // 5

        def check_point() -> int:
            now_ns = guarded()
            reject_if(now_ns - due_ns > max_lag_ns, "HOME servo schedule late; no catch-up", HomeTimeout)
            self.require_feedback(now_ns, "HOME arm feedback stale")
            return now_ns

        for q_ref in samples:
            self.io.stop.wait(max(0, due_ns - time.monotonic_ns()) / 1e9)

            if guarded() >= feedback_due_ns:
                self.read_feedback()
                check_measured()
                feedback_due_ns = int(self.status["timestamp_ns"]) + self.feedback_period_ns

            sent_ns = self.driver.servo(q_ref, check_submission=check_point)
            assert sent_ns is not None
            reject_if(
                guarded() - due_ns > max_lag_ns,
                "HOME servo call exceeded schedule budget", HomeTimeout,
            )
            due_ns = sent_ns + self.servo_period_ns

    def stop(self):
        self.io.stop.set()
        self.active = self.reference = None
        self.stopped.reset()
        self.io.stop_observed_ns.value = 0
        try:
            self.driver.stop()
        except BaseException as exc:  # noqa: BLE001 — 停止失败独立于运动故障锁存。
            self.stop_failure("SDK stop failed", exc)
        finally:
            self.io.sdk_stop_handled.set()

    def stop_failure(self, stage, error):
        if isinstance(error, KeyboardInterrupt):
            self.io.emergency.set()
        self.io.stop_error.value = f"xArm {stage}: {type(error).__name__}: {error}".encode()[:1023]
        self.io.closing.set()

    def operation(self, message: protocol.ArmRequest):
        io = self.io
        deadline_ns = message.deadline_ns
        io.stop_reason.value, io.stop_observed_ns.value = b"", 0
        io.sdk_stop_handled.clear()

        try:
            if message.home is not None:
                self.home(message)
                self.stop()
            else:
                check = partial(self.check_lifecycle, deadline_ns=deadline_ns, stage="prepare")
                self.driver.prepare_motion(check_abort=check, deadline_ns=deadline_ns)

                settle_by_ns = min(deadline_ns, time.monotonic_ns() + int(protocol.READY_TIMEOUT_S * 1e9))
                check_settling = partial(
                    self.check_lifecycle,
                    deadline_ns=settle_by_ns,
                    stage="prepare standstill",
                )
                self.wait_settled(check_settling, stage="arm standstill", deadline_ns=settle_by_ns)
                check()
                self.reference = ArmTrajectory(self.cfg, self.status["qpos"], self.status["qvel"])
        except OperationCancelled as exc:
            self.stop()
            self.pipe.send(exc)
        else:
            self.pipe.send(None)

    def _propose_servo(self, reference: ArmTrajectory, goal) -> np.ndarray:
        if self.active is None:
            qpos, qvel = self.status["qpos"], self.status["qvel"]
            require(
                within_standstill_speed(self.cfg, qvel),
                "arm moved after standstill preparation", RuntimeError,
            )
            reference.set_start(qpos, qvel)

        # 工作区越界不能阻止制动。
        if goal["hold"]:
            return reference.propose(None)

        q_ref = reference.propose(goal["q_goal"])
        self.check_measured_workspace()
        require(
            self.fk.in_workspace(q_ref, self.eef_bounds_m),
            "servo_outside_workspace", FeedbackUnavailable,
        )
        return q_ref

    def tick(self) -> int | None:
        if self.cancelled():
            return None

        # 先取新目标再判时效，避免旧目标到期误停。
        new_goal, first_take = self.io.take_goal(self.active)
        goal = new_goal if new_goal is not None else self.active
        if goal is None:
            return None

        def check_goal(now_ns: int) -> int:
            reject_if(now_ns >= goal["expires_ns"], "command_expired", CommandExpired)
            self.require_feedback(now_ns, "arm_feedback_expired")
            return now_ns

        # 轨迹生成期间指令或反馈可能过期，进入 SDK 前用准入时刻复核。
        def admit() -> int | None:
            reject_if(self.cancelled(), "cancelled", OperationCancelled)
            admitted_ns = self.io.admit_servo(goal["command_id"])
            return check_goal(admitted_ns) if admitted_ns is not None else None

        # 同一目标会持续多个伺服周期，只记录第一次下发。
        receipt = None if new_goal is None else {
            "command_id": goal["command_id"],
            "arm_taken_ns": goal["taken_ns"],
            "servo_started_ns": 0,
            "servo_returned_ns": 0,
            "servo_ok": False,
        }

        try:
            check_goal(time.monotonic_ns())
            reference = require_value(self.reference, "arm streaming has not been prepared", RuntimeError)
            q_ref = self._propose_servo(reference, goal)

            sent_ns = self.driver.servo(q_ref, check_submission=admit, receipt=receipt)
            if sent_ns is not None:
                reference.commit(q_ref)
                self.active = goal
            return sent_ns

        except OperationCancelled as exc:
            logger.warning("arm stopped: %s", exc)
            if isinstance(exc, (CommandExpired, FeedbackUnavailable)):
                self.io.stop_reason.value = str(exc).encode()
            self.active = self.reference = None
            self.io.stop.set()
            return None

        finally:
            # 锁忙只保留首次取走的证据。实际进入 SDK 后即使异常也要补写结果。
            if receipt is not None and (first_take or receipt["servo_started_ns"]):
                self.io.results.write(**receipt)

    def _serve(self):
        servo_due_ns = time.monotonic_ns() + self.servo_period_ns
        feedback_due_ns = time.monotonic_ns() + self.feedback_period_ns

        while not self.io.closing.is_set():
            if self.io.stop.is_set() and not self.io.sdk_stop_handled.is_set():
                self.stop()
                continue

            if self.pipe.poll():
                try:
                    message = self.pipe.recv()
                except EOFError:
                    self.io.closing.set()
                    break
                self.operation(message)
                servo_due_ns = time.monotonic_ns() + self.servo_period_ns
                feedback_due_ns = time.monotonic_ns()
                continue

            # 两个周期同时到期时，伺服准入需要最新实测。
            if time.monotonic_ns() >= feedback_due_ns:
                self.read_feedback()
                if self.io.sdk_stop_handled.is_set() and self.io.stop.is_set():
                    # 停止后移动或断流都会使之前的停稳证据失效。
                    now_ns = time.monotonic_ns()
                    sample_ns = self.require_feedback(now_ns, "stale stop feedback")
                    self.io.stop_observed_ns.value = (
                        sample_ns if self.stopped.observe(self.status, observed_ns=now_ns) else 0
                    )
                feedback_due_ns = next_tick_ns(feedback_due_ns, self.feedback_period_ns, time.monotonic_ns())

            if time.monotonic_ns() >= servo_due_ns:
                sent_ns = self.tick()
                # 以本拍准入时刻为基准，不追赶已错过的计划拍次。
                servo_due_ns = (sent_ns if sent_ns is not None else time.monotonic_ns()) + self.servo_period_ns

            # 停止可中断等待，目标仅在计划的伺服时刻生效。
            delay_s = max(0, min(servo_due_ns, feedback_due_ns) - time.monotonic_ns()) / 1e9
            (self.pipe.poll if self.io.sdk_stop_handled.is_set() else self.io.stop.wait)(delay_s)

    def run(self, startup_deadline_ns):
        try:
            check_startup = partial(self.check_lifecycle, deadline_ns=startup_deadline_ns, stage="startup")
            check_startup()
            self.io.device_claimed.set()
            self.driver.connect(check_abort=check_startup)
            self.read_feedback()
            check_startup()
            self.io.ready.set()

            self._serve()
        except OperationCancelled as exc:
            self.io.stop.set()
            logger.warning("arm operation ended: %s", exc)
        except BaseException as exc:  # noqa: BLE001
            # 异常退出也须通知主进程并执行停机。
            self.fault(exc)
        finally:
            self.io.closing.set()
            if self.io.device_claimed.is_set():
                if not self.io.sdk_stop_handled.is_set():
                    self.stop()

                if not self.io.stop_error.value and not self.io.standstill_confirmed(self.cfg):
                    try:
                        deadline_ns = time.monotonic_ns() + int(protocol.EXECUTOR_TIMEOUT_S * 1e9)
                        self.wait_settled(None, stage="arm stop", deadline_ns=deadline_ns)
                        self.io.stop_observed_ns.value = int(self.status["timestamp_ns"])
                    except BaseException as exc:  # noqa: BLE001 — 仍须断开设备。
                        self.stop_failure("physical stop unconfirmed", exc)

                try:
                    self.driver.close()
                except BaseException as exc:  # noqa: BLE001 — 保留独立的 SDK 断开错误。
                    if isinstance(exc, KeyboardInterrupt):
                        self.io.emergency.set()
                    self.io.disconnect_error.value = f"{type(exc).__name__}: {exc}".encode()[:1023]

            self.pipe.close()

def run_arm(cfg, io, eef_bounds_m, startup_deadline_ns, pipe):
    configure_logging()
    controller = XArm7Controller(XArm7(cfg), io, pipe, eef_bounds_m)
    try:
        uid = os.getuid()
        lock_dir = Path(f"/tmp/dexmani_real-xarm7-{uid}")
        lock_dir.mkdir(mode=0o700, exist_ok=True)
        info = lock_dir.lstat()
        private = stat.S_ISDIR(info.st_mode) and info.st_uid == uid and not info.st_mode & 0o077
        require(
            private,
            f"xArm requires a private lock directory owned by uid {uid}: {lock_dir}",
            RuntimeError,
        )

        # 保留锁文件，让并发启动的进程锁定同一 inode。
        with (lock_dir / (quote(cfg.ip.strip(), safe="") + ".lock")).open("a") as lock:
            try:
                fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError:
                raise RuntimeError(
                    f"xArm at {cfg.ip} is already owned by another local DexMani session"
                ) from None
            controller.run(startup_deadline_ns)
    except BaseException as exc:  # noqa: BLE001
        # 启动失败时控制循环尚未接管错误上报。
        controller.fault(exc)
        io.closing.set()
        pipe.close()
