import sys
import termios
import threading
from typing import Any
from dexmani_real.robots import commands
from dexmani_real.robots.authority import MotionAuthority
from dexmani_real.robots.homing import home_robot
from dexmani_real.robots.xarm7_xhand import XArm7XHand
from dexmani_real.ui.audio import play_wav
from dexmani_real.utils import logger, raise_cleanup_errors, require

class Keyboard:
    def __init__(self, motion: MotionAuthority, *, operation_keys: frozenset[str], bindings):
        self.events: list[str] = []
        self.accepting_starts = False
        self.held_keys: set[str] = set()
        self.condition = threading.Condition(threading.Lock())
        self.listener: Any = None
        self.motion, self.bindings = motion, bindings
        self.operation_keys = operation_keys  # 只拦截需要待命授权的键。同一个空格在标定中触发采样，在 VR 跟随中触发制动。
        self.active = False

    def _key(self, key, pressed):
        name = (getattr(key, "char", None) or getattr(key, "name", None) or "").lower()
        with self.condition:
            if not self.active or not name or pressed == (name in self.held_keys):
                return
            if not pressed:
                self.held_keys.remove(name)
                return
            self.held_keys.add(name)
            if name == "esc":
                self.motion.request_emergency_stop()
            elif name in self.operation_keys and not self.accepting_starts:
                return
            if callback := self.bindings.get(name):
                callback()
            self.events.append(name)
            self.condition.notify()

    def allow_start(self):
        with self.condition:
            self.accepting_starts = True

    def accept_operation(self) -> int | None:
        with self.condition:
            if not self.accepting_starts or any(event in self.bindings or event == "esc" for event in self.events):
                return None
            self.accepting_starts = False
            self.events = [event for event in self.events if event not in self.operation_keys]
            with self.motion.lock:
                return self.motion.cancel_epoch if self.motion.accepts_operations else None

    def start(self):
        from pynput import keyboard

        class Listener(keyboard.Listener):
            # Xorg 需要收到首个 RECORD 应答。关闭也必须走独立控制连接。
            def _handler(self, events):
                super()._handler(events)
                ready.set()

            def _stop_platform(self):
                if self._ready and self.is_alive():
                    self._display_stop.record_disable_context(self._context)
                    self._display_stop.flush()

            def _run(self):
                try:
                    super()._run()
                finally:
                    if owner.active:
                        owner.motion.request_emergency_stop()
                    ready.set()

        require(keyboard.Listener.__module__ == "pynput.keyboard._xorg", "需要 Linux Xorg 全局按键监听", RuntimeError)
        owner, ready = self, threading.Event()
        self.active = True
        self.listener = Listener(on_press=lambda k: self._key(k, True), on_release=lambda k: self._key(k, False))
        self.listener.start()
        require(ready.wait(2), "keyboard startup timeout", RuntimeError)
        self.check_health()

    def stop(self):
        with self.condition:
            self.active = False
            self.held_keys.clear()
        listener = self.listener
        if listener and listener.ident is not None:
            listener.stop()
            listener.join(timeout=0.25)
            require(not listener.is_alive(), "keyboard listener shutdown timeout", TimeoutError)
        if sys.stdin.isatty():
            termios.tcflush(sys.stdin, termios.TCIFLUSH)

    def poll(self, *, timeout: float) -> list[str]:
        if self.active:
            self.check_health()
        with self.condition:
            if timeout > 0:
                self.condition.wait_for(lambda: self.events or not self.active, timeout)
            events, self.events = self.events, []
            return events

    def check_health(self):
        if not self.active or not self.listener.is_alive():
            self.motion.request_emergency_stop()
            raise commands.RobotError("keyboard listener unavailable")

    def snapshot(self) -> frozenset[str]:
        with self.condition:
            return frozenset(self.held_keys)

class KeyboardSession:
    runtime: Any
    operation_keys: frozenset[str]
    stop_key = False

    def setup(self, termination_requested, bindings=None):
        require(not hasattr(self, "motion"), "session instances are single-use")
        motion = self.motion = MotionAuthority(termination_requested=termination_requested)
        self.epoch = motion.cancel_epoch
        if bindings is None:
            bindings = {"q": motion.request_quit}
            if self.stop_key:
                bindings["s"] = motion.request_stop
        self.keys = Keyboard(motion, bindings=bindings, operation_keys=self.operation_keys)
        self.robot = XArm7XHand(self.runtime.arm, self.runtime.hand, motion=motion, check_services=self.check_services)
        return motion

    def close_devices(self, sensors=None) -> list[tuple[str, BaseException]]:
        errors: list[tuple[str, BaseException]] = []
        motion = self.motion
        with motion.cleanup_stage(errors, "shutdown_stop"):
            motion.stop_signal.set()
        with motion.cleanup_stage(errors, "robot_close"):
            self.robot.close()
        with motion.cleanup_stage(errors, "keyboard_stop"):
            self.keys.stop()
        if sensors:
            with motion.cleanup_stage(errors, "sensor_shutdown"):
                sensors.shutdown(motion)
        return errors

    def run(self, termination_requested=None) -> int:
        motion = self.setup(termination_requested)
        try:
            self.keys.start()
            self.execute()
            self.robot.check_health()
        except commands.OperationCancelled:
            self.robot.check_health()
            if motion.operation_current(self.epoch):
                raise
        except KeyboardInterrupt:
            motion.request_emergency_stop()
            raise
        finally:
            raise_cleanup_errors("keyboard session", self.close_devices())
        return int(motion.estop_request)

    def check_services(self):
        self.motion.poll_termination()
        self.keys.check_health()

    def execute(self):
        raise NotImplementedError

def standby_operation(robot, epoch, poll_operator=None, audio=None, *, tactile=False) -> None:
    """待命时的回位与校准。过流故障交给会话退出处理。"""
    with robot.motion.lock:
        if not robot.motion.operation_current(epoch):
            return
        robot.motion.stop_signal.set()
    if robot.operation_cancelled(epoch, poll_operator):
        return
    try:
        if tactile:
            if robot.hand_config.enabled:
                logger.info("正在校准触觉，请保持五指无接触。可按 S 或 Esc 中断。")
                robot.calibrate_tactile(cancel_epoch=epoch, poll_operator=poll_operator)
            return
        if audio:
            audio.submit(play_wav, "即将回到初始姿态.wav")
        home_robot(robot, cancel_epoch=epoch, poll_operator=poll_operator)
        if audio:
            audio.submit(play_wav, "已经回到初始姿态.wav")
    except (commands.HomePathRejected, commands.FeedbackUnavailable, commands.HomeTimeout) as exc:
        robot.check_health()
        robot.motion.hand_safety.require_ready()
        logger.warning("操作未完成：%s", exc)
    except commands.OperationCancelled:
        if not robot.operation_cancelled(epoch):
            raise
    if poll_operator:
        poll_operator()
