"""全局按键事件与持续按键快照。"""

from __future__ import annotations

import logging
import sys
import termios
import threading
from collections import deque
from typing import Any

from dexmani_real.robot.authority import MotionAuthority
from dexmani_real.robot.commands import RobotError

logger = logging.getLogger(__name__)

LISTENER_START_TIMEOUT_S = 2.0
LISTENER_STOP_TIMEOUT_S = 0.25
JOG_KEY_PAIRS = (
    ("w", "s"), ("d", "a"), ("up", "down"),
    ("left", "right"), ("i", "k"), ("j", "l"),
)
JOG_MOTION_KEYS = frozenset(key for pair in JOG_KEY_PAIRS for key in pair)
OPERATION_KEYS = frozenset({"b", "h", "r", "t", "space", "enter", "backspace", "x"})
TERMINAL_KEY_PRIORITY = (
    "esc",
    "q",
    "d",
    "s",
    "c",
)
TERMINAL_KEYS = frozenset(TERMINAL_KEY_PRIORITY)


def suppress_terminal_echo():
    if not sys.stdin.isatty():
        return None
    saved = termios.tcgetattr(sys.stdin.fileno())
    changed = saved.copy()
    changed[3] &= ~(termios.ECHO | termios.ECHONL)
    termios.tcsetattr(sys.stdin.fileno(), termios.TCSADRAIN, changed)
    return saved


def restore_terminal_echo(saved):
    if saved is not None:
        # 丢弃全局监听期间留在终端行缓冲中的输入。
        termios.tcsetattr(sys.stdin.fileno(), termios.TCSAFLUSH, saved)


class Keyboard:
    def __init__(self, motion: MotionAuthority, *, bindings=None, timing=None):
        self.events: deque[str] = deque()
        self.accepting_starts = False
        self.held_keys: set[str] = set()
        self.condition = threading.Condition(threading.Lock())
        self.listener: Any = None
        self.active = False
        self._emergency_event_sent = False
        self.motion = motion
        self.bindings = dict(bindings or {})
        self.saved_termios = None
        self.timing = timing

    def latch_emergency_stop(self):
        with self.condition:
            if not self.active or self._emergency_event_sent:
                return
            self._emergency_event_sent = True
            try:
                self.motion.request_emergency_stop()
            finally:
                self.events.append("esc")
                self.condition.notify()

    def handle_key(self, name: str, pressed: bool):
        if name == "esc" and pressed:
            self.latch_emergency_stop()
            return
        with self.condition:
            if not self.active or pressed == (name in self.held_keys):
                return
            if self.timing is not None and name in JOG_MOTION_KEYS:
                self.timing.add("key", key=name, pressed=pressed)
            if not pressed:
                self.held_keys.remove(name)
                return
            self.held_keys.add(name)
            if name in OPERATION_KEYS and not self.accepting_starts:
                return
            callback = self.bindings.get(name)
            # VR 第一次 Q 只播报退出提示。
            if callback is not None and callback() is False:
                return
            self.events.append(name)
            self.condition.notify()

    def allow_start(self):
        """主线程仅在上个操作及资源收尾结束后调用。"""
        with self.condition:
            self.accepting_starts = True

    def accept_operation(self) -> int | None:
        """与快停回调排序；返回主线程当前操作的取消上下文。"""
        with self.condition:
            if not self.accepting_starts or any(
                event in self.bindings or event == "esc" for event in self.events
            ):
                return None
            self.accepting_starts = False
            self.events = deque(event for event in self.events if event not in OPERATION_KEYS)
            with self.motion.lock:
                if not self.motion.accepts_operations:
                    return None
                return self.motion.cancel_epoch

    def callbacks(self, keyboard):
        special = {
            getattr(keyboard.Key, name): name
            for name in ("esc", "up", "down", "left", "right", "space", "enter", "backspace")
        }

        def on_key(key, pressed):
            try:
                if isinstance(key, keyboard.KeyCode):
                    name = key.char.lower() if key.char is not None else None
                else:
                    name = special.get(key)
                if name is not None:
                    self.handle_key(name, pressed)
            except Exception:
                self.latch_emergency_stop()
                logger.exception("keyboard callback failed")

        return lambda key: on_key(key, True), lambda key: on_key(key, False)

    def start(self):
        if self.listener is not None:
            raise RuntimeError("keyboard instances are single-use")
        from pynput import keyboard

        listener_type = keyboard.Listener
        is_xorg = listener_type.__module__ == "pynput.keyboard._xorg"
        if is_xorg:
            owner = self

            class XorgListener(keyboard.Listener):
                _record_ready = False

                def _mark_ready(self):
                    # 关闭请求可能早于监听线程设置运行标志。
                    with self._condition:
                        if not owner.active:
                            raise self.StopException()
                        super()._mark_ready()

                def _handler(self, events):
                    super()._handler(events)
                    if not self._record_ready:
                        # _ready 表示控制连接可用，首个 RECORD 应答才表示开始接收事件。
                        with self._condition:
                            if owner.active and self.running:
                                self._record_ready = True
                                self._condition.notify()

                @property
                def running(self):
                    with self._condition:
                        return super().running

                def stop(self):
                    # 先发完停止请求，再让监听线程看到 running=False 并关闭连接。
                    with self._condition:
                        super().stop()

                def _stop_platform(self):
                    if self._ready and self.is_alive():
                        # RECORD 数据连接被 EnableContext 占用，复用独立的控制连接。
                        self._display_stop.record_disable_context(self._context)
                        self._display_stop.flush()

            listener_type = XorgListener

        self.saved_termios = suppress_terminal_echo()
        self.active = True
        try:
            on_press, on_release = self.callbacks(keyboard)
            self.listener = listener_type(on_press=on_press, on_release=on_release)
            self.listener.start()
            with self.listener._condition:
                ready = self.listener._condition.wait_for(
                    lambda: self.listener._record_ready if is_xorg else self.listener._ready,
                    LISTENER_START_TIMEOUT_S,
                )
            if not self.listener.is_alive():
                self.listener.join(timeout=0)
                raise RuntimeError("keyboard listener exited during startup")
            if not ready:
                raise RuntimeError("keyboard listener startup timed out")
        except BaseException:
            try:
                self.stop()
            except BaseException:
                logger.exception("keyboard startup cleanup failed")
            raise

    def stop(self):
        with self.condition:
            self.active = False
            self.events.clear()
            self.held_keys.clear()
            self.condition.notify_all()
        errors: list[tuple[str, BaseException]] = []
        try:
            if self.listener is not None:
                with self.motion.cleanup_stage(errors, "listener stop"):
                    self.listener.stop()
                with self.motion.cleanup_stage(errors, "listener join"):
                    if self.listener.ident is not None:
                        self.listener.join(timeout=LISTENER_STOP_TIMEOUT_S)
        finally:
            with self.motion.cleanup_stage(errors, "terminal restore"):
                restore_terminal_echo(self.saved_termios)
                self.saved_termios = None
        if self.listener is not None and self.listener.is_alive():
            errors.append(("listener join", TimeoutError("keyboard listener remains active after join")))
        if errors:
            for stage, error in errors[1:]:
                logger.error("keyboard %s also failed", stage, exc_info=(type(error), error, error.__traceback__))
            raise errors[0][1]

    def poll(self, *, timeout: float = 0.05) -> tuple[list[str], bool]:
        """事件与 stop 在同一输入临界区取快照；调用方在锁外处理。"""
        if self.active:
            self.check_health()
        with self.condition:
            if timeout > 0:
                self.condition.wait_for(lambda: self.events or not self.active, timeout)
            events = list(self.events)
            self.events.clear()
            return events, self.motion.stop_signal.is_set()

    def check_health(self) -> None:
        if self.active and self.listener is not None and self.listener.is_alive():
            return
        if self.active:
            self.latch_emergency_stop()
            with self.condition:
                self.held_keys.clear()
        raise RobotError("keyboard listener unavailable")

    def snapshot(self) -> frozenset[str]:
        with self.condition:
            return frozenset(self.held_keys)
