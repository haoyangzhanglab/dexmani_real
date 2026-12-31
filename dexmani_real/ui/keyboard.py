import sys
import termios
import threading
from collections.abc import Callable, Iterable
from typing import Any
from dexmani_real.robots.authority import MotionAuthority
from dexmani_real.robots.errors import RobotError
from dexmani_real.utils import require

class Keyboard:
    def __init__(
        self,
        motion: MotionAuthority,
        *,
        operation_keys: frozenset[str],
        stop_actions: dict[str, Callable[[], None]],
    ):
        self.events: list[str] = []
        self.accepting_starts = False
        self.held_keys: set[str] = set()
        self.condition = threading.Condition(threading.Lock())
        self.listener: Any = None

        self.motion = motion
        self.stop_actions = stop_actions | {"esc": motion.request_emergency_stop}
        # 空格在标定时采样，在 VR 中暂停跟随，只有前者需要待命授权。
        self.operation_keys = operation_keys
        self.active = False

    def _key(self, key, pressed: bool) -> None:
        name = (getattr(key, "char", None) or getattr(key, "name", None) or "").lower()
        with self.condition:
            # 按住 V 时，系统的重复按键事件不能触发多次交接。
            if not self.active or not name or pressed == (name in self.held_keys):
                return

            if not pressed:
                self.held_keys.remove(name)
                return

            self.held_keys.add(name)
            # 停止请求不能等到控制线程下一次轮询。
            if stop := self.stop_actions.get(name):
                stop()
            elif name in self.operation_keys and not self.accepting_starts:
                return

            self.events.append(name)
            self.condition.notify()

    def has_stop(self, events: Iterable[str]) -> bool:
        return not self.stop_actions.keys().isdisjoint(events)

    def allow_start(self) -> None:
        with self.condition:
            self.accepting_starts = True

    def accept_operation(self) -> int | None:
        with self.condition:
            # 上一次 poll 之后可能又收到了停止请求。
            if not self.accepting_starts or self.has_stop(self.events):
                return None

            self.accepting_starts = False
            self.events = [event for event in self.events if event not in self.operation_keys]
            with self.motion.lock:
                return self.motion.cancel_epoch if self.motion.accepts_operations else None

    def start(self) -> None:
        # pynput 导入时连接 Xorg，离线预检无需显示服务。
        from pynput import keyboard

        class XorgListener(keyboard.Listener):
            def _handler(self, events):
                # 首个 RECORD 应答才能确认 Xorg 已开始监听。
                super()._handler(events)
                ready.set()

            def _stop_platform(self):
                # 监听连接还在等待事件，关闭请求须走独立控制连接。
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

        require(
            keyboard.Listener.__module__ == "pynput.keyboard._xorg",
            "需要 Linux Xorg 全局按键监听",
            RuntimeError,
        )

        owner = self
        ready = threading.Event()
        self.active = True
        self.listener = XorgListener(
            on_press=lambda key: self._key(key, True),
            on_release=lambda key: self._key(key, False),
        )
        self.listener.start()
        require(ready.wait(2), "keyboard startup timeout", RuntimeError)
        self.check_health()

    def stop(self) -> None:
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

    def poll(self, *, timeout: float = 0) -> list[str]:
        if self.active:
            self.check_health()

        with self.condition:
            if timeout > 0:
                self.condition.wait_for(lambda: self.events or not self.active, timeout)
            events, self.events = self.events, []
            return events

    def check_health(self) -> None:
        if not self.active or not self.listener.is_alive():
            self.motion.request_emergency_stop()
            raise RobotError("keyboard listener unavailable")

    def snapshot(self) -> frozenset[str]:
        with self.condition:
            return frozenset(self.held_keys)
