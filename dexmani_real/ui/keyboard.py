import sys
import termios
import threading
from typing import Any
from dexmani_real.robots.authority import MotionAuthority
from dexmani_real.robots.errors import RobotError
from dexmani_real.utils import require

class Keyboard:
    def __init__(self, motion: MotionAuthority, *, operation_keys: frozenset[str], bindings):
        self.events: list[str] = []
        self.accepting_starts = False
        self.held_keys: set[str] = set()
        self.condition = threading.Condition(threading.Lock())
        self.listener: Any = None

        self.motion = motion
        self.bindings = bindings
        # 空格在标定中采样，在 VR 中制动。只有前者需要待命授权。
        self.operation_keys = operation_keys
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
            # 已排队的停止或退出事件优先于新的操作。
            if not self.accepting_starts or any(
                event in self.bindings or event == "esc" for event in self.events
            ):
                return None

            self.accepting_starts = False
            self.events = [event for event in self.events if event not in self.operation_keys]
            with self.motion.lock:
                return self.motion.cancel_epoch if self.motion.accepts_operations else None

    def start(self):
        # pynput 导入时连接 Xorg，离线预检无需显示服务。
        from pynput import keyboard

        class Listener(keyboard.Listener):
            # 等到首个 RECORD 应答，才能确认 Xorg 已开始监听。
            def _handler(self, events):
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
        self.listener = Listener(
            on_press=lambda k: self._key(k, True),
            on_release=lambda k: self._key(k, False),
        )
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

    def poll(self, *, timeout: float = 0) -> list[str]:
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
            raise RobotError("keyboard listener unavailable")

    def snapshot(self) -> frozenset[str]:
        with self.condition:
            return frozenset(self.held_keys)
