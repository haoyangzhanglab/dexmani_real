import argparse
import os
import signal
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from pathlib import Path
import yaml
from pydantic_core import to_jsonable_python
from dexmani_real.configs.real import load_config
from dexmani_real.utils import configure_logging

class ConfigParser(argparse.ArgumentParser):
    def __init__(self, description):
        super().__init__(description=description, allow_abbrev=False)
        self.add_argument("--config", type=Path)
        self.mode = self.add_mutually_exclusive_group()
        self.mode.add_argument("--print-config", action="store_true", help="仅输出配置，不访问设备")

    def options(self):
        opts = vars(self.parse_args())
        print_config = opts.pop("print_config")
        try:
            cfg = load_config(opts.pop("config"))
        except (OSError, TypeError, ValueError) as exc:
            self.error(str(exc))

        if print_config:
            payload = to_jsonable_python({"session": opts, **vars(cfg)})
            print(yaml.safe_dump(payload, sort_keys=False, allow_unicode=True), end="")
            self.exit()

        configure_logging()
        return cfg, opts

class BackgroundShutdownTimeout(TimeoutError):
    """设备已关闭，CLI 可结束仍卡在收尾中的后台线程。"""

@contextmanager
def handle_sigterm(external: Callable[[], bool] | None = None) -> Iterator[Callable[[], bool]]:
    """信号处理器只置位，控制线程轮询时统一处理退出请求。"""
    received = False

    def request_termination(_signum, _frame):
        nonlocal received
        received = True

    def requested() -> bool:
        return received or (external is not None and external())

    previous = signal.signal(signal.SIGTERM, request_termination)
    try:
        yield requested
    finally:
        signal.signal(signal.SIGTERM, previous)

def run_session_cli(run: Callable[[Callable[[], bool]], int | None]) -> int:
    with handle_sigterm() as requested:
        try:
            result = run(requested)
        except BackgroundShutdownTimeout:
            os._exit(1)
    return result or (128 + signal.SIGTERM if requested() else 0)
