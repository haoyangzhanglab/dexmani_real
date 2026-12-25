import argparse
import os
import signal
from collections.abc import Callable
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

    @contextmanager
    def options(self):
        opts = vars(self.parse_args())
        preview = opts.pop("print_config")
        try:
            cfg = load_config(opts.pop("config"))
            if preview:
                payload = to_jsonable_python({"session": opts, **vars(cfg)})
                print(yaml.safe_dump(payload, sort_keys=False, allow_unicode=True), end="")
                self.exit()
            configure_logging()
            yield cfg, opts
        except (ImportError, OSError, KeyError, TypeError, ValueError, NotImplementedError) as exc:
            self.error(str(exc))

class BackgroundShutdownTimeout(TimeoutError):
    """设备已关闭，CLI 可结束仍卡在收尾中的后台线程。"""

def run_session_cli(run: Callable[[Callable[[], bool]], int | None]) -> int:
    """SIGTERM 通知控制线程停机，Ctrl+C 由各会话处理中断。"""
    interrupted = 0

    def request_termination(signum, _frame):
        nonlocal interrupted
        interrupted = signum

    previous = signal.signal(signal.SIGTERM, request_termination)
    try:
        result = run(lambda: bool(interrupted))
    except BackgroundShutdownTimeout:
        os._exit(1)  # 设备已关闭，但未结束的后台线程会阻止解释器退出。
    finally:
        signal.signal(signal.SIGTERM, previous)
    return result or (128 + interrupted if interrupted else 0)
