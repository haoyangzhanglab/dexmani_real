import argparse
import os
import signal
from collections.abc import Callable
from contextlib import ExitStack, contextmanager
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


def session_parser(description, *, source, modes):
    parser = ConfigParser(description)
    parser.set_defaults(source=source)
    parser.add_argument(
        "--record", choices=modes, default=modes[0], help="Raw 录制模式，state 不保存图像，默认 %(default)s"
    )
    parser.add_argument("--output", type=Path, help="录制或部署的根目录")
    if source == "teleop":
        parser.add_argument("task_name", help="任务名，用作录制目录名")
    else:
        parser.add_argument("policy", help="可信的模型文件或训练目录")
        parser.add_argument("--task-dir", type=Path, help="使用物体点云时的任务目录")
        parser.mode.add_argument("--check", action="store_true", help="加载检查点并预检，跳过设备与推理")
    return parser


class BackgroundShutdownTimeout(TimeoutError):
    """设备已关闭，CLI 可结束仍卡在收尾中的后台线程。"""


def run_session_cli(run: Callable[[Callable[[], bool]], int | None], *, defer_sigint: bool = False) -> int:
    """信号只置标志，控制线程负责停机。独立手部检查还需等在途写入回执再响应 Ctrl+C。"""
    interrupted = 0

    def request_termination(signum, _frame):
        nonlocal interrupted
        interrupted = signum

    signals = (signal.SIGINT, signal.SIGTERM) if defer_sigint else (signal.SIGTERM,)
    with ExitStack() as cleanup:
        for sig in signals:
            previous = signal.signal(sig, request_termination)
            cleanup.callback(signal.signal, sig, previous)
        try:
            result = run(lambda: bool(interrupted))
        except BackgroundShutdownTimeout:
            # 只有会话确认设备已关闭且后台线程超时后，才能跳过解释器的无限等待。
            os._exit(1)
    return result or (128 + interrupted if interrupted else 0)


def close_runtime(motion, robot, *, keyboard, sensors=None) -> list[tuple[str, BaseException]]:
    errors: list[tuple[str, BaseException]] = []
    with motion.cleanup_stage(errors, "shutdown_stop"):
        motion.stop_signal.set()
    with motion.cleanup_stage(errors, "robot_close"):
        robot.close()
    with motion.cleanup_stage(errors, "keyboard_stop"):
        keyboard.stop()
    if sensors is not None:
        with motion.cleanup_stage(errors, "sensor_shutdown"):
            sensors.shutdown(motion)
    return errors
