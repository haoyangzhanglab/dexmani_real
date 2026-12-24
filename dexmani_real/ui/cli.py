"""实验命令行、参数预览和退出时的设备关闭顺序。"""

import argparse
import os
import signal
from collections.abc import Callable
from contextlib import ExitStack
from pathlib import Path
from typing import TYPE_CHECKING

import yaml

from dexmani_real.configs.io import config_values
from dexmani_real.configs.real import RealConfig, load_config

if TYPE_CHECKING:
    from dexmani_real.robots.authority import MotionAuthority

# DAgger 的接管和普通示教都依赖整套映射参数。策略还使用同一组臂手和运动约束。
ROBOT_SECTIONS = ("arm", "hand", "motion", "ik", "environment")
TELEOP_SECTIONS = ("teleop", "vr", "hand_retargeting")


def experiment_parser(
    description: str | None, *, check_help: str | None = None, execute_help: str | None = None
) -> argparse.ArgumentParser:
    """预览、离线检查与显式执行互斥，避免预览参数时启动真机。"""
    parser = argparse.ArgumentParser(description=description, allow_abbrev=False)
    parser.add_argument("--config", type=Path, help="YAML 实验配置")
    modes = parser.add_mutually_exclusive_group() if check_help or execute_help else parser
    modes.add_argument("--print-config", action="store_true", help="只预览配置，不连接设备或写入实验结果")
    if check_help:
        modes.add_argument("--check", action="store_true", help=check_help)
    if execute_help:
        modes.add_argument("--execute", action="store_true", help=execute_help)
    return parser


def parse_experiment(parser: argparse.ArgumentParser, argv=None) -> tuple[RealConfig, argparse.Namespace]:
    """把 YAML 输入错误报告为命令行错误，避免混入后续设备和算法的异常。"""
    args = parser.parse_args(argv)
    try:
        return load_config(args.config), args
    except (ImportError, OSError, TypeError, ValueError) as exc:
        parser.error(str(exc))


def print_config(runtime: RealConfig, options: dict, sections: tuple[str, ...]) -> None:
    """以 YAML 显示此入口使用的设置，session 单独列出仅限命令行的参数。"""
    preview: dict = {"session": {k: v for k, v in options.items() if k != "print_config"}}
    for section in sections:
        group, _, field_name = section.partition(".")
        value = getattr(runtime, group)
        if field_name:
            preview.setdefault(group, {})[field_name] = getattr(value, field_name)
        else:
            preview[group] = value
    print(yaml.safe_dump(config_values(preview), sort_keys=False, allow_unicode=True), end="")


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


def close_runtime(motion: "MotionAuthority", robot, *, keyboard, sensors=None) -> list[tuple[str, BaseException]]:
    """请求停止并尝试关闭所有运行资源，按执行顺序返回原始异常。"""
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
