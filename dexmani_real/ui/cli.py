import argparse
import os
import signal
from collections.abc import Callable
from pathlib import Path
import yaml
from pydantic_core import to_jsonable_python
from dexmani_real.configs.real import RealConfig, load_config
from dexmani_real.experiments import RECORD_MODES
from dexmani_real.utils import configure_logging
from dexmani_real.utils.processes import BackgroundShutdownTimeout, TerminationCheck, handle_sigterm

class ConfigParser(argparse.ArgumentParser):
    def __init__(self, description: str):
        super().__init__(description=description, allow_abbrev=False)
        self.add_argument("--config", type=Path)
        self.mode = self.add_mutually_exclusive_group()
        self.mode.add_argument("--print-config", action="store_true", help="仅输出配置，不访问设备")

    def options(self) -> tuple[RealConfig, dict]:
        options = vars(self.parse_args())
        print_config = options.pop("print_config")

        try:
            runtime = load_config(options.pop("config"))
        except (OSError, TypeError, ValueError) as exc:
            self.error(str(exc))

        if print_config:
            payload = to_jsonable_python({"session": options, **vars(runtime)})
            print(yaml.safe_dump(payload, sort_keys=False, allow_unicode=True), end="")
            self.exit()

        configure_logging()
        return runtime, options

def run_session_cli(run: Callable[[TerminationCheck], int | None]) -> int:
    with handle_sigterm() as termination_requested:
        try:
            exit_code = run(termination_requested)
        except BackgroundShutdownTimeout:
            # 设备已关闭，正常退出仍会等待卡住的后台线程。
            os._exit(1)

    if exit_code:
        return exit_code
    return 128 + signal.SIGTERM if termination_requested() else 0

def _experiment_parser(description: str, source: str) -> ConfigParser:
    modes = RECORD_MODES[source]
    parser = ConfigParser(description)
    parser.set_defaults(source=source)
    parser.add_argument(
        "--record", choices=modes, default=modes[0],
        help="Raw 录制模式，state 不保存图像，默认 %(default)s",
    )
    parser.add_argument(
        "--no-tactile", action="store_true",
        help="跳过触觉清零与录制，仍保留 XHand 关节、电流和告警",
    )
    parser.add_argument("--output", type=Path, help="录制或部署的根目录")

    if source == "teleop":
        parser.add_argument("task_name", help="任务名，用作录制目录名")
    else:
        parser.add_argument("policy", help="可信的模型文件或训练目录")
        parser.add_argument("--task-dir", type=Path, help="使用物体点云时的任务目录")
        parser.mode.add_argument(
            "--check", action="store_true",
            help="加载检查点，用合成观测预热推理，不连接设备",
        )
    return parser

def run_experiment(description: str, *, source: str) -> int:
    parser = _experiment_parser(description, source)
    runtime, options = parser.options()

    # 帮助和配置预览无需加载录制、感知与推理模块。
    from dexmani_real.experiments.session import ExperimentSession

    check = options.pop("check", False)
    try:
        session = ExperimentSession(runtime, **options)
    except ValueError as exc:
        parser.error(str(exc))

    if check:
        return session.check()
    raise SystemExit(run_session_cli(session.run))
